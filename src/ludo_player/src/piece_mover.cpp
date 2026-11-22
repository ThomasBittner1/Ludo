#include <ludo_player/piece_mover.hpp>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <Eigen/Geometry>
#include <geometric_shapes/shapes.h>
#include <moveit/planning_scene/planning_scene.hpp>
#include <moveit/robot_state/conversions.hpp>
#include <moveit/robot_trajectory/robot_trajectory.hpp>
#include <moveit/trajectory_processing/time_optimal_trajectory_generation.hpp>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <control_msgs/action/gripper_command.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

namespace ludo_player
{
namespace
{
// World Z of the actual lowest point, including cylinder tilt and mesh origins.
double shape_bottom(const shapes::Shape& shape, const Eigen::Isometry3d& pose)
{
    const Eigen::RowVector3d z = pose.linear().row(2);
    if (shape.type == shapes::BOX)
    {
        const auto& box = static_cast<const shapes::Box&>(shape);
        return pose.translation().z() - z.cwiseAbs().dot(Eigen::Vector3d(box.size)) / 2;
    }
    if (shape.type == shapes::CYLINDER)
    {
        const auto& cylinder = static_cast<const shapes::Cylinder&>(shape);
        return pose.translation().z() - std::abs(z[2]) * cylinder.length / 2 -
               cylinder.radius * std::hypot(z[0], z[1]);
    }
    if (shape.type == shapes::SPHERE)
        return pose.translation().z() - static_cast<const shapes::Sphere&>(shape).radius;
    if (shape.type == shapes::MESH)
    {
        const auto& mesh = static_cast<const shapes::Mesh&>(shape);
        double bottom = std::numeric_limits<double>::infinity();
        for (unsigned int vertex = 0; vertex < mesh.vertex_count; ++vertex)
            bottom = std::min(bottom, pose.translation().z() +
                z.dot(Eigen::Vector3d(mesh.vertices + 3 * vertex)));
        return bottom;
    }
    return std::numeric_limits<double>::quiet_NaN();
}
}  // namespace

PieceMover::PieceMover(const rclcpp::Node::SharedPtr& node, Scene& scene)
    : scene_(scene), arm_interface_(node, "arm"), gripper_interface_(node, "gripper")
{
    if (node->has_parameter("default_joint_positions"))
    {
        const auto positions = node->get_parameter("default_joint_positions").as_double_array();
        if (positions.size() != 4 ||
            !std::all_of(positions.begin(), positions.end(), [](double value) { return std::isfinite(value); }))
            throw std::invalid_argument("The startup pose must contain four finite joint angles in radians.");
        for (std::size_t index = 0; index < positions.size(); ++index)
            default_joints_["joint" + std::to_string(index + 1)] = positions[index];
    }
    auto arm_controller = rclcpp_action::create_client<control_msgs::action::FollowJointTrajectory>(
        node, "arm_controller/follow_joint_trajectory");
    gripper_controller_ = rclcpp_action::create_client<control_msgs::action::GripperCommand>(
        node, "gripper_controller/gripper_cmd");
    if (!arm_controller->wait_for_action_server(std::chrono::seconds(10)) ||
        !gripper_controller_->wait_for_action_server(std::chrono::seconds(10)))
        throw std::runtime_error("Arm or gripper controller is unavailable.");
    arm_interface_.setEndEffectorLink("piece_grasp_frame");
    arm_interface_.setPoseReferenceFrame("world");
    arm_interface_.setPlanningTime(10.0);
    arm_interface_.setNumPlanningAttempts(10);
    arm_interface_.setMaxVelocityScalingFactor(SLOW_ARM_SCALING);
    arm_interface_.setMaxAccelerationScalingFactor(SLOW_ARM_SCALING);
    gripper_interface_.setPlanningTime(5.0);
    gripper_interface_.setMaxVelocityScalingFactor(0.3);
    gripper_interface_.setMaxAccelerationScalingFactor(0.3);
    initialize_arm_geometry();
}

void PieceMover::initialize_arm_geometry()
{
    moveit::core::RobotState state(arm_interface_.getRobotModel());
    state.setToDefaultValues();
    state.setVariablePositions(std::map<std::string, double>{
        {"joint1", 0.0}, {"joint2", 0.0}, {"joint3", 0.0}, {"joint4", 0.0}});
    state.update();
    const Eigen::Vector3d shoulder = state.getGlobalLinkTransform("link3").translation();
    const Eigen::Vector3d elbow = state.getGlobalLinkTransform("link4").translation();
    const Eigen::Vector3d wrist = state.getGlobalLinkTransform("link5").translation();
    const Eigen::Vector3d grasp = state.getGlobalLinkTransform("piece_grasp_frame").translation();
    geometry_ = {shoulder, (elbow - shoulder).norm(), (wrist - elbow).norm(), (grasp - wrist).norm(),
                 std::atan2((elbow - shoulder).z(), (elbow - shoulder).x())};
}

std::map<std::string, double> PieceMover::nominal_arm_target(
    const geometry_msgs::msg::Point& point, double bend, moveit::core::RobotState& state) const
{
    // The vendor's position-only IK does not constrain the grasp-frame orientation.
    const auto& [shoulder, upper, lower, tool, upper_angle] = geometry_;
    const double radial = std::hypot(point.x - shoulder.x(), point.y - shoulder.y()) + tool * std::sin(bend);
    const double height = point.z + tool * std::cos(bend) - shoulder.z();
    const double cosine = (radial * radial + height * height - upper * upper - lower * lower) /
                          (2 * upper * lower);
    if (std::abs(cosine) > 1.0 + 1e-9)
        throw std::invalid_argument("That position is outside the robot's reach.");
    for (const double elbow_bend : {-std::acos(std::clamp(cosine, -1.0, 1.0)),
                                    std::acos(std::clamp(cosine, -1.0, 1.0))})
    {
        const double shoulder_angle = std::atan2(height, radial) -
                                      std::atan2(lower * std::sin(elbow_bend), upper + lower * std::cos(elbow_bend));
        const double joint2 = upper_angle - shoulder_angle;
        const double joint3 = -elbow_bend - upper_angle;
        std::map<std::string, double> target = {
            {"joint1", std::atan2(point.y - shoulder.y(), point.x - shoulder.x())},
            {"joint2", joint2}, {"joint3", joint3}, {"joint4", std::acos(-1.0) / 2 + bend - joint2 - joint3}};
        state.setVariablePositions(target);
        state.update();
        const Eigen::Vector3d expected(point.x, point.y, point.z);
        if (state.satisfiesBounds(state.getJointModelGroup("arm")) &&
            (state.getGlobalLinkTransform("piece_grasp_frame").translation() - expected).norm() < 1e-6)
            return target;
    }
    throw std::invalid_argument("The robot cannot reach that position with the requested gripper bend.");
}

std::map<std::string, double> PieceMover::arm_target(
    const geometry_msgs::msg::Point& point, const std::array<double, 4>& joint_offsets,
    double bend) const
{
    if (!std::isfinite(bend))
        throw std::invalid_argument("Gripper bend must be a finite angle in radians.");
    if (!std::all_of(joint_offsets.begin(), joint_offsets.end(),
                     [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("Joint offsets must contain four finite angles in radians.");
    moveit::core::RobotState state(arm_interface_.getRobotModel());
    state.setToDefaultValues();
    auto target = nominal_arm_target(point, bend, state);
    for (std::size_t index = 0; index < joint_offsets.size(); ++index)
        target.at("joint" + std::to_string(index + 1)) += joint_offsets[index];
    state.setVariablePositions(target);
    // Saturate the calibrated joint positions using the loaded robot model's limits.
    state.enforceBounds(state.getJointModelGroup("arm"));
    for (auto& [name, value] : target)
        value = state.getVariablePosition(name);
    return target;
}

geometry_msgs::msg::Pose PieceMover::corrected_piece_pose(const msg::DetectedPiece& piece) const
{
    const auto& base = piece.base.point;
    if (piece.base.header.frame_id != "world" ||
        !std::isfinite(base.x) || !std::isfinite(base.y) || !std::isfinite(base.z))
        throw std::invalid_argument("Detected piece bases must contain finite world coordinates in metres.");
    if (!std::isfinite(piece.grasp_height) || piece.grasp_height <= 0.0)
        throw std::invalid_argument("Piece grasp height must be a positive finite distance above its base.");
    auto pickup = base;
    pickup.z += piece.grasp_height;
    const auto corrected_joints = arm_target(pickup, piece.joint_offsets, piece.bend);

    moveit::core::RobotState state(arm_interface_.getRobotModel());
    state.setToDefaultValues();
    nominal_arm_target(pickup, piece.bend, state);
    const Eigen::Isometry3d nominal_grasp = state.getGlobalLinkTransform("piece_grasp_frame");
    state.setVariablePositions(corrected_joints);
    state.update();
    const Eigen::Isometry3d corrected_grasp = state.getGlobalLinkTransform("piece_grasp_frame");
    Eigen::Isometry3d nominal_piece = Eigen::Isometry3d::Identity();
    nominal_piece.translation() = Eigen::Vector3d(base.x, base.y, base.z + PIECE_CENTER_HEIGHT);
    const Eigen::Isometry3d proxy = corrected_grasp * nominal_grasp.inverse() * nominal_piece;
    const Eigen::Quaterniond rotation(proxy.rotation());
    geometry_msgs::msg::Pose result;
    result.position.x = proxy.translation().x();
    result.position.y = proxy.translation().y();
    result.position.z = proxy.translation().z();
    result.orientation.x = rotation.x();
    result.orientation.y = rotation.y();
    result.orientation.z = rotation.z();
    result.orientation.w = rotation.w();
    return result;
}

geometry_msgs::msg::Pose PieceMover::current_grasp_pose()
{
    const auto state = arm_interface_.getCurrentState(2.0);
    if (!state)
        throw std::runtime_error("Current robot state is unavailable.");
    const auto& grasp = state->getGlobalLinkTransform("piece_grasp_frame");
    geometry_msgs::msg::Pose pose;
    pose.position.x = grasp.translation().x();
    pose.position.y = grasp.translation().y();
    pose.position.z = grasp.translation().z();
    const Eigen::Quaterniond rotation(grasp.rotation());
    pose.orientation.x = rotation.x();
    pose.orientation.y = rotation.y();
    pose.orientation.z = rotation.z();
    pose.orientation.w = rotation.w();
    return pose;
}

msg::BendRange PieceMover::bend_intervals(
    const geometry_msgs::msg::Point& point, double min_bend, double max_bend,
    moveit::core::RobotState& state) const
{
    msg::BendRange result;
    result.distance = std::hypot(point.x - geometry_.shoulder.x(), point.y - geometry_.shoulder.y());
    result.height = point.z;
    const int steps = static_cast<int>(std::ceil((max_bend - min_bend) / (std::acos(-1.0) / 1800)));
    bool in_interval = false;
    for (int index = 0; index <= steps; ++index)
    {
        const double bend = min_bend + (max_bend - min_bend) * index / steps;
        try
        {
            nominal_arm_target(point, bend, state);
            if (!in_interval)
            {
                result.min_bends.push_back(bend);
                result.max_bends.push_back(bend);
            }
            result.max_bends.back() = bend;
            in_interval = true;
        }
        catch (const std::invalid_argument&)
        {
            in_interval = false;
        }
    }
    return result;
}

srv::GetBendRanges::Response PieceMover::bend_ranges(const srv::GetBendRanges::Request& request) const
{
    if (!std::all_of(request.heights.begin(), request.heights.end(),
                     [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("Bend table heights must be finite world Z coordinates in metres.");
    auto model = arm_interface_.getRobotModel();
    double min_bend = -std::acos(-1.0) / 2;
    double max_bend = min_bend;
    for (const auto* name : {"joint2", "joint3", "joint4"})
    {
        const auto& bounds = model->getVariableBounds(name);
        min_bend += bounds.min_position_;
        max_bend += bounds.max_position_;
    }
    moveit::core::RobotState state(model);
    state.setToDefaultValues();
    srv::GetBendRanges::Response response;
    response.shoulder.x = geometry_.shoulder.x();
    response.shoulder.y = geometry_.shoulder.y();
    response.shoulder.z = geometry_.shoulder.z();
    response.ranges.reserve(2 * 381);
    for (const double height : request.heights)
        for (int millimetres = 20; millimetres <= 400; ++millimetres)
        {
            auto point = response.shoulder;
            point.x += millimetres / 1000.0;
            point.z = height;
            response.ranges.push_back(bend_intervals(point, min_bend, max_bend, state));
        }
    response.success = true;
    response.message = "Calculated nominal bend ranges at 1 mm distance and 0.1 degree angular resolution.";
    return response;
}

void PieceMover::move_arm(const std::map<std::string, double>& target, const std::string& stage_name,
                          double motion_scaling)
{
    RCLCPP_INFO(rclcpp::get_logger("ludo_player"), "%s (arm scaling %.3f).", stage_name.c_str(), motion_scaling);
    arm_interface_.setMaxVelocityScalingFactor(motion_scaling);
    arm_interface_.setMaxAccelerationScalingFactor(motion_scaling);
    arm_interface_.setStartStateToCurrentState();
    if (!arm_interface_.setJointValueTarget(target))
        throw std::runtime_error(stage_name + ": invalid joint target.");
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    const auto planned = arm_interface_.plan(plan);
    if (planned != moveit::core::MoveItErrorCode::SUCCESS)
        throw std::runtime_error(stage_name + ": no collision-free plan (" + std::to_string(planned.val) + ").");
    const auto executed = arm_interface_.execute(plan);
    if (executed != moveit::core::MoveItErrorCode::SUCCESS)
        throw std::runtime_error(stage_name + ": execution failed (" + std::to_string(executed.val) + ").");
}

bool PieceMover::try_direct_transfer(const std::map<std::string, double>& release)
{
    const auto logger = rclcpp::get_logger("ludo_player");
    RCLCPP_INFO(logger, "Checking direct pickup-to-destination route.");
    const auto model = arm_interface_.getRobotModel();
    planning_scene::PlanningScene collision_scene(model);
    if (!collision_scene.setPlanningSceneMsg(scene_.snapshot()))
        throw std::runtime_error("Could not reconstruct the collision scene for the direct movement.");
    auto start = collision_scene.getCurrentState();
    start.update();
    auto goal = start;
    goal.setVariablePositions(release);
    goal.update();

    const auto* arm_group = model->getJointModelGroup("arm");
    const auto& joints = arm_group->getVariableNames();
    const auto gripper_links = gripper_interface_.getLinkNames();
    auto heights = [&](const moveit::core::RobotState& state) {
        std::vector<double> result{state.getGlobalLinkTransform("piece_grasp_frame").translation().z()};
        for (const auto& name : gripper_links)
        {
            const auto* link = model->getLinkModel(name);
            const auto& shapes = link->getShapes();
            for (std::size_t index = 0; index < shapes.size(); ++index)
                result.push_back(shape_bottom(*shapes[index], state.getCollisionBodyTransform(link, index)));
        }
        std::vector<const moveit::core::AttachedBody*> attached;
        state.getAttachedBodies(attached);
        for (const auto* body : attached)
            for (std::size_t index = 0; index < body->getShapes().size(); ++index)
                result.push_back(shape_bottom(*body->getShapes()[index], body->getGlobalCollisionBodyTransforms()[index]));
        return result;
    };
    // The executed path starts at measured joints, not the preceding command's exact target.
    auto floors = heights(start);
    const auto goal_heights = heights(goal);
    for (std::size_t index = 0; index < floors.size(); ++index)
        floors[index] = std::min(floors[index], goal_heights[index]);

    auto valid = [&](moveit::core::RobotState& state) {
        state.update();
        const auto current_heights = heights(state);
        for (std::size_t index = 0; index < floors.size(); ++index)
            if (!std::isfinite(current_heights[index]) || !std::isfinite(floors[index]) ||
                current_heights[index] < floors[index] - 1e-6)
            {
                RCLCPP_INFO(logger, "Direct route rejected: %s would dip below its endpoint height (%.6f < %.6f m); using lifted route.",
                            index == 0 ? "grasp frame" : "finger or carried piece", current_heights[index], floors[index]);
                return false;
            }
        if (!state.satisfiesBounds(arm_group))
        {
            RCLCPP_INFO(logger, "Direct route rejected: joint limit; using lifted route.");
            return false;
        }
        collision_detection::CollisionRequest check;
        // Match MoveIt's arm planner: check all links moved by the arm and attached bodies,
        // without rejecting unrelated, fixed-base contacts already present in the scene.
        check.group_name = "arm";
        check.contacts = true;
        check.max_contacts = 1;
        collision_detection::CollisionResult collisions;
        collision_scene.checkCollision(check, collisions, state);
        if (collisions.collision)
        {
            if (!collisions.contacts.empty())
            {
                const auto& pair = collisions.contacts.begin()->first;
                RCLCPP_INFO(logger, "Direct route rejected: collision between %s and %s; using lifted route.",
                            pair.first.c_str(), pair.second.c_str());
            }
            else
                RCLCPP_INFO(logger, "Direct route rejected: collision; using lifted route.");
            return false;
        }
        return true;
    };

    if (start.distance(goal, arm_group) < 1e-9)
        return valid(start);

    // Two endpoints define a straight joint-space path. Retiming must not smooth it into a different route.
    robot_trajectory::RobotTrajectory trajectory(model, "arm");
    trajectory.addSuffixWayPoint(start, 0.0);
    trajectory.addSuffixWayPoint(goal, 0.0);
    trajectory_processing::TimeOptimalTrajectoryGeneration timing(1e-6, 0.01, 1e-6);
    if (!timing.computeTimeStamps(trajectory, FAST_ARM_SCALING, FAST_ARM_SCALING))
    {
        RCLCPP_INFO(logger, "Direct route rejected: could not time the trajectory; using lifted route.");
        return false;
    }
    // Validate the final retimed path densely, including both endpoints, fingers and attached geometry.
    auto sample = start;
    if (!valid(sample))
        return false;
    for (std::size_t waypoint = 1; waypoint < trajectory.getWayPointCount(); ++waypoint)
    {
        const auto& from = trajectory.getWayPoint(waypoint - 1);
        const auto& to = trajectory.getWayPoint(waypoint);
        double largest_change = 0.0;
        for (const auto& joint : joints)
            largest_change = std::max(largest_change, std::abs(to.getVariablePosition(joint) - from.getVariablePosition(joint)));
        const int steps = std::max(1, static_cast<int>(std::ceil(largest_change / 0.001)));
        for (int step = 1; step <= steps; ++step)
        {
            from.interpolate(to, static_cast<double>(step) / steps, sample);
            if (!valid(sample))
                return false;
        }
    }
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    moveit::core::robotStateToRobotStateMsg(start, plan.start_state);
    trajectory.getRobotTrajectoryMsg(plan.trajectory);
    RCLCPP_INFO(logger, "Direct pickup-to-destination route is clear; executing.");
    const auto executed = arm_interface_.execute(plan);
    if (executed != moveit::core::MoveItErrorCode::SUCCESS)
        throw std::runtime_error("Direct pickup-to-destination: execution failed (" + std::to_string(executed.val) + ").");
    RCLCPP_INFO(logger, "Direct pickup-to-destination movement completed.");
    return true;
}

void PieceMover::move_gripper(const std::string& posture_name, double motion_scaling)
{
    if (!std::isfinite(motion_scaling) || motion_scaling <= 0.0 || motion_scaling > 1.0)
        throw std::invalid_argument("Gripper motion scaling must be between 0 (exclusive) and 1.");
    RCLCPP_INFO(rclcpp::get_logger("ludo_player"), "Gripper: %s (motion scaling %.3f).",
                posture_name.c_str(), motion_scaling);
    gripper_interface_.setMaxVelocityScalingFactor(motion_scaling);
    gripper_interface_.setMaxAccelerationScalingFactor(motion_scaling);
    gripper_interface_.setStartStateToCurrentState();
    if (!gripper_interface_.setNamedTarget(posture_name))
        throw std::runtime_error("Unknown gripper posture: " + posture_name);
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    const auto planned = gripper_interface_.plan(plan);
    if (planned != moveit::core::MoveItErrorCode::SUCCESS)
        throw std::runtime_error("Could not plan gripper motion to " + posture_name + ".");
    if (motion_scaling < 0.3)
    {
        const auto state = gripper_interface_.getCurrentState(2.0);
        if (!state)
            throw std::runtime_error("Current gripper state is unavailable.");
        move_gripper_gradually(state->getVariablePosition("gripper_left_joint"),
                              gripper_interface_.getNamedTargetValues(posture_name).at("gripper_left_joint"),
                              motion_scaling);
        return;
    }
    if (gripper_interface_.execute(plan) != moveit::core::MoveItErrorCode::SUCCESS)
        throw std::runtime_error("Could not move the gripper to " + posture_name + ".");
}

void PieceMover::move_gripper_gradually(double start, double target, double motion_scaling)
{
    // GripperCommand ignores trajectory timing. Limit finger speed by sending small
    // position steps every 50 ms; full scaling corresponds to 20 mm/s per finger.
    const double duration = std::abs(target - start) / (0.02 * motion_scaling);
    const int steps = std::max(1, static_cast<int>(std::ceil(duration / 0.05)));
    RCLCPP_INFO(rclcpp::get_logger("ludo_player"), "Gradual gripper motion: %.2f seconds.", duration);
    rclcpp_action::ClientGoalHandle<control_msgs::action::GripperCommand>::SharedPtr last_goal;
    try
    {
        for (int step = 1; step <= steps; ++step)
        {
            if (!rclcpp::sleep_for(std::chrono::milliseconds(50)))
                throw std::runtime_error("Gradual gripper motion interrupted.");
            control_msgs::action::GripperCommand::Goal goal;
            goal.command.position = start + (target - start) * step / steps;
            auto accepted = gripper_controller_->async_send_goal(goal);
            if (accepted.wait_for(std::chrono::seconds(2)) != std::future_status::ready ||
                !(last_goal = accepted.get()))
                throw std::runtime_error("Gripper controller did not accept the position step.");
        }
        auto completed = gripper_controller_->async_get_result(last_goal);
        if (completed.wait_for(std::chrono::seconds(2)) != std::future_status::ready)
            throw std::runtime_error("Gradual gripper motion timed out.");
        const auto result = completed.get();
        if (result.code != rclcpp_action::ResultCode::SUCCEEDED || !result.result->reached_goal)
            throw std::runtime_error("Gripper did not reach the requested position.");
    }
    catch (...)
    {
        gripper_controller_->async_cancel_all_goals();
        throw;
    }
}

srv::JogGrasp::Response PieceMover::jog(const srv::JogGrasp::Request& request)
{
    const auto& target = request.target;
    if (!std::isfinite(target.x) || !std::isfinite(target.y) || !std::isfinite(target.z))
        throw std::invalid_argument("Grasp target must contain finite world coordinates.");
    if (scene_.held_piece())
        throw std::invalid_argument("Cannot jog while holding a piece.");
    if (!arm_interface_.getCurrentState(2.0))
        throw std::runtime_error("Current robot state is unavailable.");
    const auto joints = arm_target(target, request.joint_offsets, request.bend);
    scene_.allow_contact(arm_interface_.getRobotModel()->getLinkModelNames(), /*all_pieces=*/true);
    try
    {
        move_arm(joints, "Jog grasp", SLOW_ARM_SCALING);
    }
    catch (...)
    {
        scene_.restore_collisions();
        throw;
    }
    scene_.restore_collisions();
    srv::JogGrasp::Response response;
    response.success = true;
    response.message = "Grasp position adjusted.";
    return response;
}

srv::DefaultPose::Response PieceMover::default_pose()
{
    if (scene_.held_piece())
        throw std::invalid_argument("Cannot return to the default pose while holding a piece.");
    if (default_joints_.empty())
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    if (!arm_interface_.getCurrentState(2.0))
        throw std::runtime_error("Current robot state is unavailable.");
    move_arm(default_joints_, "Default pose", 1.0);
    srv::DefaultPose::Response response;
    response.success = true;
    response.message = "Robot returned to its initial position.";
    return response;
}

srv::RollDice::Response PieceMover::roll_dice(const srv::RollDice::Request& request)
{
    const auto& pickup = request.pickup_position;
    if (!std::isfinite(pickup.x) || !std::isfinite(pickup.y) || !std::isfinite(pickup.z))
        throw std::invalid_argument("Dice pickup must contain finite world coordinates in metres.");
    if (scene_.held_piece())
        throw std::invalid_argument("Cannot roll dice while holding a piece.");
    if (default_joints_.empty())
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    if (!arm_interface_.getCurrentState(2.0))
        throw std::runtime_error("Current robot state is unavailable.");

    auto approach = pickup;
    approach.z += 0.03;
    auto lifted = pickup;
    lifted.z += 0.15;
    const double release_bend = -std::acos(-1.0) / 2;  // Tilt 90 degrees outward from vertically down.
    // Validate the requested poses before the first gripper or arm motion.
    const auto pickup_joints = arm_target(pickup, request.joint_offsets, 0.0);
    const auto approach_joints = arm_target(approach, request.joint_offsets, 0.0);
    std::map<std::string, double> lifted_joints;
    if (!request.just_move_to)
        lifted_joints = arm_target(lifted, request.joint_offsets, release_bend);
    move_gripper("dice_open");
    move_arm(approach_joints, "Approach dice", 1.0);
    move_arm(pickup_joints, "Lower to dice", 0.01);
    if (request.just_move_to)
    {
        srv::RollDice::Response response;
        response.success = true;
        response.message = "Robot moved to dice position.";
        return response;
    }
    move_gripper("close");
    move_arm(lifted_joints, "Lift dice 15 cm with 90-degree outward bend", FAST_ARM_SCALING);
    move_gripper("dice_open");
    default_pose();

    srv::RollDice::Response response;
    response.success = true;
    response.message = "Dice released 15 cm above pickup with a 90-degree outward bend; robot returned to its initial position.";
    return response;
}

srv::MovePiece::Response PieceMover::move_piece(const srv::MovePiece::Request& request)
{
    if (scene_.held_piece())
        throw std::invalid_argument("Place the held piece before starting another movement.");
    if (request.no_pieces && !request.pieces.empty())
        throw std::invalid_argument("A no-pieces movement must not include detected pieces.");
    if (!request.just_move_to && !request.no_pieces && request.pieces.empty())
        throw std::invalid_argument("Pickup requires a camera snapshot with the selected piece first.");
    if (!request.just_move_to && default_joints_.empty())
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    const auto& pickup = request.pickup_position;
    const auto& lifted = request.lifted_position;
    const auto& release = request.has_destination ? request.destination_position : pickup;
    const auto& lifted_destination = request.has_destination ? request.lifted_destination_position : lifted;
    for (const auto& point : {pickup, lifted, release, lifted_destination})
    {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
            throw std::invalid_argument("Pickup and destination positions must contain finite world coordinates.");
    }
    if (std::hypot(pickup.x - lifted.x, pickup.y - lifted.y) > 1e-9 || lifted.z <= pickup.z)
        throw std::invalid_argument("The lifted position must be vertically above the pickup position.");
    if (std::hypot(release.x - lifted_destination.x, release.y - lifted_destination.y) > 1e-9 ||
        lifted_destination.z <= release.z)
        throw std::invalid_argument("The lifted destination must be vertically above the release position.");
    if (!arm_interface_.getCurrentState(2.0))
        throw std::runtime_error("Current robot state is unavailable.");
    // Validate pickup and destination poses before the first gripper or arm motion.
    const auto pickup_joints = arm_target(pickup, request.joint_offsets, request.pickup_bend);
    const auto lifted_joints = arm_target(lifted, request.joint_offsets, request.lifted_bend);
    const auto release_joints = request.has_destination ?
        arm_target(release, request.destination_joint_offsets, request.destination_bend) : pickup_joints;
    const auto lifted_joints_destination = request.has_destination ?
        arm_target(lifted_destination, request.destination_joint_offsets, request.lifted_destination_bend) : lifted_joints;
    if (request.no_pieces)
        scene_.replace({}, {});
    else if (!request.pieces.empty())
    {
        auto pieces = request.pieces;
        auto& first = pieces.front();
        if (std::hypot(pickup.x - first.base.point.x, pickup.y - first.base.point.y) > 1e-9)
            throw std::invalid_argument("The first snapshot piece must match the pickup position.");
        // Use the actual movement calibration for the selected piece's scene proxy.
        first.grasp_height = pickup.z - first.base.point.z;
        first.bend = request.pickup_bend;
        first.joint_offsets = request.joint_offsets;
        std::vector<geometry_msgs::msg::Pose> poses;
        poses.reserve(pieces.size());
        for (const auto& piece : pieces)
            poses.push_back(corrected_piece_pose(piece));
        scene_.replace(pieces, poses);
    }
    try
    {
        if (!request.pieces.empty())
            scene_.allow_contact(gripper_interface_.getLinkNames());
        move_gripper("piece_open");
        move_arm(lifted_joints, "Approach pickup", 1.0);
        move_arm(pickup_joints, "Lower to pickup", 0.01);
        if (request.just_move_to)
        {
            scene_.restore_collisions();
            srv::MovePiece::Response response;
            response.success = true;
            response.message = "Robot moved to pickup position.";
            return response;
        }
        move_gripper("close");
        if (!request.no_pieces)
            scene_.attach(current_grasp_pose(), gripper_interface_.getLinkNames());
        if (!request.has_destination || !try_direct_transfer(release_joints))
        {
            move_arm(lifted_joints, "Lift from pickup", FAST_ARM_SCALING);
            if (request.has_destination)
                move_arm(lifted_joints_destination, "Move above destination", FAST_ARM_SCALING);
            move_arm(release_joints, request.has_destination ? "Lower to destination" : "Return to pickup", SLOW_ARM_SCALING);
        }
        move_gripper("piece_open_half", 0.05);
        if (!request.no_pieces)
            scene_.place(current_grasp_pose());
        move_arm(lifted_joints_destination, "Lift after release", FAST_ARM_SCALING);
        default_pose();
    }
    catch (...)
    {
        scene_.restore_collisions();
        throw;
    }
    scene_.restore_collisions();
    srv::MovePiece::Response response;
    response.success = true;
    response.message = request.has_destination ? "Piece moved to destination." : "Pickup-and-return motion sequence completed.";
    return response;
}
}  // namespace ludo_player
