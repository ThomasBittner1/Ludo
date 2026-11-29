#include <ludo_player/piece_mover.hpp>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <Eigen/Geometry>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <control_msgs/action/gripper_command.hpp>
#include <moveit/kinematic_constraints/kinematic_constraint.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

namespace ludo_player
{
namespace
{
void check_dice_transfer_rotation(const std::vector<const moveit::planning_interface::MoveGroupInterface::Plan*>& plans,
                                  double pickup_angle)
{
    double previous = pickup_angle;
    double travel = 0.0;
    for (const auto* plan : plans)
    {
        const auto& trajectory = plan->trajectory.joint_trajectory;
        const auto joint = std::find(trajectory.joint_names.begin(), trajectory.joint_names.end(), "joint1");
        if (joint == trajectory.joint_names.end() || trajectory.points.empty())
            throw std::runtime_error("Dice transfer has no joint1 trajectory; refusing to start.");
        const auto index = static_cast<std::size_t>(joint - trajectory.joint_names.begin());
        for (const auto& point : trajectory.points)
        {
            if (point.positions.size() <= index || !std::isfinite(point.positions[index]))
                throw std::runtime_error("Dice transfer has an invalid joint1 trajectory; refusing to start.");
            // joint1 is bounded: wrapping across +/- pi would hide the long rotation.
            travel += std::abs(point.positions[index] - previous);
            previous = point.positions[index];
        }
    }
    if (travel > std::acos(-1.0))
        throw std::runtime_error("Dice transfer would rotate joint1 more than 180 degrees; refusing to start.");
}
}  // namespace

PieceMover::PieceMover(const rclcpp::Node::SharedPtr& node, Scene& scene)
    : node_(node), scene_(scene), arm_interface_(node, "arm"), gripper_interface_(node, "gripper")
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
    arm_interface_.setMaxVelocityScalingFactor(0.025);
    arm_interface_.setMaxAccelerationScalingFactor(0.025);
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
    const geometry_msgs::msg::Point& point, double gripper_tilt_radians, moveit::core::RobotState& state) const
{
    // The vendor's position-only IK does not constrain the grasp-frame orientation.
    const auto& [shoulder, upper, lower, tool, upper_angle] = geometry_;
    const double radial = std::hypot(point.x - shoulder.x(), point.y - shoulder.y()) + tool * std::sin(gripper_tilt_radians);
    const double height = point.z + tool * std::cos(gripper_tilt_radians) - shoulder.z();
    const double cosine = (radial * radial + height * height - upper * upper - lower * lower) /
                          (2 * upper * lower);
    if (std::abs(cosine) > 1.0 + 1e-9)
        throw std::invalid_argument("That position is outside the robot's reach.");
    for (const double elbow_angle_radians : {-std::acos(std::clamp(cosine, -1.0, 1.0)),
                                    std::acos(std::clamp(cosine, -1.0, 1.0))})
    {
        const double shoulder_angle = std::atan2(height, radial) -
                                      std::atan2(lower * std::sin(elbow_angle_radians), upper + lower * std::cos(elbow_angle_radians));
        const double joint2 = upper_angle - shoulder_angle;
        const double joint3 = -elbow_angle_radians - upper_angle;
        std::map<std::string, double> target = {
            {"joint1", std::atan2(point.y - shoulder.y(), point.x - shoulder.x())},
            {"joint2", joint2}, {"joint3", joint3}, {"joint4", std::acos(-1.0) / 2 + gripper_tilt_radians - joint2 - joint3}};
        state.setVariablePositions(target);
        state.update();
        const Eigen::Vector3d expected(point.x, point.y, point.z);
        if (state.satisfiesBounds(state.getJointModelGroup("arm")) &&
            (state.getGlobalLinkTransform("piece_grasp_frame").translation() - expected).norm() < 1e-6)
            return target;
    }
    throw std::invalid_argument("The robot cannot reach that position with the requested gripper tilt.");
}

std::map<std::string, double> PieceMover::arm_target(
    const geometry_msgs::msg::Point& point, const std::array<double, 4>& joint_offsets,
    double gripper_tilt_radians) const
{
    if (!std::isfinite(gripper_tilt_radians))
        throw std::invalid_argument("Gripper tilt must be a finite angle in radians.");
    if (!std::all_of(joint_offsets.begin(), joint_offsets.end(),
                     [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("Joint offsets must contain four finite angles in radians.");
    moveit::core::RobotState state(arm_interface_.getRobotModel());
    state.setToDefaultValues();
    auto target = nominal_arm_target(point, gripper_tilt_radians, state);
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
    const auto corrected_joints = arm_target(pickup, piece.joint_offsets, piece.gripper_tilt_radians);

    moveit::core::RobotState state(arm_interface_.getRobotModel());
    state.setToDefaultValues();
    nominal_arm_target(pickup, piece.gripper_tilt_radians, state);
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

msg::TiltRange PieceMover::tilt_intervals(
    const geometry_msgs::msg::Point& point, double min_tilt_radians, double max_tilt_radians,
    moveit::core::RobotState& state, const std::array<double, 4>* joint_offsets) const
{
    msg::TiltRange result;
    result.distance = std::hypot(point.x - geometry_.shoulder.x(), point.y - geometry_.shoulder.y());
    result.height = point.z;
    const int steps = static_cast<int>(std::ceil((max_tilt_radians - min_tilt_radians) / (std::acos(-1.0) / 1800)));
    bool in_interval = false;
    for (int index = 0; index <= steps; ++index)
    {
        const double gripper_tilt_radians = min_tilt_radians + (max_tilt_radians - min_tilt_radians) * index / steps;
        try
        {
            auto target = nominal_arm_target(point, gripper_tilt_radians, state);
            if (joint_offsets)
            {
                for (std::size_t joint = 0; joint < joint_offsets->size(); ++joint)
                    target.at("joint" + std::to_string(joint + 1)) += (*joint_offsets)[joint];
                state.setVariablePositions(target);
                if (!state.satisfiesBounds(state.getJointModelGroup("arm")))
                    throw std::invalid_argument("Calibrated arm target exceeds joint limits.");
            }
            if (!in_interval)
            {
                result.min_tilts_radians.push_back(gripper_tilt_radians);
                result.max_tilts_radians.push_back(gripper_tilt_radians);
            }
            result.max_tilts_radians.back() = gripper_tilt_radians;
            in_interval = true;
        }
        catch (const std::invalid_argument&)
        {
            in_interval = false;
        }
    }
    return result;
}

srv::GetTiltRanges::Response PieceMover::tilt_ranges(const srv::GetTiltRanges::Request& request) const
{
    if (!std::all_of(request.heights.begin(), request.heights.end(),
                     [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("Tilt table heights must be finite world Z coordinates in metres.");
    auto model = arm_interface_.getRobotModel();
    double min_tilt_radians = -std::acos(-1.0) / 2;
    double max_tilt_radians = min_tilt_radians;
    for (const auto* name : {"joint2", "joint3", "joint4"})
    {
        const auto& bounds = model->getVariableBounds(name);
        min_tilt_radians += bounds.min_position_;
        max_tilt_radians += bounds.max_position_;
    }
    moveit::core::RobotState state(model);
    state.setToDefaultValues();
    srv::GetTiltRanges::Response response;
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
            response.ranges.push_back(tilt_intervals(point, min_tilt_radians, max_tilt_radians, state));
        }
    response.success = true;
    return response;
}

void PieceMover::move_arm(const std::map<std::string, double>& target, const std::string& stage_name,
                          double motion_scaling)
{
    execute_arm(plan_arm(target, stage_name, motion_scaling), stage_name);
}

moveit::planning_interface::MoveGroupInterface::Plan PieceMover::plan_arm(
    const std::map<std::string, double>& target, const std::string& stage_name,
    double motion_scaling, const moveit::core::RobotState* start_state,
    const moveit_msgs::msg::Constraints* constraints)
{
    RCLCPP_INFO(node_->get_logger(), "Planning %s (arm scaling %.3f).", stage_name.c_str(), motion_scaling);
    arm_interface_.setMaxVelocityScalingFactor(motion_scaling);
    arm_interface_.setMaxAccelerationScalingFactor(motion_scaling);
    arm_interface_.clearPathConstraints();
    try
    {
        if (constraints)
        {
            const auto planning_scene = scene_.snapshot(arm_interface_.getRobotModel());
            auto checked_start = start_state ? *start_state : planning_scene->getCurrentState();
            checked_start.update();
            auto goal = checked_start;
            goal.setVariablePositions(target);
            goal.update();
            kinematic_constraints::KinematicConstraintSet containment(arm_interface_.getRobotModel());
            if (!containment.add(*constraints, planning_scene->getTransforms()))
                throw std::runtime_error(stage_name + ": invalid dice containment constraints.");
            if (!containment.decide(checked_start).satisfied)
                throw std::runtime_error(stage_name + ": the held dice starts outside the bowl.");
            if (!containment.decide(goal).satisfied)
                throw std::runtime_error(stage_name + ": the target puts the held dice outside the bowl.");
            arm_interface_.setPathConstraints(*constraints);
            arm_interface_.setStartState(checked_start);
        }
        else if (start_state)
            arm_interface_.setStartState(*start_state);
        else
            arm_interface_.setStartStateToCurrentState();
        if (!arm_interface_.setJointValueTarget(target))
            throw std::runtime_error(stage_name + ": invalid joint target.");
        moveit::planning_interface::MoveGroupInterface::Plan plan;
        const auto planned = arm_interface_.plan(plan);
        if (planned != moveit::core::MoveItErrorCode::SUCCESS)
        {
            auto message = stage_name + ": planning failed (MoveIt code " + std::to_string(planned.val) + ")";
            if (!planned.source.empty())
                message += " [" + planned.source + "]";
            if (!planned.message.empty())
                message += ": " + planned.message;
            throw std::runtime_error(message);
        }
        arm_interface_.clearPathConstraints();
        arm_interface_.setStartStateToCurrentState();
        return plan;
    }
    catch (...)
    {
        arm_interface_.clearPathConstraints();
        arm_interface_.setStartStateToCurrentState();
        throw;
    }
}

void PieceMover::execute_arm(const moveit::planning_interface::MoveGroupInterface::Plan& plan,
                             const std::string& stage_name)
{
    RCLCPP_INFO(node_->get_logger(), "Executing %s.", stage_name.c_str());
    const auto executed = arm_interface_.execute(plan);
    if (executed != moveit::core::MoveItErrorCode::SUCCESS)
        throw std::runtime_error(stage_name + ": execution failed (" + std::to_string(executed.val) + ").");
}

void PieceMover::wait_for_arm_to_settle(const moveit::planning_interface::MoveGroupInterface::Plan& next_plan,
                                       const std::string& stage_name)
{
    const auto& trajectory = next_plan.trajectory.joint_trajectory;
    if (trajectory.joint_names.empty() || trajectory.points.empty() ||
        trajectory.points.front().positions.size() != trajectory.joint_names.size())
        throw std::runtime_error(stage_name + ": missing planned start positions.");
    const auto& expected = trajectory.points.front().positions;
    if (!std::all_of(expected.begin(), expected.end(), [](double position) { return std::isfinite(position); }))
        throw std::runtime_error(stage_name + ": invalid planned start positions.");
    // Settle within the same one-degree tolerance used for execution.
    const double position_tolerance =
        node_->get_parameter_or<double>("trajectory_execution.allowed_start_tolerance", std::acos(-1.0) / 180);
    constexpr double movement_tolerance = 0.005;
    constexpr auto settling_timeout = std::chrono::seconds(20);
    const auto started = std::chrono::steady_clock::now();
    const auto deadline = started + settling_timeout;
    std::optional<std::chrono::steady_clock::time_point> stable_since;
    std::optional<std::chrono::steady_clock::time_point> last_sample;
    std::vector<double> anchor;
    std::vector<double> measured;
    RCLCPP_INFO(node_->get_logger(), "%s: waiting up to %d seconds for arm joints to settle.",
                stage_name.c_str(), static_cast<int>(settling_timeout.count()));
    while (rclcpp::ok() && std::chrono::steady_clock::now() < deadline)
    {
        const double remaining = std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
        const auto state = arm_interface_.getCurrentState(std::min(0.1, std::max(0.0, remaining)));
        if (!rclcpp::ok())
            throw std::runtime_error(stage_name + ": settling wait interrupted.");
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline)
            break;
        if (state)
        {
            measured.clear();
            double error = 0.0;
            bool finite = true;
            for (std::size_t index = 0; index < expected.size(); ++index)
            {
                const double position = state->getVariablePosition(trajectory.joint_names[index]);
                measured.push_back(position);
                finite = finite && std::isfinite(position);
                error = std::max(error, std::abs(position - expected[index]));
            }
            last_sample = now;
            if (finite && error <= position_tolerance)
            {
                bool moving = false;
                if (stable_since)
                    for (std::size_t index = 0; index < measured.size(); ++index)
                        moving = moving || std::abs(measured[index] - anchor[index]) > movement_tolerance;
                if (!stable_since || moving)
                {
                    anchor = measured;
                    stable_since = now;
                }
                if (now - *stable_since >= std::chrono::milliseconds(200))
                {
                    RCLCPP_INFO(node_->get_logger(), "%s: joints settled after %.2f s; maximum error %.6f rad.",
                                stage_name.c_str(), std::chrono::duration<double>(now - started).count(), error);
                    return;
                }
            }
            else
                stable_since.reset();
        }
        else
            stable_since.reset();
        const auto pause = std::min(deadline - std::chrono::steady_clock::now(),
                                    std::chrono::steady_clock::duration(std::chrono::milliseconds(50)));
        if (pause > std::chrono::steady_clock::duration::zero() && !rclcpp::sleep_for(pause))
            throw std::runtime_error(stage_name + ": settling wait interrupted.");
    }
    if (!rclcpp::ok())
        throw std::runtime_error(stage_name + ": settling wait interrupted.");
    std::ostringstream message;
    message << stage_name << ": arm joints did not settle within " << settling_timeout.count() << " seconds.";
    if (last_sample)
    {
        message << " Last feedback "
                << std::chrono::duration<double>(std::chrono::steady_clock::now() - *last_sample).count()
                << " s ago; positions/errors in radians:";
        for (std::size_t index = 0; index < measured.size(); ++index)
            message << " " << trajectory.joint_names[index] << " expected=" << expected[index]
                    << " measured=" << measured[index] << " error=" << std::abs(measured[index] - expected[index]) << ";";
    }
    else
        message << " No fresh joint feedback received.";
    RCLCPP_ERROR(node_->get_logger(), "%s", message.str().c_str());
    throw std::runtime_error(message.str());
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
    const auto joints = arm_target(target, request.joint_offsets, request.gripper_tilt_radians);
    scene_.allow_contact(arm_interface_.getRobotModel()->getLinkModelNames(), /*all_pieces=*/true);
    try
    {
        move_arm(joints, "Jog grasp", 0.025);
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
    const auto current = arm_interface_.getCurrentState(2.0);
    if (!current)
        throw std::runtime_error("Current robot state is unavailable.");

    auto approach = pickup;
    approach.z += 0.03;
    const double release_tilt_radians = -std::acos(-1.0) / 4;  // Tilt 45 degrees outward from vertically down.
    // Validate the requested poses before the first gripper or arm motion.
    const auto target = [&](const geometry_msgs::msg::Point& point, double gripper_tilt_radians, const std::string& stage) {
        try
        {
            return arm_target(point, request.joint_offsets, gripper_tilt_radians);
        }
        catch (const std::invalid_argument& error)
        {
            throw std::invalid_argument(stage + ": " + error.what());
        }
    };
    const auto pickup_joints = target(pickup, 0.0, "Dice pickup");
    double min_tilt_radians = -std::acos(-1.0) / 2;
    double max_tilt_radians = min_tilt_radians;
    for (const auto* name : {"joint2", "joint3", "joint4"})
    {
        const auto& bounds = arm_interface_.getRobotModel()->getVariableBounds(name);
        min_tilt_radians += bounds.min_position_;
        max_tilt_radians += bounds.max_position_;
    }
    auto reference = *current;
    const auto intervals = tilt_intervals(approach, min_tilt_radians, max_tilt_radians, reference, &request.joint_offsets);
    std::optional<double> approach_tilt_radians;
    for (std::size_t index = 0; index < intervals.min_tilts_radians.size(); ++index)
    {
        const double low_tilt_radians = intervals.min_tilts_radians[index];
        const double high_tilt_radians = intervals.max_tilts_radians[index];
        const double margin_radians = std::min(std::acos(-1.0) / 1800, (high_tilt_radians - low_tilt_radians) / 2);  // 0.1 degrees.
        const double candidate_tilt_radians = std::clamp(0.0, low_tilt_radians + margin_radians, high_tilt_radians - margin_radians);
        if (!approach_tilt_radians || std::abs(candidate_tilt_radians) < std::abs(*approach_tilt_radians))
            approach_tilt_radians = candidate_tilt_radians;
    }
    if (!approach_tilt_radians)
        throw std::runtime_error("Dice approach: no reachable tilt at 3 cm above pickup.");
    const auto approach_joints = target(approach, *approach_tilt_radians, "Dice approach");
    RCLCPP_INFO(node_->get_logger(), "Dice approach tilt: %.1f degrees.", *approach_tilt_radians * 180 / std::acos(-1.0));
    const auto with_bowl_contact = [&](const auto& operation) {
        scene_.with_bowl_collisions_disabled(arm_interface_.getRobotModel()->getLinkModelNames(), operation);
    };
    moveit::planning_interface::MoveGroupInterface::Plan lift_plan;
    moveit::planning_interface::MoveGroupInterface::Plan transfer_plan;
    if (!request.move_to_pickup_only)
    {
        const auto release = scene_.dice_release_position(pickup.z + 0.1125);
        const auto release_joints = target(release, release_tilt_radians, "Dice release above box_mid");
        if (std::abs(release_joints.at("joint1") - pickup_joints.at("joint1")) > std::acos(-1.0))
            throw std::runtime_error("Dice release would cross joint1's angle limit; refusing to start.");

        // Check the carrying motion before any movement, including planner detours.
        // The empty-gripper approach and return home may still require 270-degree turns.
        moveit::core::RobotState lift_start(*current);
        lift_start.setVariablePositions(pickup_joints);
        lift_start.setVariablePositions(gripper_interface_.getNamedTargetValues("dice_close"));
        lift_start.update();
        // Reuse the reachable near-vertical approach pose, now with the dice held.
        with_bowl_contact([&] {
            lift_plan = plan_arm(approach_joints, "Lift dice 3 cm", 0.025,
                                 &lift_start, &scene_.dice_transfer_constraints());
        });
        auto transfer_start = lift_start;
        transfer_start.setVariablePositions(approach_joints);
        transfer_start.update();
        scene_.with_long_bowl_extension([&] {
            transfer_plan = plan_arm(release_joints, "Dice transfer above box_mid", 0.10,
                                     &transfer_start, &scene_.dice_transfer_constraints());
        });
        check_dice_transfer_rotation({&lift_plan, &transfer_plan}, pickup_joints.at("joint1"));
    }
    auto approach_start = *current;
    approach_start.setVariablePositions(gripper_interface_.getNamedTargetValues("dice_open"));
    approach_start.update();
    const auto approach_plan = plan_arm(approach_joints, "Approach dice", 1.0, &approach_start);
    auto lower_start = approach_start;
    lower_start.setVariablePositions(approach_joints);
    lower_start.update();
    moveit::planning_interface::MoveGroupInterface::Plan lower_plan;
    with_bowl_contact([&] {
        lower_plan = plan_arm(pickup_joints, "Lower to dice", 0.01, &lower_start);
    });
    move_gripper("dice_open");
    execute_arm(approach_plan, "Approach dice");
    wait_for_arm_to_settle(lower_plan, "Lower to dice");
    with_bowl_contact([&] {
        execute_arm(lower_plan, "Lower to dice");
        if (!request.move_to_pickup_only)
        {
            move_gripper("dice_close");
            wait_for_arm_to_settle(lift_plan, "Lift dice 3 cm");
            execute_arm(lift_plan, "Lift dice 3 cm");
        }
    });
    if (request.move_to_pickup_only)
    {
        srv::RollDice::Response response;
        response.success = true;
        response.message = "Robot moved to dice position.";
        return response;
    }
    scene_.with_long_bowl_extension([&] {
        wait_for_arm_to_settle(transfer_plan, "Dice transfer above box_mid");
        execute_arm(transfer_plan, "Checked dice transfer above box_mid with 45-degree outward tilt");
        move_gripper("dice_open");
    });
    default_pose();

    srv::RollDice::Response response;
    response.success = true;
    response.message = "Dice released at the midpoint of box_mid points " +
        std::to_string(DICE_RELEASE_CORNERS[0]) + " and " + std::to_string(DICE_RELEASE_CORNERS[1]) +
        ", 11.25 cm higher than pickup with a 45-degree outward tilt; robot returned to its initial position.";
    return response;
}

}  // namespace ludo_player
