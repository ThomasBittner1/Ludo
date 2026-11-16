#include <ludo_player/piece_mover.hpp>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <stdexcept>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <control_msgs/action/gripper_command.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

namespace ludo_player
{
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
    auto gripper_controller = rclcpp_action::create_client<control_msgs::action::GripperCommand>(
        node, "gripper_controller/gripper_cmd");
    if (!arm_controller->wait_for_action_server(std::chrono::seconds(10)) ||
        !gripper_controller->wait_for_action_server(std::chrono::seconds(10)))
        throw std::runtime_error("Arm or gripper controller is unavailable.");
    arm_interface_.setEndEffectorLink("piece_grasp_frame");
    arm_interface_.setPoseReferenceFrame("world");
    arm_interface_.setPlanningTime(5.0);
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

void PieceMover::move_arm(const std::map<std::string, double>& target, const std::string& stage_name)
{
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

void PieceMover::move_gripper(const std::string& posture_name)
{
    gripper_interface_.setStartStateToCurrentState();
    if (!gripper_interface_.setNamedTarget(posture_name))
        throw std::runtime_error("Unknown gripper posture: " + posture_name);
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    const auto planned = gripper_interface_.plan(plan);
    if (planned != moveit::core::MoveItErrorCode::SUCCESS ||
        gripper_interface_.execute(plan) != moveit::core::MoveItErrorCode::SUCCESS)
        throw std::runtime_error("Could not move the gripper to " + posture_name + ".");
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
    scene_.allow_contact(scene_.ids(), arm_interface_.getRobotModel()->getLinkModelNames());
    try
    {
        move_arm(joints, "Jog grasp");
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
    move_arm(default_joints_, "Default pose");
    srv::DefaultPose::Response response;
    response.success = true;
    response.message = "Robot returned to its initial position.";
    return response;
}

srv::MovePiece::Response PieceMover::move(const srv::MovePiece::Request& request)
{
    if (const auto held_id = scene_.held_piece())
        throw std::invalid_argument("The robot is already holding piece " + std::to_string(*held_id) +
                                    ". Restart the simulation before moving another piece.");
    Scene::validate_position(request.base);
    const auto object = scene_.piece(request.id);
    const auto& destination = request.base.point;
    if (destination.x < BOARD_FRONT_X + PIECE_RADIUS ||
        destination.x > BOARD_FRONT_X + BOARD_SIZE - PIECE_RADIUS ||
        std::abs(destination.y) > BOARD_SIZE / 2 - PIECE_RADIUS)
        throw std::invalid_argument("The target must be inside the board.");
    for (const auto id : scene_.ids())
    {
        if (id == request.id)
            continue;
        const auto other = scene_.piece(id).pose.position;
        if (std::hypot(other.x - destination.x, other.y - destination.y) < 2 * PIECE_RADIUS + 0.001)
            throw std::invalid_argument("Another piece occupies that target.");
    }
    auto target = destination;
    target.z += PIECE_HEIGHT / 2;
    auto above_target = target;
    above_target.z += 0.04;
    const auto place_joints = arm_target(target, request.joint_offsets, request.bend);
    const auto above_place_joints = arm_target(above_target, request.joint_offsets, request.bend);
    auto source = object.pose.position;
    auto above_source = source;
    above_source.z += 0.04;
    const auto grasp_joints = arm_target(source, request.joint_offsets, request.bend);
    const auto above_grasp_joints = arm_target(above_source, request.joint_offsets, request.bend);
    srv::MovePiece::Response response;
    try
    {
        auto grasp_contact_names = touch_link_names_;
        grasp_contact_names.push_back("ludo_board");
        scene_.allow_contact(request.id, grasp_contact_names);
        move_gripper("piece_open");
        move_arm(above_grasp_joints, "Approach piece");
        move_arm(grasp_joints, "Lower to piece");
        move_gripper("close");
        scene_.attach(request.id, arm_interface_.getCurrentPose().pose, touch_link_names_);
        move_arm(above_grasp_joints, "Lift piece");
        scene_.restore_collisions();
        move_arm(above_place_joints, "Carry piece");
        scene_.restore_collisions();
        scene_.allow_contact(request.id, {"ludo_board"});
        move_arm(place_joints, "Lower to target");
        move_gripper("piece_open");
        response.center = scene_.place(request.id, arm_interface_.getCurrentPose().pose);
        scene_.restore_collisions();
        // Allow the open fingers to retreat from the piece just released.
        scene_.allow_contact(request.id, touch_link_names_);
        move_arm(above_place_joints, "Retract gripper");
        scene_.restore_collisions();
        response.success = true;
        response.message = "Moved piece " + std::to_string(request.id) + ".";
    }
    catch (const std::exception& error)
    {
        response.success = false;
        response.message = error.what();
        if (scene_.held_piece())
            response.message += " The robot is still holding the piece; restart the simulation before moving another piece.";
        else if (response.center.position.z != 0.0)
            response.message += " The piece was placed, but the gripper did not finish retracting.";
        scene_.restore_collisions();
    }
    return response;
}
}  // namespace ludo_player
