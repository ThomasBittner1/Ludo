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
    arm_interface_.setMaxVelocityScalingFactor(0.3);
    arm_interface_.setMaxAccelerationScalingFactor(0.3);
    gripper_interface_.setPlanningTime(5.0);
    gripper_interface_.setMaxVelocityScalingFactor(0.3);
    gripper_interface_.setMaxAccelerationScalingFactor(0.3);
}

std::map<std::string, double> PieceMover::arm_target(const geometry_msgs::msg::Point& point) const
{
    // Solve this four-axis arm with the grasp frame pointing down. The vendor's
    // position-only IK does not constrain the finger orientation above the board.
    moveit::core::RobotState state(arm_interface_.getRobotModel());
    state.setToDefaultValues();
    state.setVariablePositions(std::map<std::string, double>{
        {"joint1", 0.0}, {"joint2", 0.0}, {"joint3", 0.0}, {"joint4", 0.0}});
    state.update();
    const Eigen::Vector3d shoulder = state.getGlobalLinkTransform("link3").translation();
    const Eigen::Vector3d elbow = state.getGlobalLinkTransform("link4").translation();
    const Eigen::Vector3d wrist = state.getGlobalLinkTransform("link5").translation();
    const Eigen::Vector3d grasp = state.getGlobalLinkTransform("piece_grasp_frame").translation();
    const double upper = (elbow - shoulder).norm();
    const double lower = (wrist - elbow).norm();
    const double tool = (grasp - wrist).norm();
    const double upper_angle = std::atan2((elbow - shoulder).z(), (elbow - shoulder).x());
    const double radial = std::hypot(point.x - shoulder.x(), point.y - shoulder.y());
    const double height = point.z + tool - shoulder.z();
    const double cosine = (radial * radial + height * height - upper * upper - lower * lower) /
                          (2 * upper * lower);
    if (std::abs(cosine) > 1.0 + 1e-9)
        throw std::invalid_argument("That position is outside the robot's reach.");
    for (const double bend : {-std::acos(std::clamp(cosine, -1.0, 1.0)),
                              std::acos(std::clamp(cosine, -1.0, 1.0))})
    {
        const double shoulder_angle = std::atan2(height, radial) -
                                      std::atan2(lower * std::sin(bend), upper + lower * std::cos(bend));
        const double joint2 = upper_angle - shoulder_angle;
        const double joint3 = -bend - upper_angle;
        std::map<std::string, double> target = {
            {"joint1", std::atan2(point.y - shoulder.y(), point.x - shoulder.x())},
            {"joint2", joint2}, {"joint3", joint3}, {"joint4", std::acos(-1.0) / 2 - joint2 - joint3}};
        state.setVariablePositions(target);
        state.update();
        const Eigen::Vector3d expected(point.x, point.y, point.z);
        if (state.satisfiesBounds(state.getJointModelGroup("arm")) &&
            (state.getGlobalLinkTransform("piece_grasp_frame").translation() - expected).norm() < 1e-6)
            return target;
    }
    throw std::invalid_argument("The robot cannot reach that position with the gripper pointing down.");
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
    const auto& delta = request.delta;
    const double distance = std::hypot(delta.x, delta.y, delta.z);
    if (!std::isfinite(distance) || distance <= 0.0 || distance > 0.002 + 1e-9)
        throw std::invalid_argument("Jog displacement must be finite and at most 2 mm.");
    if (scene_.held_piece())
        throw std::invalid_argument("Cannot jog while holding a piece.");
    const auto state = arm_interface_.getCurrentState(2.0);
    if (!state)
        throw std::runtime_error("Current robot state is unavailable.");
    const auto& grasp = state->getGlobalLinkTransform("piece_grasp_frame");
    if (grasp.linear().col(0).dot(-Eigen::Vector3d::UnitZ()) < std::cos(0.035))
        throw std::invalid_argument("Use Move robot to first so the gripper points down.");
    geometry_msgs::msg::Point target;
    target.x = grasp.translation().x() + delta.x;
    target.y = grasp.translation().y() + delta.y;
    target.z = grasp.translation().z() + delta.z;
    const auto joints = arm_target(target);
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

srv::AddPiece::Response PieceMover::move_to_piece(const srv::AddPiece::Request& request)
{
    if (scene_.held_piece())
        throw std::invalid_argument("The robot is already holding a piece.");
    auto response = scene_.add(request);
    const auto target = response.center.position;
    auto above_target = target;
    above_target.z += 0.04;
    const auto target_joints = arm_target(target);
    const auto above_joints = arm_target(above_target);
    auto contact_names = touch_link_names_;
    contact_names.push_back("ludo_board");
    scene_.allow_contact(request.id, contact_names);
    try
    {
        move_gripper("piece_open");
        move_arm(above_joints, "Approach piece");
        move_arm(target_joints, "Lower to piece");
    }
    catch (...)
    {
        scene_.restore_collisions();
        throw;
    }
    scene_.restore_collisions();
    response.message = "Robot at piece " + std::to_string(request.id) + "; gripper left open.";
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
    const auto place_joints = arm_target(target);
    const auto above_place_joints = arm_target(above_target);
    auto source = object.pose.position;
    auto above_source = source;
    above_source.z += 0.04;
    const auto grasp_joints = arm_target(source);
    const auto above_grasp_joints = arm_target(above_source);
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
