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
PieceMover::PieceMover(const rclcpp::Node::SharedPtr& node, PieceScene& scene)
    : scene_(scene), arm_(node, "arm"), gripper_(node, "gripper")
{
    auto arm_controller = rclcpp_action::create_client<control_msgs::action::FollowJointTrajectory>(
        node, "arm_controller/follow_joint_trajectory");
    auto gripper_controller = rclcpp_action::create_client<control_msgs::action::GripperCommand>(
        node, "gripper_controller/gripper_cmd");
    if (!arm_controller->wait_for_action_server(std::chrono::seconds(10)) ||
        !gripper_controller->wait_for_action_server(std::chrono::seconds(10)))
        throw std::runtime_error("Arm or gripper controller is unavailable.");
    arm_.setEndEffectorLink("piece_grasp_frame");
    arm_.setPoseReferenceFrame("world");
    arm_.setPlanningTime(5.0);
    arm_.setMaxVelocityScalingFactor(0.3);
    arm_.setMaxAccelerationScalingFactor(0.3);
    gripper_.setPlanningTime(5.0);
    gripper_.setMaxVelocityScalingFactor(0.3);
    gripper_.setMaxAccelerationScalingFactor(0.3);
}

std::map<std::string, double> PieceMover::arm_target(const geometry_msgs::msg::Point& point) const
{
    // Solve this four-axis arm with the grasp frame pointing down. The vendor's
    // position-only IK does not constrain the finger orientation above the board.
    moveit::core::RobotState state(arm_.getRobotModel());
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

void PieceMover::move_arm(const std::map<std::string, double>& target, const std::string& stage)
{
    arm_.setStartStateToCurrentState();
    if (!arm_.setJointValueTarget(target))
        throw std::runtime_error(stage + ": invalid joint target.");
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    const auto planned = arm_.plan(plan);
    if (planned != moveit::core::MoveItErrorCode::SUCCESS)
        throw std::runtime_error(stage + ": no collision-free plan (" + std::to_string(planned.val) + ").");
    const auto executed = arm_.execute(plan);
    if (executed != moveit::core::MoveItErrorCode::SUCCESS)
        throw std::runtime_error(stage + ": execution failed (" + std::to_string(executed.val) + ").");
}

void PieceMover::move_gripper(const std::string& posture)
{
    gripper_.setStartStateToCurrentState();
    if (!gripper_.setNamedTarget(posture))
        throw std::runtime_error("Unknown gripper posture: " + posture);
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    const auto planned = gripper_.plan(plan);
    if (planned != moveit::core::MoveItErrorCode::SUCCESS ||
        gripper_.execute(plan) != moveit::core::MoveItErrorCode::SUCCESS)
        throw std::runtime_error("Could not move the gripper to " + posture + ".");
}

srv::MovePiece::Response PieceMover::move(const srv::MovePiece::Request& request)
{
    PieceScene::validate_position(request.base);
    const auto object = scene_.piece(request.id);
    if (held_id_ && *held_id_ != request.id)
        throw std::invalid_argument("The robot is holding piece " + std::to_string(*held_id_) + ". Place it first.");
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
    const auto grasp_joints = held_id_ ? std::map<std::string, double>() : arm_target(source);
    const auto above_grasp_joints = held_id_ ? std::map<std::string, double>() : arm_target(above_source);
    srv::MovePiece::Response response;
    try
    {
        if (!held_id_)
        {
            auto grasp_contacts = touch_links_;
            grasp_contacts.push_back("ludo_board");
            scene_.allow_contact(request.id, grasp_contacts);
            move_gripper("piece_open");
            move_arm(above_grasp_joints, "Approach piece");
            move_arm(grasp_joints, "Lower to piece");
            move_gripper("close");
            scene_.attach(request.id, arm_.getCurrentPose().pose, touch_links_);
            held_id_ = request.id;
            move_arm(above_grasp_joints, "Lift piece");
            scene_.restore_collisions();
        }
        else
        {
            // A failed lift can leave the held piece touching its support.
            scene_.allow_contact(request.id, {"ludo_board"});
        }
        move_arm(above_place_joints, "Carry piece");
        scene_.restore_collisions();
        scene_.allow_contact(request.id, {"ludo_board"});
        move_arm(place_joints, "Lower to target");
        move_gripper("piece_open");
        response.center = scene_.place(request.id, arm_.getCurrentPose().pose);
        held_id_.reset();
        scene_.restore_collisions();
        // Allow the open fingers to retreat from the piece just released.
        scene_.allow_contact(request.id, touch_links_);
        move_arm(above_place_joints, "Retract gripper");
        scene_.restore_collisions();
        response.success = true;
        response.message = "Moved piece " + std::to_string(request.id) + ".";
    }
    catch (const std::exception& error)
    {
        response.success = false;
        response.message = error.what();
        if (held_id_)
            response.message += " The robot is still holding the piece; choose another target to place it.";
        else if (response.center.position.z != 0.0)
            response.message += " The piece was placed, but the gripper did not finish retracting.";
        scene_.restore_collisions();
    }
    return response;
}
}  // namespace ludo_player
