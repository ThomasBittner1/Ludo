#include <ludo_player/robot_motion.hpp>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <future>
#include <stdexcept>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <control_msgs/action/gripper_command.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

namespace ludo_player
{
RobotMotion::RobotMotion(const rclcpp::Node::SharedPtr& node, Scene& scene)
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
    initialize_gripper_poses();
}

void RobotMotion::move_arm(const std::map<std::string, double>& target, const std::string& stage_name,
                          double motion_scaling)
{
    RCLCPP_INFO(node_->get_logger(), "Planning %s (arm scaling %.3f).", stage_name.c_str(), motion_scaling);
    arm_interface_.setMaxVelocityScalingFactor(motion_scaling);
    arm_interface_.setMaxAccelerationScalingFactor(motion_scaling);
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
    RCLCPP_INFO(node_->get_logger(), "Executing %s.", stage_name.c_str());
    const auto executed = arm_interface_.execute(plan);
    if (executed != moveit::core::MoveItErrorCode::SUCCESS)
        throw std::runtime_error(stage_name + ": execution failed (" + std::to_string(executed.val) + ").");
}

void RobotMotion::move_gripper_gradually(double start, double target, double motion_scaling)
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

}  // namespace ludo_player
