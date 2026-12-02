#include <ludo_player/robot_motion.hpp>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <angles/angles.h>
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

void RobotMotion::wait_for_state(const moveit::core::RobotState& target, const std::string& group_name,
                                 double timeout_seconds, const std::string& stage_name)
{
    if (!std::isfinite(timeout_seconds) || timeout_seconds <= 0.0)
        throw std::invalid_argument(stage_name + ": state wait timeout must be a positive finite number of seconds.");
    const auto* group = target.getRobotModel()->getJointModelGroup(group_name);
    if (!group || group->getActiveJointModels().empty())
        throw std::invalid_argument(stage_name + ": no active joints in group '" + group_name + "'.");
    const double angular_tolerance = node_->get_parameter_or<double>(
        "trajectory_execution.allowed_start_tolerance", angles::from_degrees(2.0));
    if (!std::isfinite(angular_tolerance) || angular_tolerance <= 0.0)
        throw std::invalid_argument(stage_name + ": joint-state tolerance must be positive and finite.");

    std::vector<double> tolerances;
    for (const auto* joint : group->getActiveJointModels())
    {
        const auto* positions = target.getJointPositions(joint);
        if (!std::all_of(positions, positions + joint->getVariableCount(),
                         [](double position) { return std::isfinite(position); }))
            throw std::invalid_argument(stage_name + ": target position for " + joint->getName() + " is not finite.");
        const double default_tolerance = joint->getType() == moveit::core::JointModel::PRISMATIC ?
            0.001 : angular_tolerance;
        double tolerance = node_->get_parameter_or<double>(
            "trajectory_execution.allowed_start_tolerance_joints." + joint->getName(), default_tolerance);
        // Negative per-joint overrides keep the group's default tolerance.
        if (tolerance < 0.0)
            tolerance = default_tolerance;
        if (!std::isfinite(tolerance))
            throw std::invalid_argument(stage_name + ": tolerance for " + joint->getName() + " is not finite.");
        // Leave margin for MoveIt's independent measurement when it validates
        // the next trajectory, rather than accepting the execution boundary.
        tolerances.push_back(0.5 * tolerance);
    }

    const auto start = std::chrono::steady_clock::now();
    const auto deadline = start + std::chrono::duration<double>(timeout_seconds);
    constexpr double settling_seconds = 0.2;
    std::optional<std::chrono::steady_clock::time_point> settled_since;
    const auto context = node_->get_node_base_interface()->get_context();
    std::string last_mismatch = "no fresh joint state received";
    RCLCPP_INFO(node_->get_logger(),
                "%s: waiting up to %.3f seconds for %s joints to stay within half the execution tolerance for %.3f seconds.",
                stage_name.c_str(), timeout_seconds, group_name.c_str(), settling_seconds);
    while (rclcpp::ok(context))
    {
        const double remaining = std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count();
        if (remaining <= 0.0)
            break;
        // A positive bounded wait asks MoveIt for a fresh measurement, not a cached state.
        const auto actual = arm_interface_.getCurrentState(std::min(0.1, remaining));
        if (actual)
        {
            std::ostringstream mismatch;
            mismatch << std::fixed << std::setprecision(3);
            for (std::size_t index = 0; index < group->getActiveJointModels().size(); ++index)
            {
                const auto* joint = group->getActiveJointModels()[index];
                const auto* measured = actual->getJointPositions(joint);
                const auto* expected = target.getJointPositions(joint);
                const bool finite = std::all_of(measured, measured + joint->getVariableCount(),
                                                [](double position) { return std::isfinite(position); });
                const double error = finite ? joint->distance(measured, expected) : INFINITY;
                if (std::isfinite(error) && error <= tolerances[index])
                    continue;
                if (mismatch.tellp() > 0)
                    mismatch << "; ";
                if (!finite || !std::isfinite(error))
                {
                    mismatch << joint->getName() << " has an invalid measured position";
                    continue;
                }
                const bool prismatic = joint->getType() == moveit::core::JointModel::PRISMATIC;
                const double scale = prismatic ? 1000.0 : angles::to_degrees(1.0);
                const char* units = prismatic ? " mm" : " deg";
                mismatch << joint->getName() << " measured " << measured[0] * scale
                         << units << ", target " << expected[0] * scale
                         << units << ", error " << error * scale << units
                         << " (settling tolerance " << tolerances[index] * scale << units << ")";
            }
            last_mismatch = mismatch.str();
            if (last_mismatch.empty())
            {
                const auto now = std::chrono::steady_clock::now();
                if (!settled_since)
                    settled_since = now;
                if (now - *settled_since >= std::chrono::duration<double>(settling_seconds) &&
                    now <= deadline && rclcpp::ok(context))
                {
                    const double elapsed = std::chrono::duration<double>(now - start).count();
                    RCLCPP_INFO(node_->get_logger(), "%s: joints settled at the target after %.3f seconds.",
                                stage_name.c_str(), elapsed);
                    return;
                }
                last_mismatch = "joints have not stayed within the settling tolerance for " +
                                std::to_string(settling_seconds) + " seconds";
            }
            else
                settled_since.reset();
        }
        else
        {
            settled_since.reset();
            last_mismatch = "no fresh joint state received";
        }
        const double pause = std::min(0.02,
            std::chrono::duration<double>(deadline - std::chrono::steady_clock::now()).count());
        if (pause > 0.0)
            rclcpp::sleep_for(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::duration<double>(pause)), context);
    }
    if (!rclcpp::ok(context))
        throw std::runtime_error(stage_name + ": state wait interrupted by ROS shutdown.");
    throw std::runtime_error(stage_name + ": timed out after " + std::to_string(timeout_seconds) +
                             " seconds waiting for " + group_name + " joints: " + last_mismatch + ".");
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
