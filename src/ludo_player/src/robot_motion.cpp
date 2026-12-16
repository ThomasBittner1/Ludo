#include <ludo_player/robot_motion.hpp>
#include <ludo_player/calibrated_arm_execution.hpp>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <future>
#include <stdexcept>
#include <angles/angles.h>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <control_msgs/action/gripper_command.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

namespace ludo_player
{
RobotMotion::RobotMotion(const rclcpp::Node::SharedPtr& node, Scene& scene, MotionSafety& motion_safety,
                         JointCalibration& joint_calibration)
    : node_(node), scene_(scene), motion_safety_(motion_safety), joint_calibration_(joint_calibration),
      arm_interface_(node, "arm"), gripper_interface_(node, "gripper")
{
    if (node->has_parameter("default_joint_positions"))
    {
        const auto home_joint_radians = node->get_parameter("default_joint_positions").as_double_array();
        if (home_joint_radians.size() != 4 ||
            !std::all_of(home_joint_radians.begin(), home_joint_radians.end(),
                         [](double joint_radians) { return std::isfinite(joint_radians); }))
            throw std::invalid_argument("The startup pose must contain four finite joint angles in radians.");
        for (std::size_t index = 0; index < home_joint_radians.size(); ++index)
            motor_home_joint_radians_["joint" + std::to_string(index + 1)] = home_joint_radians[index];
    }
    calibrated_arm_execution_ = std::make_shared<CalibratedArmExecution>(
        node_, arm_interface_.getRobotModel(), joint_calibration_,
        node_->get_parameter_or<bool>("apply_joint_calibration", true));
    joint_calibration_state_publisher_ = node_->create_publisher<msg::JointCalibrationState>(
        "/joint_calibration_state", rclcpp::QoS(1).reliable().transient_local());
    publish_joint_calibration_state();
    arm_controller_ = rclcpp_action::create_client<control_msgs::action::FollowJointTrajectory>(
        node, "arm_controller/follow_joint_trajectory");
    gripper_controller_ = rclcpp_action::create_client<control_msgs::action::GripperCommand>(
        node, "gripper_controller/gripper_cmd");
    if (!arm_controller_->wait_for_action_server(std::chrono::seconds(10)) ||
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

std::map<std::string, double> RobotMotion::nominal_home_joint_radians() const
{
    return calibrated_arm_execution_->nominal_home(motor_home_joint_radians_);
}

void RobotMotion::move_arm(const std::map<std::string, double>& target_joint_radians,
                           const std::string& stage_name, double velocity_scaling, double acceleration_scaling,
                           bool require_precise_goal)
{
    motion_safety_.require_motion_allowed();
    RCLCPP_INFO(node_->get_logger(), "Planning %s (velocity %.3f, acceleration %.3f).", stage_name.c_str(),
                velocity_scaling, acceleration_scaling);
    arm_interface_.setMaxVelocityScalingFactor(velocity_scaling);
    arm_interface_.setMaxAccelerationScalingFactor(acceleration_scaling);
    arm_interface_.setStartStateToCurrentState();
    if (!arm_interface_.setJointValueTarget(target_joint_radians))
        throw std::runtime_error(stage_name + ": invalid joint target.");
    moveit::planning_interface::MoveGroupInterface::Plan arm_motion_plan;
    const auto planning_result = arm_interface_.plan(arm_motion_plan);
    if (planning_result != moveit::core::MoveItErrorCode::SUCCESS)
    {
        auto planning_error_message =
            stage_name + ": planning failed (MoveIt code " + std::to_string(planning_result.val) + ")";
        if (!planning_result.source.empty())
            planning_error_message += " [" + planning_result.source + "]";
        if (!planning_result.message.empty())
            planning_error_message += ": " + planning_result.message;
        throw std::runtime_error(planning_error_message);
    }
    RCLCPP_INFO(node_->get_logger(), "Executing %s.", stage_name.c_str());
    execute_arm_trajectory(arm_motion_plan.trajectory.joint_trajectory, stage_name, require_precise_goal,
                           velocity_scaling, acceleration_scaling);
}

void RobotMotion::execute_arm_trajectory(const trajectory_msgs::msg::JointTrajectory& arm_trajectory,
                                         const std::string& stage_name, bool require_precise_goal,
                                         double velocity_scaling, double acceleration_scaling)
{
    motion_safety_.require_motion_allowed();
    if (arm_trajectory.joint_names.empty() || arm_trajectory.points.empty() ||
        arm_trajectory.points.front().positions.size() != arm_trajectory.joint_names.size())
        throw std::invalid_argument(stage_name + ": arm trajectory has no valid start point.");
    const auto motor_trajectory = calibrated_arm_execution_->convert_trajectory(
        arm_trajectory, velocity_scaling, acceleration_scaling);
    const auto current_robot_state = arm_interface_.getCurrentState(2.0);
    if (!current_robot_state)
        throw std::runtime_error(stage_name + ": current robot state is unavailable.");
    const double start_tolerance_radians =
        node_->get_parameter_or<double>("trajectory_execution.allowed_start_tolerance", angles::from_degrees(5.0));
    for (std::size_t joint_index = 0; joint_index < arm_trajectory.joint_names.size(); ++joint_index)
    {
        const auto& joint_name = arm_trajectory.joint_names[joint_index];
        const auto* joint = current_robot_state->getRobotModel()->getJointOfVariable(joint_name);
        if (!joint || joint->getVariableCount() != 1)
            throw std::invalid_argument(stage_name + ": unsupported arm trajectory joint " + joint_name);
        if (joint->distance(current_robot_state->getJointPositions(joint),
                            &arm_trajectory.points.front().positions[joint_index]) > start_tolerance_radians)
            throw std::runtime_error(stage_name + ": " + joint_name + " is outside the trajectory start tolerance.");
    }
    control_msgs::action::FollowJointTrajectory::Goal arm_goal;
    arm_goal.trajectory = motor_trajectory;
    if (require_precise_goal)
    {
        double arm_goal_tolerance_degrees = 1.0;
        if (stage_name == "Lower to pickup")
            arm_goal_tolerance_degrees = 0.5;
        for (const auto& joint_name : arm_trajectory.joint_names)
        {
            control_msgs::msg::JointTolerance goal_tolerance;
            goal_tolerance.name = joint_name;
            goal_tolerance.position = angles::from_degrees(arm_goal_tolerance_degrees);
            arm_goal.goal_tolerance.push_back(goal_tolerance);
        }
    }
    if (!arm_controller_->action_server_is_ready())
        throw std::runtime_error(stage_name + ": arm controller is unavailable.");
    rclcpp_action::ClientGoalHandle<control_msgs::action::FollowJointTrajectory>::SharedPtr arm_goal_handle;
    {
        MotionSafety::GoalSubmissionScope goal_submission(motion_safety_);
        auto arm_goal_future = arm_controller_->async_send_goal(arm_goal);
        const bool acknowledgement_timed_out =
            arm_goal_future.wait_for(std::chrono::seconds(2)) != std::future_status::ready;
        // Keep the reservation until acceptance resolves, so a delayed goal cannot outlive reset.
        arm_goal_handle = arm_goal_future.get();
        if (acknowledgement_timed_out)
        {
            if (arm_goal_handle)
                arm_controller_->async_cancel_goal(arm_goal_handle);
            throw std::runtime_error(stage_name + ": arm controller did not acknowledge the goal within 2 seconds.");
        }
    }
    motion_safety_.require_motion_allowed();
    if (!arm_goal_handle)
        throw std::runtime_error(stage_name + ": arm trajectory was rejected.");
    auto arm_result_future = arm_controller_->async_get_result(arm_goal_handle);
    const auto execution_timeout = std::chrono::duration<double>(
        rclcpp::Duration(motor_trajectory.points.back().time_from_start).seconds() +
        node_->get_parameter_or<double>("trajectory_execution.allowed_goal_duration_margin", 10.5));
    const auto execution_deadline_timestamp = std::chrono::steady_clock::now() + execution_timeout;
    while (arm_result_future.wait_for(std::chrono::milliseconds(10)) != std::future_status::ready)
    {
        motion_safety_.require_motion_allowed();
        if (std::chrono::steady_clock::now() >= execution_deadline_timestamp)
        {
            arm_controller_->async_cancel_goal(arm_goal_handle);
            throw std::runtime_error(stage_name + ": arm trajectory timed out.");
        }
    }
    motion_safety_.require_motion_allowed();
    const auto arm_result = arm_result_future.get();
    if (arm_result.code != rclcpp_action::ResultCode::SUCCEEDED || !arm_result.result ||
        arm_result.result->error_code != control_msgs::action::FollowJointTrajectory::Result::SUCCESSFUL)
    {
        throw std::runtime_error(stage_name + ": arm trajectory failed" +
                                 (arm_result.result ? ": " + arm_result.result->error_string : "."));
    }
    if (require_precise_goal)
    {
        const double nominal_goal_tolerance_radians =
            angles::from_degrees(stage_name == "Lower to pickup" ? 0.5 : 1.0);
        const auto settling_deadline_timestamp = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        bool nominal_goal_reached = false;
        while (!nominal_goal_reached)
        {
            motion_safety_.require_motion_allowed();
            const auto nominal_state = arm_interface_.getCurrentState(0.1);
            nominal_goal_reached = static_cast<bool>(nominal_state);
            if (nominal_state)
                for (std::size_t joint_index = 0; joint_index < arm_trajectory.joint_names.size(); ++joint_index)
                {
                    const auto* joint = nominal_state->getRobotModel()->getJointOfVariable(
                        arm_trajectory.joint_names[joint_index]);
                    nominal_goal_reached = nominal_goal_reached && joint->distance(
                        nominal_state->getJointPositions(joint),
                        &arm_trajectory.points.back().positions[joint_index]) <= nominal_goal_tolerance_radians;
                }
            if (!nominal_goal_reached)
            {
                if (std::chrono::steady_clock::now() >= settling_deadline_timestamp)
                    throw std::runtime_error(stage_name + ": nominal joint feedback did not reach the precise goal.");
                if (!rclcpp::sleep_for(std::chrono::milliseconds(20)))
                    throw std::runtime_error(stage_name + ": interrupted while checking the nominal goal.");
            }
        }
    }
}

void RobotMotion::move_gripper_gradually(double start_joint_position_m, double target_joint_position_m,
                                         double motion_scaling)
{
    motion_safety_.require_motion_allowed();
    // GripperCommand ignores trajectory timing. Limit finger speed by sending small
    // position steps every 50 ms; full scaling corresponds to 20 mm/s per finger.
    const double motion_duration_seconds =
        std::abs(target_joint_position_m - start_joint_position_m) / (0.02 * motion_scaling);
    const int position_step_count = std::max(1, static_cast<int>(std::ceil(motion_duration_seconds / 0.05)));
    RCLCPP_INFO(rclcpp::get_logger("ludo_player"), "Gradual gripper motion: %.2f seconds.", motion_duration_seconds);
    rclcpp_action::ClientGoalHandle<control_msgs::action::GripperCommand>::SharedPtr last_gripper_goal_handle;
    try
    {
        for (int position_step_index = 1; position_step_index <= position_step_count; ++position_step_index)
        {
            motion_safety_.require_motion_allowed();
            if (!rclcpp::sleep_for(std::chrono::milliseconds(50)))
                throw std::runtime_error("Gradual gripper motion interrupted.");
            control_msgs::action::GripperCommand::Goal gripper_goal;
            gripper_goal.command.position =
                start_joint_position_m +
                (target_joint_position_m - start_joint_position_m) * position_step_index / position_step_count;
            {
                MotionSafety::GoalSubmissionScope goal_submission(motion_safety_);
                auto gripper_goal_future = gripper_controller_->async_send_goal(gripper_goal);
                const bool acknowledgement_timed_out =
                    gripper_goal_future.wait_for(std::chrono::seconds(2)) != std::future_status::ready;
                last_gripper_goal_handle = gripper_goal_future.get();
                if (acknowledgement_timed_out)
                    throw std::runtime_error("Gripper controller did not acknowledge the position step within 2 seconds.");
            }
            motion_safety_.require_motion_allowed();
            if (!last_gripper_goal_handle)
                throw std::runtime_error("Gripper controller did not accept the position step.");
        }
        auto gripper_result_future = gripper_controller_->async_get_result(last_gripper_goal_handle);
        const auto gripper_deadline_timestamp = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (gripper_result_future.wait_for(std::chrono::milliseconds(10)) != std::future_status::ready)
        {
            motion_safety_.require_motion_allowed();
            if (std::chrono::steady_clock::now() >= gripper_deadline_timestamp)
                throw std::runtime_error("Gradual gripper motion timed out.");
        }
        motion_safety_.require_motion_allowed();
        const auto gripper_action_result = gripper_result_future.get();
        if (gripper_action_result.code != rclcpp_action::ResultCode::SUCCEEDED ||
            !gripper_action_result.result->reached_goal)
            throw std::runtime_error("Gripper did not reach the requested position.");
    }
    catch (...)
    {
        if (last_gripper_goal_handle)
            gripper_controller_->async_cancel_goal(last_gripper_goal_handle);
        throw;
    }
}

}  // namespace ludo_player
