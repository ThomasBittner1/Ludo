#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <stdexcept>
#include <vector>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <control_msgs/action/gripper_command.hpp>
#include <control_msgs/msg/dynamic_joint_state.hpp>
#include <control_msgs/msg/joint_trajectory_controller_state.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/u_int64.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <std_srvs/srv/trigger.hpp>

namespace ludo_player
{
class MotionSafety
{
public:
    explicit MotionSafety(const rclcpp::Node::SharedPtr& node);
    class MotionScope
    {
    public:
        explicit MotionScope(MotionSafety& safety, std::optional<std::uint64_t> expected_generation = std::nullopt)
            : safety_(safety) { safety_.begin_motion(expected_generation); }
        ~MotionScope() { safety_.end_motion(); }
        MotionScope(const MotionScope&) = delete;
        MotionScope& operator=(const MotionScope&) = delete;
    private:
        MotionSafety& safety_;
    };
    // Keep the reservation until the controller's goal-acceptance future resolves.
    class GoalSubmissionScope
    {
    public:
        explicit GoalSubmissionScope(MotionSafety& safety) : safety_(safety) { safety_.begin_goal_submission(); }
        ~GoalSubmissionScope() { safety_.end_goal_submission(); }
        GoalSubmissionScope(const GoalSubmissionScope&) = delete;
        GoalSubmissionScope& operator=(const GoalSubmissionScope&) = delete;
    private:
        MotionSafety& safety_;
    };
    template<class Action>
    typename rclcpp_action::ClientGoalHandle<Action>::SharedPtr send_goal_and_wait_for_acceptance(
        const std::shared_ptr<rclcpp_action::Client<Action>>& controller,
        const typename Action::Goal& goal, const std::string& timeout_message)
    {
        auto goal_submission = std::make_shared<GoalSubmissionScope>(*this);
        typename rclcpp_action::Client<Action>::SendGoalOptions options;
        // The response callback retains the reservation even after the caller times out.
        options.goal_response_callback =
            [goal_submission](typename rclcpp_action::ClientGoalHandle<Action>::SharedPtr) {};
        auto goal_future = controller->async_send_goal(goal, options);
        if (goal_future.wait_for(std::chrono::seconds(2)) == std::future_status::ready)
            return goal_future.get();
        else // A latched stop blocks new motion and cancels any goal accepted later.
        {
            trigger_stop(timeout_message);
            throw std::runtime_error(timeout_message);
        }
    }
    void begin_motion(std::optional<std::uint64_t> expected_generation = std::nullopt);
    void end_motion();
    void begin_goal_submission();
    void end_goal_submission();
    void require_motion_allowed() const;
    // Fresh raw controller positions in joint1..joint4 order, or no value if unavailable.
    std::optional<std::array<double, 4>> arm_motor_joint_radians() const;
    std::uint64_t stop_generation() const;
    void trigger_stop(const std::string& reason);

private:
    using SteadyClock = std::chrono::steady_clock;
    using ArmAction = control_msgs::action::FollowJointTrajectory;
    using GripperAction = control_msgs::action::GripperCommand;
    template<class Future> struct PendingControllerRequest
    {
        Future future;
        std::uint64_t stop_cycle;
    };
    template<class Action> struct ControllerStopState
    {
        using Client = rclcpp_action::Client<Action>;
        typename Client::SharedPtr client;
        std::vector<PendingControllerRequest<std::shared_future<typename Client::CancelResponse::SharedPtr>>> pending_cancellations;
        std::vector<PendingControllerRequest<std::shared_future<typename rclcpp_action::ClientGoalHandle<Action>::SharedPtr>>> pending_holds;
        SteadyClock::time_point last_cancellation_timestamp{};
        SteadyClock::time_point last_hold_request_timestamp{};
        bool cancellation_accepted = false;
        bool hold_accepted = false;
    };
    struct JointFeedback
    {
        // ROS joint units: radians for the arm and metres for the gripper.
        double joint_position = 0.0;
        double joint_velocity = 0.0;
        SteadyClock::time_point measurement_timestamp{};
        bool is_valid = false;
    };
    struct MotorCurrent
    {
        double current_ma = 0.0;
        double current_limit_ma = 0.0;
        std::int64_t source_timestamp_ns = 0;
        SteadyClock::time_point measurement_timestamp{};
        std::optional<SteadyClock::time_point> overcurrent_since_timestamp;
        bool is_valid = false;
    };
    void receive_arm_state(const control_msgs::msg::JointTrajectoryControllerState& message);
    void receive_joint_state(const sensor_msgs::msg::JointState& message);
    void receive_motor_state(const control_msgs::msg::DynamicJointState& message);
    bool update_position_feedback(const std::vector<std::string>& names, const std::vector<double>& positions,
                        const std::vector<double>& velocities, std::size_t first, std::size_t count,
                        const builtin_interfaces::msg::Time& stamp);
    template<class Action> void update_controller(ControllerStopState<Action>& controller, const typename Action::Goal& hold, bool hold_ready);
    void update_stop();
    void update_torque_off();
    void latch_stop(const std::string& reason, bool request_torque_off);
    void restart_stop_cycle();
    void reset_stop(std_srvs::srv::Trigger::Response& response);
    void publish_status();
    void require_motion_allowed_locked() const;
    bool position_feedback_is_fresh() const;
    bool configured_currents_are_normal() const;
    std::optional<SteadyClock::time_point> measurement_timestamp(const builtin_interfaces::msg::Time& stamp) const;

    rclcpp::Node::SharedPtr node_;
    rclcpp::CallbackGroup::SharedPtr callback_group_;
    rclcpp::Subscription<control_msgs::msg::JointTrajectoryControllerState>::SharedPtr arm_state_subscription_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_subscription_;
    rclcpp::Subscription<control_msgs::msg::DynamicJointState>::SharedPtr motor_current_subscription_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_publisher_;
    rclcpp::Publisher<std_msgs::msg::UInt64>::SharedPtr generation_publisher_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr stop_service_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_service_;
    rclcpp::TimerBase::SharedPtr supervision_timer_;
    ControllerStopState<ArmAction> arm_controller_stop_;
    ControllerStopState<GripperAction> gripper_controller_stop_;
    rclcpp::Client<std_srvs::srv::SetBool>::SharedPtr torque_off_client_;
    std::optional<rclcpp::Client<std_srvs::srv::SetBool>::FutureAndRequestId> torque_off_request_future_;
    SteadyClock::time_point last_torque_off_request_timestamp_{};
    mutable std::mutex state_mutex_;
    const std::array<std::string, 5> joint_names_{{"joint1", "joint2", "joint3", "joint4", "gripper_left_joint"}};
    std::array<JointFeedback, 5> joint_feedback_{};
    std::array<MotorCurrent, 5> motor_currents_{};
    std::array<std::optional<double>, 5> hold_joint_positions_{};
    std::array<double, 4> arm_reference_positions_radians_{};
    std::int64_t arm_feedback_source_timestamp_ns_ = 0;
    std::int64_t gripper_feedback_source_timestamp_ns_ = 0;
    double feedback_timeout_seconds_;
    double overcurrent_duration_seconds_;
    double arm_reset_velocity_radians_per_second_;
    double gripper_reset_velocity_m_per_second_;
    unsigned int active_motion_counter_ = 0;
    unsigned int pending_goal_submission_counter_ = 0;
    std::uint64_t stop_generation_ = 0;
    std::uint64_t stop_cycle_ = 0;
    bool current_supervision_enabled_ = false;
    bool stop_latched_ = false;
    bool torque_off_latched_ = false;
    bool arm_hold_confirmed_ = false;
    std::string stop_reason_;
    std::string torque_off_request_status_;
};
}  // namespace ludo_player
