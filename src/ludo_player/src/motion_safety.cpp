#include <ludo_player/motion_safety.hpp>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace ludo_player
{
namespace
{
std::int64_t source_timestamp_nanoseconds(const builtin_interfaces::msg::Time& stamp)
{
    return static_cast<std::int64_t>(stamp.sec) * 1000000000LL + stamp.nanosec;
}

template<class Future> bool future_is_ready(const Future& future)
{
    return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

double positive_parameter_value(const rclcpp::Node::SharedPtr& node, const std::string& name, double fallback)
{
    if (!node->has_parameter(name))
        node->declare_parameter(name, fallback);
    const double value = node->get_parameter(name).as_double();
    if (!std::isfinite(value) || value <= 0.0)
        throw std::invalid_argument(name + " must be finite and positive.");
    return value;
}
}  // namespace

MotionSafety::MotionSafety(const rclcpp::Node::SharedPtr& node) : node_(node)
{
    feedback_timeout_seconds_ = positive_parameter_value(node_, "motion_safety.feedback_timeout_seconds", 0.25);
    overcurrent_duration_seconds_ = positive_parameter_value(node_, "motion_safety.overcurrent_duration_seconds", 0.15);
    arm_reset_velocity_radians_per_second_ = positive_parameter_value(node_, "motion_safety.reset_velocity_radians_per_second", 0.02);
    gripper_reset_velocity_m_per_second_ = positive_parameter_value(node_, "motion_safety.reset_gripper_velocity_m_per_second", 0.001);
    if (!node_->has_parameter("motion_safety.current_limits_ma"))
        node_->declare_parameter("motion_safety.current_limits_ma", std::vector<double>{1000, 1000, 1000, 1000, 530});
    const auto limits = node_->get_parameter("motion_safety.current_limits_ma").as_double_array();
    if (limits.size() != motor_currents_.size() || !std::all_of(limits.begin(), limits.end(),
        [](double limit) { return std::isfinite(limit) && limit >= 0.0; }))
        throw std::invalid_argument("motion_safety.current_limits_ma requires five finite nonnegative limits.");
    for (std::size_t index = 0; index < limits.size(); ++index)
        motor_currents_[index].current_limit_ma = limits[index];

    callback_group_ = node_->create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    rclcpp::SubscriptionOptions options;
    options.callback_group = callback_group_;
    arm_state_subscription_ = node_->create_subscription<control_msgs::msg::JointTrajectoryControllerState>(
        "arm_controller/controller_state", rclcpp::SensorDataQoS().keep_last(1),
        [this](const control_msgs::msg::JointTrajectoryControllerState& message) { receive_arm_state(message); }, options);
    joint_state_subscription_ = node_->create_subscription<sensor_msgs::msg::JointState>(
        "/hardware/joint_states", rclcpp::SensorDataQoS().keep_last(1),
        [this](const sensor_msgs::msg::JointState& message) { receive_joint_state(message); }, options);
    motor_current_subscription_ = node_->create_subscription<control_msgs::msg::DynamicJointState>(
        "dynamic_joint_states", rclcpp::SensorDataQoS().keep_last(1),
        [this](const control_msgs::msg::DynamicJointState& message) { receive_motor_state(message); }, options);
    status_publisher_ = node_->create_publisher<std_msgs::msg::String>(
        "motion_safety/status", rclcpp::QoS(1).reliable().transient_local());
    generation_publisher_ = node_->create_publisher<std_msgs::msg::UInt64>(
        "motion_safety/generation", rclcpp::QoS(1).reliable().transient_local());
    arm_controller_stop_.client = rclcpp_action::create_client<ArmAction>(node_, "arm_controller/follow_joint_trajectory", callback_group_);
    gripper_controller_stop_.client = rclcpp_action::create_client<GripperAction>(node_, "gripper_controller/gripper_cmd", callback_group_);
    torque_off_client_ = node_->create_client<std_srvs::srv::SetBool>(
        "dynamixel_hardware_interface/set_dxl_torque", rclcpp::ServicesQoS(), callback_group_);
    stop_service_ = node_->create_service<std_srvs::srv::Trigger>("motion_safety/stop",
        [this](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response)
        {
            trigger_stop("Manual stop requested.");
            std::lock_guard<std::mutex> lock(state_mutex_);
            response->success = true;
            response->message = torque_off_latched_ ? "Torque-off stop remains latched; manual recovery and robot relaunch are required."
                                            : "Stop latched; cancellation and position holding requested. Motor torque remains enabled.";
        }, rclcpp::ServicesQoS(), callback_group_);
    reset_service_ = node_->create_service<std_srvs::srv::Trigger>("motion_safety/reset",
        [this](std_srvs::srv::Trigger::Request::SharedPtr, std_srvs::srv::Trigger::Response::SharedPtr response)
        { reset_stop(*response); }, rclcpp::ServicesQoS(), callback_group_);
    supervision_timer_ = node_->create_wall_timer(std::chrono::milliseconds(20), [this]
        { std::lock_guard<std::mutex> lock(state_mutex_); update_stop(); }, callback_group_);
    publish_status();
}

std::optional<MotionSafety::SteadyClock::time_point>
MotionSafety::measurement_timestamp(const builtin_interfaces::msg::Time& stamp) const
{
    const double age = static_cast<double>(node_->now().nanoseconds() - source_timestamp_nanoseconds(stamp)) / 1e9;
    std::optional<SteadyClock::time_point> result;
    if (age >= -0.05 && age <= feedback_timeout_seconds_)
        result = SteadyClock::now() - std::chrono::duration_cast<SteadyClock::duration>(std::chrono::duration<double>(std::max(0.0, age)));
    return result;
}

bool MotionSafety::position_feedback_is_fresh() const
{
    return std::all_of(joint_feedback_.begin(), joint_feedback_.end(), [this](const JointFeedback& joint_feedback)
        { return joint_feedback.is_valid && std::chrono::duration<double>(SteadyClock::now() - joint_feedback.measurement_timestamp).count() <= feedback_timeout_seconds_; });
}

bool MotionSafety::configured_currents_are_normal() const
{
    return std::all_of(motor_currents_.begin(), motor_currents_.end(), [this](const MotorCurrent& current)
        { return current.current_limit_ma == 0.0 || (current.is_valid && std::abs(current.current_ma) <= current.current_limit_ma &&
            std::chrono::duration<double>(SteadyClock::now() - current.measurement_timestamp).count() <= feedback_timeout_seconds_); });
}

void MotionSafety::require_motion_allowed_locked() const
{
    if (stop_latched_)
        throw std::runtime_error("Motion safety stop: " + stop_reason_ + (torque_off_latched_
            ? " Torque-off was requested; manual recovery and robot relaunch are required."
            : " Clear the obstruction and reset the safety stop."));
}

void MotionSafety::begin_motion(std::optional<std::uint64_t> expected_generation)
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    require_motion_allowed_locked();
    if (expected_generation && *expected_generation != stop_generation_)
        throw std::runtime_error("This motion request predates a safety stop. Submit a new request after reset.");
    if (!position_feedback_is_fresh())
        throw std::runtime_error("Motion safety: fresh arm controller and gripper position feedback is required before moving.");
    current_supervision_enabled_ = true;
    ++active_motion_counter_;
}

void MotionSafety::end_motion()
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (active_motion_counter_ > 0)
        --active_motion_counter_;
}

void MotionSafety::begin_goal_submission()
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    require_motion_allowed_locked();
    ++pending_goal_submission_counter_;
}

void MotionSafety::end_goal_submission()
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (pending_goal_submission_counter_ > 0)
        --pending_goal_submission_counter_;
    if (stop_latched_)
        restart_stop_cycle();
}

void MotionSafety::require_motion_allowed() const
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    require_motion_allowed_locked();
}

std::optional<std::array<double, 4>> MotionSafety::arm_motor_joint_radians() const
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    std::optional<std::array<double, 4>> observed_motor_joint_radians;
    const auto observation_timestamp = SteadyClock::now();
    if (std::all_of(joint_feedback_.begin(), joint_feedback_.begin() + 4,
                   [this, observation_timestamp](const JointFeedback& joint_feedback)
                   {
                       return joint_feedback.is_valid &&
                              std::chrono::duration<double>(observation_timestamp - joint_feedback.measurement_timestamp)
                                      .count() <= feedback_timeout_seconds_;
                   }))
    {
        observed_motor_joint_radians.emplace();
        for (std::size_t joint_index = 0; joint_index < observed_motor_joint_radians->size(); ++joint_index)
            (*observed_motor_joint_radians)[joint_index] = joint_feedback_[joint_index].joint_position;
    }
    return observed_motor_joint_radians;
}

std::uint64_t MotionSafety::stop_generation() const
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    return stop_generation_;
}

void MotionSafety::publish_status()
{
    std_msgs::msg::String status;
    status.data = torque_off_latched_ ? "Torque-off stop: " + torque_off_request_status_ +
        " Physical motor state is unconfirmed; manual recovery and robot relaunch are required. " + stop_reason_ : stop_reason_;
    std_msgs::msg::UInt64 generation_message;
    generation_message.data = stop_generation_;
    try
    {
        status_publisher_->publish(status);
        generation_publisher_->publish(generation_message);
    }
    catch (const std::exception& error)
    {
        RCLCPP_ERROR(node_->get_logger(), "Could not publish motion safety status: %s", error.what());
    }
}

void MotionSafety::trigger_stop(const std::string& reason)
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (stop_latched_)
        restart_stop_cycle();
    latch_stop(reason, false);
}

void MotionSafety::restart_stop_cycle()
{
    ++stop_cycle_;
    arm_controller_stop_.cancellation_accepted = gripper_controller_stop_.cancellation_accepted = false;
    arm_controller_stop_.hold_accepted = gripper_controller_stop_.hold_accepted = false;
    arm_controller_stop_.last_cancellation_timestamp = gripper_controller_stop_.last_cancellation_timestamp = SteadyClock::time_point{};
    arm_hold_confirmed_ = false;
}

void MotionSafety::latch_stop(const std::string& reason, bool request_torque_off)
{
    if (!stop_latched_ || (request_torque_off && !torque_off_latched_))
    {
        stop_latched_ = current_supervision_enabled_ = true;
        torque_off_latched_ = request_torque_off;
        stop_reason_ = reason;
        ++stop_generation_;
        restart_stop_cycle();
        torque_off_request_status_ = "Torque-off has been requested for all five motors.";
        publish_status();
        RCLCPP_ERROR(node_->get_logger(), "Motion safety stop: %s %s", reason.c_str(),
                     torque_off_latched_ ? "Torque-off requested; physical motor state is unconfirmed." : "Motor torque remains enabled.");
    }
    update_stop();
}

bool MotionSafety::update_position_feedback(const std::vector<std::string>& names, const std::vector<double>& positions,
    const std::vector<double>& velocities, std::size_t first, std::size_t count, const builtin_interfaces::msg::Time& stamp)
{
    const auto observation_timestamp = measurement_timestamp(stamp);
    bool is_valid = observation_timestamp.has_value();
    for (std::size_t index = first; index < first + count; ++index)
    {
        const auto entry = std::find(names.begin(), names.end(), joint_names_[index]);
        const auto offset = static_cast<std::size_t>(entry - names.begin());
        if (entry != names.end() && offset < positions.size() && offset < velocities.size() &&
            std::isfinite(positions[offset]) && std::isfinite(velocities[offset]) && observation_timestamp)
            joint_feedback_[index] = JointFeedback{positions[offset], velocities[offset], *observation_timestamp, true};
        else // Incomplete samples cannot authorize motion or reset.
            is_valid = false;
    }
    if (!is_valid)
        for (std::size_t index = first; index < first + count; ++index)
            joint_feedback_[index].is_valid = false;
    return is_valid;
}

void MotionSafety::receive_arm_state(const control_msgs::msg::JointTrajectoryControllerState& message)
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (source_timestamp_nanoseconds(message.header.stamp) <= arm_feedback_source_timestamp_ns_)
        return;
    bool is_valid = update_position_feedback(message.joint_names, message.feedback.positions, message.feedback.velocities, 0, 4, message.header.stamp);
    for (std::size_t index = 0; index < arm_reference_positions_radians_.size(); ++index)
    {
        const auto offset = static_cast<std::size_t>(std::find(message.joint_names.begin(), message.joint_names.end(), joint_names_[index]) - message.joint_names.begin());
        if (offset < message.reference.positions.size() && std::isfinite(message.reference.positions[offset]))
            arm_reference_positions_radians_[index] = message.reference.positions[offset];
        else // Reference feedback is needed to confirm a manual hold, never to trigger stopping.
            is_valid = false;
    }
    for (std::size_t index = 0; index < arm_reference_positions_radians_.size(); ++index)
        joint_feedback_[index].is_valid = is_valid;
    if (is_valid)
        arm_feedback_source_timestamp_ns_ = source_timestamp_nanoseconds(message.header.stamp);
}

void MotionSafety::receive_joint_state(const sensor_msgs::msg::JointState& message)
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (source_timestamp_nanoseconds(message.header.stamp) > gripper_feedback_source_timestamp_ns_ &&
        update_position_feedback(message.name, message.position, message.velocity, 4, 1, message.header.stamp))
        gripper_feedback_source_timestamp_ns_ = source_timestamp_nanoseconds(message.header.stamp);
}

void MotionSafety::receive_motor_state(const control_msgs::msg::DynamicJointState& message)
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    const auto observation_timestamp = measurement_timestamp(message.header.stamp);
    for (std::size_t index = 0; index < motor_currents_.size(); ++index)
    {
        auto& current = motor_currents_[index];
        const auto motor = std::find(message.joint_names.begin(), message.joint_names.end(), "dxl" + std::to_string(index + 1));
        const auto motor_index = static_cast<std::size_t>(motor - message.joint_names.begin());
        std::optional<double> observed_current_ma;
        if (observation_timestamp && motor != message.joint_names.end() && motor_index < message.interface_values.size())
        {
            const auto& interfaces = message.interface_values[motor_index];
            const auto item = std::find(interfaces.interface_names.begin(), interfaces.interface_names.end(), "Present Current");
            const auto item_index = static_cast<std::size_t>(item - interfaces.interface_names.begin());
            if (item != interfaces.interface_names.end() && item_index < interfaces.values.size() && std::isfinite(interfaces.values[item_index] * 2.69))
                observed_current_ma = interfaces.values[item_index] * 2.69;
        }
        if (!observed_current_ma)
        {
            current.is_valid = false;
            current.overcurrent_since_timestamp.reset();
        }
        else if (source_timestamp_nanoseconds(message.header.stamp) > current.source_timestamp_ns)
        {
            if (!current.is_valid || std::chrono::duration<double>(*observation_timestamp - current.measurement_timestamp).count() > feedback_timeout_seconds_)
                current.overcurrent_since_timestamp.reset();
            current.is_valid = true;
            current.current_ma = *observed_current_ma;
            current.measurement_timestamp = *observation_timestamp;
            current.source_timestamp_ns = source_timestamp_nanoseconds(message.header.stamp);
            if (current_supervision_enabled_ && !torque_off_latched_ && current.current_limit_ma > 0.0 && std::abs(*observed_current_ma) > current.current_limit_ma)
            {
                if (!current.overcurrent_since_timestamp)
                    current.overcurrent_since_timestamp = *observation_timestamp;
                if (std::chrono::duration<double>(*observation_timestamp - *current.overcurrent_since_timestamp).count() >= overcurrent_duration_seconds_)
                {
                    std::ostringstream reason;
                    reason << joint_names_[index] << " current " << *observed_current_ma << " mA exceeded " << current.current_limit_ma
                           << " mA for " << overcurrent_duration_seconds_ << " seconds.";
                    latch_stop(reason.str(), true);
                }
            }
            else // Normal readings clear persistence; missing readings never imply zero current.
                current.overcurrent_since_timestamp.reset();
        }
    }
}

void MotionSafety::update_torque_off()
{
    if (torque_off_request_future_ && future_is_ready(torque_off_request_future_->future))
    {
        try
        {
            const auto response = torque_off_request_future_->future.get();
            torque_off_request_status_ = response->success ? "The driver accepted the torque-off request for all five motors."
                                              : "The driver rejected the torque-off request; it will be retried.";
        }
        catch (const std::exception& error)
        {
            torque_off_request_status_ = "The torque-off request failed; it will be retried.";
            RCLCPP_ERROR(node_->get_logger(), "Torque-off request failed: %s", error.what());
        }
        torque_off_request_future_.reset();
        publish_status();
    }
    if (std::chrono::duration<double>(SteadyClock::now() - last_torque_off_request_timestamp_).count() >= 1.0)
    {
        if (torque_off_request_future_)
        {
            torque_off_client_->remove_pending_request(torque_off_request_future_->request_id);
            torque_off_request_future_.reset();
        }
        last_torque_off_request_timestamp_ = SteadyClock::now();
        try
        {
            if (torque_off_client_->service_is_ready())
            {
                auto request = std::make_shared<std_srvs::srv::SetBool::Request>();
                request->data = false;
                torque_off_request_future_.emplace(torque_off_client_->async_send_request(request));
            }
            else // Torque-off retries never depend on the arm or gripper action servers.
            {
                torque_off_request_status_ = "Torque-off is requested, but the driver service is unavailable; it will be retried.";
                publish_status();
            }
        }
        catch (const std::exception& error)
        {
            torque_off_request_status_ = "The torque-off request could not be sent; it will be retried.";
            RCLCPP_ERROR(node_->get_logger(), "Could not request motor torque-off: %s", error.what());
            publish_status();
        }
    }
}

template<class Action>
void MotionSafety::update_controller(ControllerStopState<Action>& controller, const typename Action::Goal& hold, bool hold_ready)
{
    for (auto item = controller.pending_cancellations.begin(); item != controller.pending_cancellations.end();)
    {
        if (future_is_ready(item->future))
        {
            bool accepted = false;
            try
            {
                accepted = item->future.get()->return_code == 0;
            }
            catch (const std::exception& error)
            {
                RCLCPP_ERROR(node_->get_logger(), "Cancellation failed: %s", error.what());
            }
            if (item->stop_cycle == stop_cycle_)
            {
                controller.cancellation_accepted = accepted;
                controller.hold_accepted = false;
                controller.last_hold_request_timestamp = SteadyClock::time_point{};
            }
            item = controller.pending_cancellations.erase(item);
        }
        else // Every unresolved cancellation continues to block reset, including old cycles.
            ++item;
    }
    for (auto item = controller.pending_holds.begin(); item != controller.pending_holds.end();)
    {
        if (future_is_ready(item->future))
        {
            bool accepted = false;
            try
            {
                accepted = static_cast<bool>(item->future.get());
            }
            catch (const std::exception& error)
            {
                RCLCPP_ERROR(node_->get_logger(), "Position hold failed: %s", error.what());
            }
            if (!torque_off_latched_ && item->stop_cycle == stop_cycle_)
                controller.hold_accepted = accepted;
            else if (accepted)
                controller.cancellation_accepted = false;
            item = controller.pending_holds.erase(item);
        }
        else // Late goal acceptances remain reserved until their outcome is known.
            ++item;
    }
    const auto now = SteadyClock::now();
    const double retry_seconds = controller.pending_cancellations.empty() ? 0.2 : 1.0;
    try
    {
        if ((!controller.cancellation_accepted || pending_goal_submission_counter_ > 0) && controller.client->action_server_is_ready() &&
            std::chrono::duration<double>(now - controller.last_cancellation_timestamp).count() >= retry_seconds)
        {
            controller.last_cancellation_timestamp = now;
            controller.pending_cancellations.push_back({controller.client->async_cancel_all_goals(), stop_cycle_});
            controller.cancellation_accepted = controller.hold_accepted = false;
        }
        if (controller.cancellation_accepted && !torque_off_latched_ && hold_ready && !controller.hold_accepted &&
            std::chrono::duration<double>(now - controller.last_hold_request_timestamp).count() >= 1.0)
        {
            controller.last_hold_request_timestamp = now;
            controller.pending_holds.push_back({controller.client->async_send_goal(hold), stop_cycle_});
        }
    }
    catch (const std::exception& error)
    {
        RCLCPP_ERROR(node_->get_logger(), "Could not request controller cancellation or holding: %s", error.what());
    }
}

void MotionSafety::update_stop()
{
    for (auto& current : motor_currents_)
        if (std::chrono::duration<double>(SteadyClock::now() - current.measurement_timestamp).count() > feedback_timeout_seconds_)
        {
            current.is_valid = false;
            current.overcurrent_since_timestamp.reset();
        }
    if (stop_latched_)
    {
        if (torque_off_latched_)
            update_torque_off();
        if (!torque_off_latched_ && arm_controller_stop_.hold_accepted)
        {
            bool matches_hold = true;
            for (std::size_t index = 0; index < arm_reference_positions_radians_.size(); ++index)
                matches_hold = matches_hold && hold_joint_positions_[index] &&
                    std::abs(arm_reference_positions_radians_[index] - *hold_joint_positions_[index]) <= 0.0001;
            if (matches_hold && joint_feedback_[0].measurement_timestamp >= arm_controller_stop_.last_hold_request_timestamp)
                arm_hold_confirmed_ = true;
            else if (arm_hold_confirmed_ || std::chrono::duration<double>(SteadyClock::now() - arm_controller_stop_.last_hold_request_timestamp).count() >= 1.0)
                restart_stop_cycle();
        }
        for (std::size_t index = 0; index < joint_feedback_.size(); ++index)
            if (!hold_joint_positions_[index] && joint_feedback_[index].is_valid &&
                std::chrono::duration<double>(SteadyClock::now() - joint_feedback_[index].measurement_timestamp).count() <= feedback_timeout_seconds_)
                hold_joint_positions_[index] = joint_feedback_[index].joint_position;
        ArmAction::Goal arm_hold;
        arm_hold.trajectory.joint_names.assign(joint_names_.begin(), joint_names_.begin() + 4);
        trajectory_msgs::msg::JointTrajectoryPoint point;
        for (std::size_t index = 0; index < arm_reference_positions_radians_.size(); ++index)
            point.positions.push_back(hold_joint_positions_[index].value_or(0.0));
        point.velocities.assign(4, 0.0);
        arm_hold.trajectory.points.push_back(point);
        GripperAction::Goal gripper_hold;
        gripper_hold.command.position = hold_joint_positions_[4].value_or(0.0);
        update_controller(arm_controller_stop_, arm_hold, std::all_of(hold_joint_positions_.begin(), hold_joint_positions_.begin() + 4,
            [](const auto& joint_position) { return joint_position.has_value(); }));
        update_controller(gripper_controller_stop_, gripper_hold, hold_joint_positions_[4].has_value());
    }
}

void MotionSafety::reset_stop(std_srvs::srv::Trigger::Response& response)
{
    std::lock_guard<std::mutex> lock(state_mutex_);
    response.success = false;
    bool settled = position_feedback_is_fresh() && configured_currents_are_normal();
    for (std::size_t index = 0; index < joint_feedback_.size(); ++index)
        settled = settled && std::abs(joint_feedback_[index].joint_velocity) <= (index == 4 ? gripper_reset_velocity_m_per_second_ : arm_reset_velocity_radians_per_second_);
    for (std::size_t index = 0; index < arm_reference_positions_radians_.size(); ++index)
        settled = settled && hold_joint_positions_[index] && std::abs(arm_reference_positions_radians_[index] - *hold_joint_positions_[index]) <= 0.0001;
    if (torque_off_latched_)
        response.message = "A torque-off stop is latched. Support and recover the robot manually, then relaunch the robot. This reset cannot re-enable motor torque.";
    else if (!stop_latched_)
    {
        response.success = true;
        response.message = "Motion safety is already clear.";
    }
    else if (active_motion_counter_ == 0 && pending_goal_submission_counter_ == 0 && settled && arm_controller_stop_.cancellation_accepted && gripper_controller_stop_.cancellation_accepted &&
        arm_controller_stop_.hold_accepted && arm_hold_confirmed_ && gripper_controller_stop_.hold_accepted && arm_controller_stop_.pending_cancellations.empty() && gripper_controller_stop_.pending_cancellations.empty() && arm_controller_stop_.pending_holds.empty() && gripper_controller_stop_.pending_holds.empty())
    {
        stop_latched_ = false;
        stop_reason_.clear();
        hold_joint_positions_.fill(std::nullopt);
        response.success = true;
        response.message = "Motion safety reset. The arm remains holding; start a new operation explicitly.";
    }
    else // Reset requires confirmed cancellation, position holding, fresh normal currents, and stationary motors.
        response.message = "Cannot reset yet: wait for cancellation, confirmed position holding, fresh feedback, normal motor currents, and stationary motors.";
    if (response.success)
        publish_status();
}
}  // namespace ludo_player
