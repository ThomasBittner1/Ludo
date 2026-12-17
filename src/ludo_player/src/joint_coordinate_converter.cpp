#include <ludo_player/joint_coordinate_converter.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <shared_mutex>
#include <stdexcept>
#include <vector>

#include <Eigen/LU>
#include <moveit/robot_state/robot_state.hpp>

namespace ludo_player
{
namespace
{
constexpr double INVERSE_TOLERANCE_RADIANS = 1e-8;
constexpr double DERIVATIVE_STEP_RADIANS = 1e-5;
using JointVector = std::array<double, 4>;
using Polynomial = std::vector<double>;

void require_finite_joints(const JointVector& joint_radians)
{
    if (!std::all_of(joint_radians.begin(), joint_radians.end(), [](double angle) { return std::isfinite(angle); }))
        throw std::invalid_argument("Arm calibration requires four finite joint angles.");
}

double polynomial_value(const Polynomial& coefficients, double fraction)
{
    double result = 0.0;
    for (auto coefficient = coefficients.rbegin(); coefficient != coefficients.rend(); ++coefficient)
        result = result * fraction + *coefficient;
    return result;
}

Polynomial polynomial_derivative(const Polynomial& coefficients)
{
    Polynomial derivative;
    for (std::size_t index = 1; index < coefficients.size(); ++index)
        derivative.push_back(static_cast<double>(index) * coefficients[index]);
    return derivative;
}

// Split at the derivative roots, then bisect each monotonic interval.
std::vector<double> polynomial_roots(Polynomial coefficients)
{
    while (coefficients.size() > 1 && std::abs(coefficients.back()) < 1e-14)
        coefficients.pop_back();
    std::vector<double> roots;
    if (coefficients.size() > 1)
    {
        auto boundaries = polynomial_roots(polynomial_derivative(coefficients));
        boundaries.insert(boundaries.begin(), 0.0);
        boundaries.push_back(1.0);
        for (std::size_t index = 1; index < boundaries.size(); ++index)
        {
            double left = boundaries[index - 1];
            double right = boundaries[index];
            const double left_value = polynomial_value(coefficients, left);
            const double right_value = polynomial_value(coefficients, right);
            if (std::abs(left_value) < 1e-12)
                roots.push_back(left);
            if (left_value * right_value < 0.0)
            {
                for (int iteration = 0; iteration < 60; ++iteration)
                {
                    const double midpoint = (left + right) / 2.0;
                    if (polynomial_value(coefficients, left) * polynomial_value(coefficients, midpoint) <= 0.0)
                        right = midpoint;
                    else // The zero is in the right half of this monotonic interval.
                        left = midpoint;
                }
                roots.push_back((left + right) / 2.0);
            }
            if (std::abs(right_value) < 1e-12)
                roots.push_back(right);
        }
        std::sort(roots.begin(), roots.end());
        roots.erase(std::unique(roots.begin(), roots.end(), [](double first, double second)
                                { return std::abs(first - second) < 1e-10; }), roots.end());
    }
    return roots;
}

double maximum_absolute_polynomial(const Polynomial& coefficients)
{
    double maximum = std::max(std::abs(polynomial_value(coefficients, 0.0)),
                               std::abs(polynomial_value(coefficients, 1.0)));
    for (double fraction : polynomial_roots(polynomial_derivative(coefficients)))
        maximum = std::max(maximum, std::abs(polynomial_value(coefficients, fraction)));
    return maximum;
}

Polynomial trajectory_polynomial(const trajectory_msgs::msg::JointTrajectoryPoint& start,
                                  const trajectory_msgs::msg::JointTrajectoryPoint& end,
                                  std::size_t joint_index, double duration_seconds)
{
    const double position_change = end.positions[joint_index] - start.positions[joint_index];
    Polynomial coefficients{start.positions[joint_index], position_change};
    if (!start.velocities.empty())
    {
        const double start_velocity = start.velocities[joint_index] * duration_seconds;
        const double end_velocity = end.velocities[joint_index] * duration_seconds;
        coefficients = {start.positions[joint_index], start_velocity,
                         3.0 * position_change - 2.0 * start_velocity - end_velocity,
                         -2.0 * position_change + start_velocity + end_velocity};
        if (!start.accelerations.empty())
        {
            const double start_acceleration = start.accelerations[joint_index] * duration_seconds * duration_seconds;
            const double end_acceleration = end.accelerations[joint_index] * duration_seconds * duration_seconds;
            const double remaining_position = position_change - start_velocity - start_acceleration / 2.0;
            const double remaining_velocity = end_velocity - start_velocity - start_acceleration;
            const double remaining_acceleration = end_acceleration - start_acceleration;
            coefficients = {start.positions[joint_index], start_velocity, start_acceleration / 2.0,
                             10.0 * remaining_position - 4.0 * remaining_velocity + remaining_acceleration / 2.0,
                             -15.0 * remaining_position + 7.0 * remaining_velocity - remaining_acceleration,
                             6.0 * remaining_position - 3.0 * remaining_velocity + remaining_acceleration / 2.0};
        }
    }
    return coefficients;
}

}  // namespace

JointCoordinateConverter::JointCoordinateConverter(const rclcpp::Node::SharedPtr& node,
                                               const moveit::core::RobotModelConstPtr& robot_model,
                                               JointCalibrationMap& joint_calibration_map, bool enabled)
    : node_(node), robot_model_(robot_model), joint_calibration_map_(joint_calibration_map), enabled_(enabled)
{
    if (!robot_model_ || !robot_model_->getLinkModel("piece_grasp_frame"))
        throw std::invalid_argument("Arm calibration requires the nominal piece_grasp_frame robot model.");
    for (int joint_index = 1; joint_index <= 4; ++joint_index)
    {
        const auto* joint = robot_model_->getJointModel("joint" + std::to_string(joint_index));
        if (!joint || joint->getVariableCount() != 1)
            throw std::invalid_argument("Arm calibration requires joints 1 through 4.");
    }
    nominal_joint_state_publisher_ = node_->create_publisher<sensor_msgs::msg::JointState>("/joint_states", rclcpp::QoS(10));
    feedback_callback_group_ = node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    rclcpp::SubscriptionOptions options;
    options.callback_group = feedback_callback_group_;
    motor_joint_state_subscription_ = node_->create_subscription<sensor_msgs::msg::JointState>(
        "/hardware/joint_states", rclcpp::SensorDataQoS().keep_last(1),
        [this](const sensor_msgs::msg::JointState& message) { convert_and_publish_nominal_joint_state(message); }, options);
}

std::array<double, 3> JointCoordinateConverter::nominal_grasp_position(const JointVector& nominal_joint_radians) const
{
    require_finite_joints(nominal_joint_radians);
    moveit::core::RobotState nominal_state(robot_model_);
    nominal_state.setToDefaultValues();
    for (std::size_t joint_index = 0; joint_index < 4; ++joint_index)
        nominal_state.setVariablePosition("joint" + std::to_string(joint_index + 1), nominal_joint_radians[joint_index]);
    nominal_state.update();
    const auto& nominal_position_m = nominal_state.getGlobalLinkTransform("piece_grasp_frame").translation();
    return {nominal_position_m.x(), nominal_position_m.y(), nominal_position_m.z()};
}

JointVector JointCoordinateConverter::apply_calibration_offsets(const JointVector& nominal_joint_radians) const
{
    const std::shared_lock<std::shared_mutex> calibration_read_lock(joint_calibration_map_.mutex_);
    return apply_calibration_offsets_unlocked(nominal_joint_radians);
}

JointVector JointCoordinateConverter::apply_calibration_offsets_unlocked(const JointVector& nominal_joint_radians) const
{
    require_finite_joints(nominal_joint_radians);
    JointVector motor_joint_radians = nominal_joint_radians;
    if (enabled_)
    {
        const auto nominal_position_m = nominal_grasp_position(nominal_joint_radians);
        const auto offsets_radians = joint_calibration_map_.interpolate_unlocked({nominal_position_m[0], nominal_position_m[1]});
        for (std::size_t joint_index = 0; joint_index < 4; ++joint_index)
            motor_joint_radians[joint_index] += offsets_radians[joint_index];
        require_finite_joints(motor_joint_radians);
    }
    return motor_joint_radians;
}

Eigen::Matrix4d JointCoordinateConverter::mapping_jacobian(const JointVector& nominal_joint_radians) const
{
    Eigen::Matrix4d jacobian;
    for (std::size_t column = 0; column < 4; ++column)
    {
        auto lower_joints = nominal_joint_radians;
        auto upper_joints = nominal_joint_radians;
        lower_joints[column] -= DERIVATIVE_STEP_RADIANS;
        upper_joints[column] += DERIVATIVE_STEP_RADIANS;
        const auto lower_motor_joints = apply_calibration_offsets_unlocked(lower_joints);
        const auto upper_motor_joints = apply_calibration_offsets_unlocked(upper_joints);
        for (std::size_t row = 0; row < 4; ++row)
            jacobian(row, column) =
                (upper_motor_joints[row] - lower_motor_joints[row]) / (2.0 * DERIVATIVE_STEP_RADIANS);
    }
    return jacobian;
}

JointVector JointCoordinateConverter::motor_to_nominal(const JointVector& motor_joint_radians,
                                                    const std::optional<JointVector>& nominal_seed) const
{
    require_finite_joints(motor_joint_radians);
    JointVector nominal_joint_radians = nominal_seed.value_or(motor_joint_radians);
    require_finite_joints(nominal_joint_radians);
    bool converged = !enabled_;
    if (!enabled_)
        nominal_joint_radians = motor_joint_radians;
    for (int iteration = 0; iteration < 40 && !converged; ++iteration)
    {
        const auto reconstructed_motor_joints = apply_calibration_offsets_unlocked(nominal_joint_radians);
        Eigen::Vector4d residual;
        for (std::size_t joint_index = 0; joint_index < 4; ++joint_index)
            residual[joint_index] = reconstructed_motor_joints[joint_index] - motor_joint_radians[joint_index];
        converged = residual.lpNorm<Eigen::Infinity>() <= INVERSE_TOLERANCE_RADIANS;
        if (!converged)
        {
            const auto decomposition = mapping_jacobian(nominal_joint_radians).fullPivLu();
            if (!decomposition.isInvertible() || decomposition.rcond() < 1e-7)
                throw std::runtime_error("Joint calibration has a singular inverse at the measured motor position.");
            const Eigen::Vector4d correction = decomposition.solve(residual);
            bool improved = false;
            for (double damping = 1.0; damping >= 1.0 / 128.0 && !improved; damping /= 2.0)
            {
                auto candidate_joints = nominal_joint_radians;
                for (std::size_t joint_index = 0; joint_index < 4; ++joint_index)
                    candidate_joints[joint_index] -= damping * correction[joint_index];
                const auto candidate_motor_joints = apply_calibration_offsets_unlocked(candidate_joints);
                double candidate_error = 0.0;
                for (std::size_t joint_index = 0; joint_index < 4; ++joint_index)
                    candidate_error = std::max(candidate_error,
                                                std::abs(candidate_motor_joints[joint_index] - motor_joint_radians[joint_index]));
                improved = candidate_error < residual.lpNorm<Eigen::Infinity>();
                if (improved)
                    nominal_joint_radians = candidate_joints;
            }
            if (!improved)
                throw std::runtime_error("Measured motor joints cannot be inverted through the current calibration.");
        }
    }
    const auto reconstructed_motor_joints = apply_calibration_offsets_unlocked(nominal_joint_radians);
    for (std::size_t joint_index = 0; joint_index < 4; ++joint_index)
        if (std::abs(reconstructed_motor_joints[joint_index] - motor_joint_radians[joint_index]) > INVERSE_TOLERANCE_RADIANS)
            throw std::runtime_error("Joint-calibration inversion did not converge; nominal feedback was rejected.");
    if (enabled_)
    {
        const auto decomposition = mapping_jacobian(nominal_joint_radians).fullPivLu();
        if (!decomposition.isInvertible() || decomposition.rcond() < 1e-7)
            throw std::runtime_error("Joint calibration is not locally invertible at the nominal feedback position.");
    }
    return nominal_joint_radians;
}

std::map<std::string, double> JointCoordinateConverter::nominal_home(
    const std::map<std::string, double>& motor_home_joint_radians) const
{
    const std::shared_lock<std::shared_mutex> calibration_read_lock(joint_calibration_map_.mutex_);
    auto nominal_home_joint_radians = motor_home_joint_radians;
    if (!motor_home_joint_radians.empty())
    {
        JointVector motor_joints;
        for (std::size_t index = 0; index < 4; ++index)
            motor_joints[index] = motor_home_joint_radians.at("joint" + std::to_string(index + 1));
        const auto nominal_joints = motor_to_nominal(motor_joints);
        for (std::size_t index = 0; index < 4; ++index)
            nominal_home_joint_radians.at("joint" + std::to_string(index + 1)) = nominal_joints[index];
    }
    return nominal_home_joint_radians;
}

void JointCoordinateConverter::convert_and_publish_nominal_joint_state(const sensor_msgs::msg::JointState& motor_joint_state)
{
    try
    {
        if (motor_joint_state.position.size() != motor_joint_state.name.size())
            throw std::invalid_argument("Motor joint feedback has inconsistent position/name lengths.");
        auto nominal_joint_state = motor_joint_state;
        const std::shared_lock<std::shared_mutex> calibration_read_lock(joint_calibration_map_.mutex_);
        const auto calibration_revision = joint_calibration_map_.revision_;
        if (!previous_feedback_revision_ || *previous_feedback_revision_ != calibration_revision)
        {
            previous_nominal_joint_radians_.reset();
            previous_feedback_revision_ = calibration_revision;
        }
        if (enabled_)
            nominal_joint_state.effort.clear();
        std::array<std::size_t, 4> arm_indices;
        JointVector motor_joints;
        for (std::size_t index = 0; index < 4; ++index)
        {
            const auto joint_name = "joint" + std::to_string(index + 1);
            const auto joint_entry = std::find(motor_joint_state.name.begin(), motor_joint_state.name.end(), joint_name);
            if (joint_entry == motor_joint_state.name.end())
                throw std::invalid_argument("Motor feedback must include all four arm joints for coupled calibration.");
            arm_indices[index] = static_cast<std::size_t>(joint_entry - motor_joint_state.name.begin());
            motor_joints[index] = motor_joint_state.position[arm_indices[index]];
        }
        const auto nominal_joints = motor_to_nominal(motor_joints, previous_nominal_joint_radians_);
        for (std::size_t index = 0; index < 4; ++index)
            nominal_joint_state.position[arm_indices[index]] = nominal_joints[index];
        if (!motor_joint_state.velocity.empty())
        {
            if (motor_joint_state.velocity.size() != motor_joint_state.name.size())
                throw std::invalid_argument("Motor joint feedback has inconsistent velocity/name lengths.");
            Eigen::Vector4d motor_velocity;
            for (std::size_t index = 0; index < 4; ++index)
                motor_velocity[index] = motor_joint_state.velocity[arm_indices[index]];
            if (!motor_velocity.allFinite())
                throw std::invalid_argument("Motor joint feedback contains an invalid velocity.");
            const auto decomposition = mapping_jacobian(nominal_joints).fullPivLu();
            if (!decomposition.isInvertible() || decomposition.rcond() < 1e-7)
                throw std::runtime_error("Joint calibration cannot normalize the measured motor velocity.");
            const Eigen::Vector4d nominal_velocity = decomposition.solve(motor_velocity);
            if (!nominal_velocity.allFinite())
                throw std::runtime_error("Joint calibration produced an invalid nominal joint velocity.");
            for (std::size_t index = 0; index < 4; ++index)
                nominal_joint_state.velocity[arm_indices[index]] = nominal_velocity[index];
        }
        nominal_joint_state_publisher_->publish(nominal_joint_state);
        previous_nominal_joint_radians_ = nominal_joints;
        {
            std::lock_guard<std::mutex> lock(feedback_mutex_);
            published_calibration_revision_ = calibration_revision;
        }
        feedback_condition_.notify_all();
    }
    catch (const std::exception& error)
    {
        RCLCPP_ERROR_THROTTLE(node_->get_logger(), *node_->get_clock(), 5000,
                              "Nominal joint feedback rejected: %s", error.what());
    }
}

void JointCoordinateConverter::wait_for_feedback_revision(std::uint64_t revision, double timeout_seconds) const
{
    if (!std::isfinite(timeout_seconds) || timeout_seconds <= 0.0)
        throw std::invalid_argument("Nominal feedback timeout must be positive and finite.");
    std::unique_lock<std::mutex> lock(feedback_mutex_);
    if (!feedback_condition_.wait_for(lock, std::chrono::duration<double>(timeout_seconds), [&]
        { return published_calibration_revision_ && *published_calibration_revision_ >= revision; }))
        throw std::runtime_error("No normalized motor feedback arrived for the current calibration revision.");
}

trajectory_msgs::msg::JointTrajectory JointCoordinateConverter::convert_trajectory(
    const trajectory_msgs::msg::JointTrajectory& nominal_trajectory,
    double speed_scaling) const
{
    if (!std::isfinite(speed_scaling) || speed_scaling <= 0.0 || speed_scaling > 1.0)
        throw std::invalid_argument("Arm speed scaling must be finite and in (0, 1].");
    if (nominal_trajectory.joint_names.size() != 4 || nominal_trajectory.points.empty())
        throw std::invalid_argument("Calibrated arm trajectories must contain exactly four arm joints.");
    if (rclcpp::Duration(nominal_trajectory.points.front().time_from_start).nanoseconds() != 0)
        throw std::invalid_argument("Calibrated arm trajectories must begin at time zero with their planned start state.");
    std::array<std::size_t, 4> joint_indices;
    for (std::size_t index = 0; index < 4; ++index)
    {
        const auto joint_name = "joint" + std::to_string(index + 1);
        const auto joint_entry = std::find(nominal_trajectory.joint_names.begin(), nominal_trajectory.joint_names.end(), joint_name);
        if (joint_entry == nominal_trajectory.joint_names.end())
            throw std::invalid_argument("Calibration cannot transform a trajectory containing non-arm joints.");
        joint_indices[index] = static_cast<std::size_t>(joint_entry - nominal_trajectory.joint_names.begin());
    }
    const bool has_velocities = !nominal_trajectory.points.front().velocities.empty();
    const bool has_accelerations = !nominal_trajectory.points.front().accelerations.empty();
    double previous_time_seconds = -1.0;
    for (const auto& point : nominal_trajectory.points)
    {
        const double point_time_seconds = rclcpp::Duration(point.time_from_start).seconds();
        if (point.positions.size() != 4 || point.velocities.size() != (has_velocities ? 4u : 0u) ||
            point.accelerations.size() != (has_accelerations ? 4u : 0u) || (has_accelerations && !has_velocities) ||
            !std::isfinite(point_time_seconds) || point_time_seconds < 0.0 || point_time_seconds <= previous_time_seconds)
            throw std::invalid_argument("Arm trajectory contains inconsistent derivatives or non-increasing timestamps.");
        for (const auto* joint_values : {&point.positions, &point.velocities, &point.accelerations})
            if (!std::all_of(joint_values->begin(), joint_values->end(), [](double joint_value) { return std::isfinite(joint_value); }))
                throw std::invalid_argument("Arm trajectory contains invalid joint data.");
        previous_time_seconds = point_time_seconds;
    }
    const std::shared_lock<std::shared_mutex> calibration_read_lock(joint_calibration_map_.mutex_);
    auto motor_trajectory = nominal_trajectory;
    if (enabled_ && !joint_calibration_map_.samples_.empty())
    {
        // Keep the planner's derivatives as motor spline boundary conditions.
        for (auto& motor_point : motor_trajectory.points)
        {
            JointVector nominal_joint_radians;
            for (std::size_t joint_index = 0; joint_index < 4; ++joint_index)
                nominal_joint_radians[joint_index] = motor_point.positions[joint_indices[joint_index]];
            const auto motor_joint_radians = apply_calibration_offsets_unlocked(nominal_joint_radians);
            for (std::size_t joint_index = 0; joint_index < 4; ++joint_index)
                motor_point.positions[joint_indices[joint_index]] = motor_joint_radians[joint_index];
        }
    }

    double time_scaling = 1.0;
    for (std::size_t point_index = 0; point_index < motor_trajectory.points.size(); ++point_index)
    {
        const auto& point = motor_trajectory.points[point_index];
        for (const auto* joint_values : {&point.positions, &point.velocities, &point.accelerations})
            if (!std::all_of(joint_values->begin(), joint_values->end(), [](double joint_value) { return std::isfinite(joint_value); }))
                throw std::runtime_error("Calibration produced an invalid motor trajectory derivative.");
        for (std::size_t joint_index = 0; joint_index < 4; ++joint_index)
        {
            const auto& joint_name = motor_trajectory.joint_names[joint_indices[joint_index]];
            const auto& bounds = robot_model_->getVariableBounds(joint_name);
            const double position = point.positions[joint_indices[joint_index]];
            if (bounds.position_bounded_ && (position < bounds.min_position_ - 1e-9 || position > bounds.max_position_ + 1e-9))
                throw std::runtime_error("Calibrated motor trajectory exceeds the position limits of " + joint_name + ".");
            if (!bounds.velocity_bounded_ || bounds.max_velocity_ <= 0.0 ||
                !bounds.acceleration_bounded_ || bounds.max_acceleration_ <= 0.0)
                throw std::runtime_error("Finite motor velocity and acceleration limits are required for " + joint_name + ".");
            if (!point.velocities.empty())
                time_scaling = std::max(time_scaling, std::abs(point.velocities[joint_indices[joint_index]]) /
                    (bounds.max_velocity_ * speed_scaling));
            if (!point.accelerations.empty())
                time_scaling = std::max(time_scaling, std::sqrt(std::abs(point.accelerations[joint_indices[joint_index]]) /
                    (bounds.max_acceleration_ * speed_scaling)));
            if (point_index > 0)
            {
                const auto& previous_point = motor_trajectory.points[point_index - 1];
                const double duration_seconds = rclcpp::Duration(point.time_from_start).seconds() -
                    rclcpp::Duration(previous_point.time_from_start).seconds();
                if (!std::isfinite(duration_seconds) || duration_seconds <= 0.0)
                    throw std::runtime_error("Corrected arm waypoints are too close to represent controller timestamps.");
                const auto polynomial = trajectory_polynomial(previous_point, point,
                                                               joint_indices[joint_index], duration_seconds);
                if (bounds.position_bounded_)
                    for (double fraction : polynomial_roots(polynomial_derivative(polynomial)))
                    {
                        const double interpolated_position = polynomial_value(polynomial, fraction);
                        if (interpolated_position < bounds.min_position_ - 1e-9 || interpolated_position > bounds.max_position_ + 1e-9)
                            throw std::runtime_error("Corrected controller spline exceeds motor position limits of " + joint_name + ".");
                    }
                const auto velocity_polynomial = polynomial_derivative(polynomial);
                const auto acceleration_polynomial = polynomial_derivative(velocity_polynomial);
                time_scaling = std::max(time_scaling, maximum_absolute_polynomial(velocity_polynomial) /
                    (duration_seconds * bounds.max_velocity_ * speed_scaling));
                time_scaling = std::max(time_scaling, std::sqrt(maximum_absolute_polynomial(acceleration_polynomial) /
                    (duration_seconds * duration_seconds * bounds.max_acceleration_ * speed_scaling)));
            }
        }
    }
    if (!std::isfinite(time_scaling) || time_scaling > 1000.0)
        throw std::runtime_error("Calibration requires an invalid or excessive arm trajectory duration.");
    if (time_scaling > 1.0)
    {
        time_scaling *= 1.001;
        for (auto& point : motor_trajectory.points)
        {
            point.time_from_start = rclcpp::Duration::from_seconds(rclcpp::Duration(point.time_from_start).seconds() * time_scaling);
            for (auto& velocity : point.velocities)
                velocity /= time_scaling;
            for (auto& acceleration : point.accelerations)
                acceleration /= time_scaling * time_scaling;
        }
    }
    return motor_trajectory;
}
}  // namespace ludo_player
