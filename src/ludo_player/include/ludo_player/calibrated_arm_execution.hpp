#pragma once

#include <array>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include <Eigen/Core>
#include <moveit/robot_model/robot_model.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include <ludo_player/joint_calibration.hpp>
#include <ludo_player/msg/joint_calibration_feedback.hpp>

namespace ludo_player
{
// Calibration is an actuator-coordinate transform. MoveIt receives only nominal joints.
class CalibratedArmExecution
{
public:
    CalibratedArmExecution(const rclcpp::Node::SharedPtr& node,
                           const moveit::core::RobotModelConstPtr& robot_model,
                           JointCalibration& calibration, bool enabled);

    std::shared_ptr<const CalibrationSnapshot> snapshot() const;
    std::array<double, 4> nominal_to_motor(const std::array<double, 4>& nominal_joint_radians,
                                          const CalibrationSnapshot& calibration) const;
    std::array<double, 4> motor_to_nominal(const std::array<double, 4>& motor_joint_radians,
                                          const CalibrationSnapshot& calibration,
                                          const std::optional<std::array<double, 4>>& nominal_seed = std::nullopt) const;
    std::map<std::string, double> nominal_home(const std::map<std::string, double>& motor_home_joint_radians) const;
    trajectory_msgs::msg::JointTrajectory convert_trajectory(
        const trajectory_msgs::msg::JointTrajectory& nominal_trajectory,
        double velocity_scaling = 1.0, double acceleration_scaling = 1.0) const;
    void wait_for_feedback_revision(std::uint64_t revision, double timeout_seconds = 2.0) const;

private:
    std::array<double, 3> nominal_grasp_position(const std::array<double, 4>& nominal_joint_radians) const;
    Eigen::Matrix4d mapping_jacobian(const std::array<double, 4>& nominal_joint_radians,
                                     const CalibrationSnapshot& calibration) const;
    void receive_feedback(const sensor_msgs::msg::JointState& motor_joint_state);

    rclcpp::Node::SharedPtr node_;
    moveit::core::RobotModelConstPtr robot_model_;
    JointCalibration& calibration_;
    bool enabled_;
    rclcpp::CallbackGroup::SharedPtr feedback_callback_group_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr nominal_joint_state_publisher_;
    rclcpp::Publisher<msg::JointCalibrationFeedback>::SharedPtr calibration_feedback_publisher_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr motor_joint_state_subscription_;
    std::optional<std::array<double, 4>> previous_nominal_joint_radians_;
    std::optional<std::uint64_t> previous_feedback_revision_;
    mutable std::mutex feedback_mutex_;
    mutable std::condition_variable feedback_condition_;
    std::optional<std::uint64_t> published_calibration_revision_;
};
}  // namespace ludo_player
