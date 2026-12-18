#pragma once

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>

#include <Eigen/Core>
#include <moveit/robot_model/robot_model.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include <ludo_player/joint_calibration_map.hpp>

namespace ludo_player
{
inline constexpr std::size_t ARM_JOINT_COUNT = 4;

// Calibration is an actuator-coordinate transform. MoveIt receives only nominal joints.
class JointCoordinateConverter
{
public:
    JointCoordinateConverter(const rclcpp::Node::SharedPtr& node,
                           const moveit::core::RobotModelConstPtr& robot_model,
                           JointCalibrationMap& joint_calibration_map, bool enabled);

    std::array<double, ARM_JOINT_COUNT> apply_calibration_offsets(
        const std::array<double, ARM_JOINT_COUNT>& nominal_joint_radians) const;
    std::map<std::string, double> nominal_home(const std::map<std::string, double>& motor_home_joint_radians) const;
    trajectory_msgs::msg::JointTrajectory convert_trajectory(
        const trajectory_msgs::msg::JointTrajectory& nominal_trajectory,
        double speed_scaling = 1.0) const;
    void wait_for_feedback_revision(std::uint64_t revision, double timeout_seconds = 2.0) const;

private:
    std::array<double, 3> nominal_grasp_position(const std::array<double, ARM_JOINT_COUNT>& nominal_joint_radians) const;
    // These calculations run while the caller holds the map's read lock.
    std::array<double, ARM_JOINT_COUNT> apply_calibration_offsets_unlocked(
        const std::array<double, ARM_JOINT_COUNT>& nominal_joint_radians) const;
    std::array<double, ARM_JOINT_COUNT> motor_to_nominal(
        const std::array<double, ARM_JOINT_COUNT>& motor_joint_radians,
        const std::optional<std::array<double, ARM_JOINT_COUNT>>& nominal_seed = std::nullopt) const;
    Eigen::Matrix<double, ARM_JOINT_COUNT, ARM_JOINT_COUNT> mapping_jacobian(
        const std::array<double, ARM_JOINT_COUNT>& nominal_joint_radians) const;
    void convert_and_publish_nominal_joint_state(const sensor_msgs::msg::JointState& motor_joint_state);

    rclcpp::Node::SharedPtr node_;
    moveit::core::RobotModelConstPtr robot_model_;
    JointCalibrationMap& joint_calibration_map_;
    bool enabled_;
    rclcpp::CallbackGroup::SharedPtr feedback_callback_group_;
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr nominal_joint_state_publisher_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr motor_joint_state_subscription_;
    std::optional<std::array<double, ARM_JOINT_COUNT>> previous_nominal_joint_radians_;
    std::optional<std::uint64_t> previous_feedback_revision_;
    mutable std::mutex feedback_mutex_;
    mutable std::condition_variable feedback_condition_;
    std::optional<std::uint64_t> published_calibration_revision_;
};
}  // namespace ludo_player
