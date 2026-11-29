#pragma once

#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <control_msgs/action/gripper_command.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

#include <ludo_player/scene.hpp>
#include <ludo_player/msg/detected_piece.hpp>
#include <ludo_player/srv/move_piece.hpp>
#include <ludo_player/srv/plan_piece.hpp>
#include <ludo_player/srv/execute_piece.hpp>
#include <ludo_player/srv/roll_dice.hpp>
#include <ludo_player/srv/jog_grasp.hpp>
#include <ludo_player/srv/default_pose.hpp>
#include <ludo_player/srv/get_bend_ranges.hpp>
#include <moveit/move_group_interface/move_group_interface.hpp>

namespace ludo_player
{
class PieceMover
{
public:
    PieceMover(const rclcpp::Node::SharedPtr& node, Scene& scene);
    srv::PlanPiece::Response plan_piece(const srv::PlanPiece::Request& request);
    srv::ExecutePiece::Response execute_piece(const srv::ExecutePiece::Request& request);
    srv::MovePiece::Response move_piece(const srv::MovePiece::Request& request);
    srv::RollDice::Response roll_dice(const srv::RollDice::Request& request);
    srv::JogGrasp::Response jog(const srv::JogGrasp::Request& request);
    srv::DefaultPose::Response default_pose();
    srv::GetBendRanges::Response bend_ranges(const srv::GetBendRanges::Request& request) const;

private:
    struct PreparedPiece;
    std::string prepare_piece(const srv::MovePiece::Request& request);
    static constexpr double SLOW_ARM_SCALING = 0.025;
    static constexpr double TRANSFER_VELOCITY_SCALING = 0.1;
    static constexpr double FAST_ARM_SCALING = 0.10;
    static constexpr double TRANSFER_LIFT_FRACTION = 0.30;
    struct ArmGeometry
    {
        Eigen::Vector3d shoulder;
        double upper;
        double lower;
        double tool;
        double upper_angle;
    };
    void initialize_arm_geometry();
    geometry_msgs::msg::Pose corrected_piece_pose(const msg::DetectedPiece& piece) const;
    geometry_msgs::msg::Pose current_grasp_pose();
    std::map<std::string, double> nominal_arm_target(
        const geometry_msgs::msg::Point& point, double bend, moveit::core::RobotState& state) const;
    msg::BendRange bend_intervals(
        const geometry_msgs::msg::Point& point, double min_bend, double max_bend,
        moveit::core::RobotState& state, const std::array<double, 4>* joint_offsets = nullptr) const;
    // Bend from vertically down, in radians; negative values tilt forward.
    std::map<std::string, double> arm_target(
        const geometry_msgs::msg::Point& point, const std::array<double, 4>& joint_offsets,
        double bend) const;
    void move_arm(const std::map<std::string, double>& target, const std::string& stage_name,
                  double motion_scaling);
    moveit::planning_interface::MoveGroupInterface::Plan plan_arm(
        const std::map<std::string, double>& target, const std::string& stage_name,
        double motion_scaling, const moveit::core::RobotState* start_state = nullptr,
        const moveit_msgs::msg::Constraints* constraints = nullptr);
    void execute_arm(const moveit::planning_interface::MoveGroupInterface::Plan& plan,
                     const std::string& stage_name);
    void wait_for_arm_to_settle(const moveit::planning_interface::MoveGroupInterface::Plan& next_plan,
                               const std::string& stage_name);
    void move_gripper(const std::string& posture_name, double motion_scaling = 0.3);
    void move_gripper_gradually(double start, double target, double motion_scaling);

    std::map<std::string, double> default_joints_;
    rclcpp::Node::SharedPtr node_;
    std::map<std::string, std::shared_ptr<PreparedPiece>> prepared_pieces_;
    std::size_t next_plan_id_ = 0;
    Scene& scene_;
    // MoveIt interfaces for planning and executing arm and gripper motions.
    moveit::planning_interface::MoveGroupInterface arm_interface_;
    moveit::planning_interface::MoveGroupInterface gripper_interface_;
    rclcpp_action::Client<control_msgs::action::GripperCommand>::SharedPtr gripper_controller_;
    ArmGeometry geometry_;
};
}  // namespace ludo_player
