#pragma once

#include <array>
#include <cstddef>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <control_msgs/action/gripper_command.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

#include <ludo_player/scene.hpp>
#include <ludo_player/msg/detected_piece.hpp>
#include <ludo_player/srv/move_piece_plan.hpp>
#include <ludo_player/srv/move_piece_execute.hpp>
#include <ludo_player/srv/discard_plans.hpp>
#include <ludo_player/srv/roll_dice.hpp>
#include <ludo_player/srv/roll_dice_plan.hpp>
#include <ludo_player/srv/move_arm_simple.hpp>
#include <ludo_player/srv/move_arm_home.hpp>
#include <ludo_player/srv/get_tilt_range_tables.hpp>
#include <ludo_player/srv/move_gripper.hpp>
#include <moveit/move_group_interface/move_group_interface.hpp>

namespace moveit::task_constructor
{
class SolutionBase;
}

namespace ludo_player
{
class RobotMotion
{
public:
    RobotMotion(const rclcpp::Node::SharedPtr& node, Scene& scene);
    srv::MovePiecePlan::Response move_piece_plan(const srv::MovePiecePlan::Request& request);
    srv::MovePieceExecute::Response move_piece_execute(const srv::MovePieceExecute::Request& request);
    srv::DiscardPlans::Response discard_plans(const srv::DiscardPlans::Request& request);
    srv::RollDice::Response roll_dice(const srv::RollDice::Request& request);
    srv::RollDicePlan::Response roll_dice_plan(const srv::RollDicePlan::Request& request);
    srv::MoveArmSimple::Response move_arm_simple(const srv::MoveArmSimple::Request& request);
    srv::MoveArmHome::Response move_arm_home();
    srv::GetTiltRangeTables::Response get_tilt_range_tables(const srv::GetTiltRangeTables::Request& request) const;
    srv::MoveGripper::Response move_gripper(const srv::MoveGripper::Request& request);

private:
    struct MotionTask;
    struct PreparedMotionPlan;
    void set_planning_start(planning_scene::PlanningScene& scene, bool from_home);
    // These helpers require prepared_mutex_.
    void require_plan_active(const std::string& id) const;
    std::string plan_id(const std::string& requested);
    void plan_task(const std::shared_ptr<MotionTask>& motion, const std::string& id);
    std::shared_ptr<MotionTask> prepare_piece_task(
        const srv::MovePiecePlan::Request& request,
        const planning_scene::PlanningSceneConstPtr& baseline,
        const std::string& id, bool return_home);
    std::shared_ptr<MotionTask> prepare_dice_task(
        const srv::RollDicePlan::Request& request,
        const planning_scene::PlanningSceneConstPtr& baseline,
        const geometry_msgs::msg::Point& release_position, const std::string& id);
    void execute_steps(const moveit::task_constructor::SolutionBase& solution, const MotionTask& motion);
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
    void initialize_gripper_poses();
    double gripper_joint_target(const std::string& pose) const;
    geometry_msgs::msg::Pose corrected_piece_pose(const msg::DetectedPiece& piece) const;
    std::map<std::string, double> nominal_arm_target(
        const geometry_msgs::msg::Point& point, double gripper_tilt_radians, moveit::core::RobotState& state) const;
    msg::TiltRange get_tilt_intervals(
        const geometry_msgs::msg::Point& point, double min_tilt_radians, double max_tilt_radians,
        moveit::core::RobotState& state, const std::array<double, 4>* joint_offsets = nullptr) const;
    // Tilt from vertically down, in radians; negative values tilt forward.
    std::map<std::string, double> get_arm_target_radians(
        const geometry_msgs::msg::Point& point, const std::array<double, 4>& joint_offsets,
        double gripper_tilt_radians) const;
    void move_arm(const std::map<std::string, double>& target, const std::string& stage_name,
                  double motion_scaling);
    void move_gripper_gradually(double start, double target, double motion_scaling);

    std::map<std::string, double> default_joints_;
    std::map<std::string, double> gripper_joint_positions_;
    rclcpp::Node::SharedPtr node_;
    std::map<std::string, std::shared_ptr<PreparedMotionPlan>> prepared_pieces_;
    std::map<std::string, std::shared_ptr<PreparedMotionPlan>> prepared_dice_;
    // Short-lived cancellation markers also cover requests still queued in ROS.
    std::map<std::string, std::chrono::steady_clock::time_point> discarded_plans_;
    std::string active_plan_id_;
    std::weak_ptr<MotionTask> active_planning_task_;
    std::mutex prepared_mutex_;
    std::size_t next_plan_id_ = 0;
    Scene& scene_;
    // MoveIt interfaces for planning and executing arm and gripper motions.
    moveit::planning_interface::MoveGroupInterface arm_interface_;
    moveit::planning_interface::MoveGroupInterface gripper_interface_;
    rclcpp_action::Client<control_msgs::action::GripperCommand>::SharedPtr gripper_controller_;
    ArmGeometry geometry_;
};
}  // namespace ludo_player
