#pragma once

#include <array>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <control_msgs/action/gripper_command.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include <ludo_player/scene.hpp>
#include <ludo_player/arm_joints.hpp>
#include <ludo_player/joint_calibration_map.hpp>
#include <ludo_player/motion_safety.hpp>
#include <ludo_player/msg/detected_piece.hpp>
#include <ludo_player/msg/piece_move.hpp>
#include <ludo_player/srv/move_piece_plan.hpp>
#include <ludo_player/srv/move_piece_execute.hpp>
#include <ludo_player/srv/discard_plans.hpp>
#include <ludo_player/srv/roll_dice_execute.hpp>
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
class JointCoordinateConverter;

class RobotMotion
{
public:
    RobotMotion(const rclcpp::Node::SharedPtr& node, Scene& scene, MotionSafety& motion_safety,
                JointCalibrationMap& joint_calibration_map);
    void reload_joint_calibration();
    srv::MovePiecePlan::Response move_piece_plan(const srv::MovePiecePlan::Request& request);
    srv::MovePieceExecute::Response move_piece_execute(const srv::MovePieceExecute::Request& request);
    srv::DiscardPlans::Response discard_plans(const srv::DiscardPlans::Request& request);
    srv::RollDiceExecute::Response roll_dice_execute(const srv::RollDiceExecute::Request& request);
    srv::RollDicePlan::Response roll_dice_plan(const srv::RollDicePlan::Request& request);
    srv::MoveArmSimple::Response move_arm_simple(const srv::MoveArmSimple::Request& request);
    srv::MoveArmHome::Response move_arm_home(const srv::MoveArmHome::Request& request);
    srv::GetTiltRangeTables::Response get_tilt_range_tables(const srv::GetTiltRangeTables::Request& request) const;
    srv::MoveGripper::Response move_gripper(const srv::MoveGripper::Request& request);

private:
    struct ArmStagePrecision
    {
        bool require_precise_completion = false;
        bool require_precise_start = false;
        double completion_tolerance_degrees = 1.0;
        double start_tolerance_degrees = 1.0;
    };

    struct MotionTask;
    void set_planning_start(planning_scene::PlanningScene& planning_scene, bool use_home_start_state,
                            const std::string& expected_gripper_pose);
    void require_planned_motor_start_state(const moveit::core::RobotState& planned_start_state) const;
    // These helpers require plan_state_mutex_.
    void require_plan_active(const std::string& plan_id) const;
    void plan_task(const std::shared_ptr<MotionTask>& motion_task, const std::string& plan_id);
    std::shared_ptr<MotionTask>
    prepare_piece_task(const msg::PieceMove& request,
                       const planning_scene::PlanningSceneConstPtr& planning_scene_before_move,
                       double initial_pickup_piece_radius_multiplier);
    std::shared_ptr<MotionTask>
    prepare_dice_task(const srv::RollDicePlan::Request& request,
                      const planning_scene::PlanningSceneConstPtr& planning_scene_before_move,
                      const geometry_msgs::msg::Point& release_position, const std::string& plan_id);
    void preflight_steps(const moveit::task_constructor::SolutionBase& solution, const MotionTask& motion) const;
    void execute_steps(const moveit::task_constructor::SolutionBase& solution, const MotionTask& motion);
    struct ArmGeometry
    {
        Eigen::Vector3d shoulder_position;
        double upper_arm_length;
        double forearm_length;
        double wrist_to_grasp_length;
        double upper_arm_zero_radians;
    };
    void initialize_arm_geometry();
    void initialize_gripper_poses();
    double gripper_joint_target(const std::string& pose_name) const;
    geometry_msgs::msg::Pose observed_piece_pose(const msg::DetectedPiece& piece) const;
    ArmJointRadians nominal_arm_target(const geometry_msgs::msg::Point& target_position,
                                       double gripper_tilt_radians,
                                       moveit::core::RobotState& candidate_robot_state) const;
    enum class TiltRangePreference { widest, highest };
    msg::TiltRange get_reachable_tilt_range(
        const geometry_msgs::msg::Point& target_position, double min_tilt_radians, double max_tilt_radians,
        moveit::core::RobotState& tilt_search_robot_state, TiltRangePreference tilt_range_preference,
        const planning_scene::PlanningScene* self_collision_scene = nullptr) const;
    // Tilt from vertically down, in radians; negative values tilt forward.
    ArmJointRadians get_arm_target_radians(const std::string& stage_description,
                                          const geometry_msgs::msg::Point& target_position,
                                          double gripper_tilt_radians) const;
    void plan_and_execute_arm_to_joint_target(const ArmJointRadians& target_joint_radians,
                                              const std::string& stage_name, double speed_scaling,
                                              const ArmStagePrecision& arm_stage_precision);
    void move_gripper_to_joint_position(double gripper_joint_position, bool require_reached_goal = true);
    void execute_arm_trajectory(trajectory_msgs::msg::JointTrajectory arm_trajectory,
                                const std::string& stage_name, double speed_scaling,
                                const ArmStagePrecision& arm_stage_precision);
    void move_gripper_gradually(double start_joint_position, double target_joint_position, double speed_scaling);

    ArmJointRadians nominal_home_joint_radians() const;
    std::optional<ArmJointRadians> motor_home_joint_radians_;
    std::map<std::string, double> gripper_joint_position_by_pose_name_;
    rclcpp::Node::SharedPtr node_;
    std::map<std::string, std::vector<std::shared_ptr<MotionTask>>> piece_motion_tasks_by_plan_id_;
    std::map<std::string, std::vector<std::shared_ptr<MotionTask>>> dice_motion_tasks_by_plan_id_;
    // Short-lived cancellation markers also cover requests still queued in ROS.
    std::map<std::string, std::chrono::steady_clock::time_point> plan_discard_timestamp_by_id_;
    std::string active_plan_id_;
    std::weak_ptr<MotionTask> active_planning_task_;
    std::mutex plan_state_mutex_;
    Scene& scene_;
    MotionSafety& motion_safety_;
    JointCalibrationMap& joint_calibration_map_;
    std::shared_ptr<JointCoordinateConverter> joint_coordinate_converter_;
    // MoveIt interfaces for planning and executing arm and gripper motions.
    moveit::planning_interface::MoveGroupInterface arm_interface_;
    moveit::planning_interface::MoveGroupInterface gripper_interface_;
    rclcpp_action::Client<control_msgs::action::FollowJointTrajectory>::SharedPtr arm_controller_;
    rclcpp_action::Client<control_msgs::action::GripperCommand>::SharedPtr gripper_controller_;
    ArmGeometry arm_geometry_;
};
}  // namespace ludo_player
