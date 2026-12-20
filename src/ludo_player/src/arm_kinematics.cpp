#include <ludo_player/robot_motion.hpp>

#include <algorithm>
#include <cmath>
#include <exception>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <angles/angles.h>
#include <Eigen/Geometry>
#include <moveit/collision_detection/collision_common.hpp>

namespace ludo_player
{
void RobotMotion::initialize_arm_geometry()
{
    moveit::core::RobotState zero_joint_robot_state(arm_interface_.getRobotModel());
    zero_joint_robot_state.setToDefaultValues();
    zero_joint_robot_state.setVariablePositions(to_named_arm_joint_radians(ArmJointRadians{}));
    zero_joint_robot_state.update();
    const Eigen::Vector3d shoulder_position_m = zero_joint_robot_state.getGlobalLinkTransform("link3").translation();
    const Eigen::Vector3d elbow_position_m = zero_joint_robot_state.getGlobalLinkTransform("link4").translation();
    const Eigen::Vector3d wrist_position_m = zero_joint_robot_state.getGlobalLinkTransform("link5").translation();
    const Eigen::Vector3d grasp_position_m =
        zero_joint_robot_state.getGlobalLinkTransform("piece_grasp_frame").translation();
    arm_geometry_ = {
        shoulder_position_m, (elbow_position_m - shoulder_position_m).norm(),
        (wrist_position_m - elbow_position_m).norm(), (grasp_position_m - wrist_position_m).norm(),
        std::atan2((elbow_position_m - shoulder_position_m).z(), (elbow_position_m - shoulder_position_m).x())};
}

ArmJointRadians RobotMotion::nominal_arm_target(const geometry_msgs::msg::Point& target_position_m,
                                                double gripper_tilt_radians,
                                                moveit::core::RobotState& candidate_robot_state) const
{
    // The vendor's position-only IK does not constrain the grasp-frame orientation.
    const auto& [shoulder_position_m, upper_arm_length_m, forearm_length_m, wrist_to_grasp_length_m,
                 upper_arm_zero_angle_radians] = arm_geometry_;
    const double wrist_radial_distance_m =
        std::hypot(target_position_m.x - shoulder_position_m.x(), target_position_m.y - shoulder_position_m.y()) +
        wrist_to_grasp_length_m * std::sin(gripper_tilt_radians);
    const double wrist_height_above_shoulder_m =
        target_position_m.z + wrist_to_grasp_length_m * std::cos(gripper_tilt_radians) - shoulder_position_m.z();
    const double elbow_angle_cosine = (wrist_radial_distance_m * wrist_radial_distance_m +
                                       wrist_height_above_shoulder_m * wrist_height_above_shoulder_m -
                                       upper_arm_length_m * upper_arm_length_m - forearm_length_m * forearm_length_m) /
                                      (2 * upper_arm_length_m * forearm_length_m);
    if (std::abs(elbow_angle_cosine) > 1.0 + 1e-9)
        throw std::invalid_argument("That position is outside the robot's reach.");
    for (const double elbow_angle_radians :
         {-std::acos(std::clamp(elbow_angle_cosine, -1.0, 1.0)), std::acos(std::clamp(elbow_angle_cosine, -1.0, 1.0))})
    {
        const double shoulder_angle_radians =
            std::atan2(wrist_height_above_shoulder_m, wrist_radial_distance_m) -
            std::atan2(forearm_length_m * std::sin(elbow_angle_radians),
                       upper_arm_length_m + forearm_length_m * std::cos(elbow_angle_radians));
        const double joint2_position_radians = upper_arm_zero_angle_radians - shoulder_angle_radians;
        const double joint3_position_radians = -elbow_angle_radians - upper_arm_zero_angle_radians;
        const ArmJointRadians target_joint_positions_radians{
            std::atan2(target_position_m.y - shoulder_position_m.y(), target_position_m.x - shoulder_position_m.x()),
            joint2_position_radians,
            joint3_position_radians,
            std::acos(-1.0) / 2 + gripper_tilt_radians - joint2_position_radians - joint3_position_radians};
        candidate_robot_state.setVariablePositions(to_named_arm_joint_radians(target_joint_positions_radians));
        candidate_robot_state.update();
        const Eigen::Vector3d expected_grasp_position_m(target_position_m.x, target_position_m.y, target_position_m.z);
        if (candidate_robot_state.satisfiesBounds(candidate_robot_state.getJointModelGroup("arm")) &&
            (candidate_robot_state.getGlobalLinkTransform("piece_grasp_frame").translation() -
             expected_grasp_position_m)
                    .norm() < 1e-6)
            return target_joint_positions_radians;
    }
    throw std::invalid_argument("The robot cannot reach that position with the requested gripper tilt.");
}

ArmJointRadians RobotMotion::get_arm_target_radians(const std::string& stage_description,
                                                   const geometry_msgs::msg::Point& target_position_m,
                                                   double gripper_tilt_radians) const
{
    try
    {
        if (!std::isfinite(gripper_tilt_radians))
            throw std::invalid_argument("Gripper tilt must be a finite angle in radians.");
        moveit::core::RobotState nominal_robot_state(arm_interface_.getRobotModel());
        nominal_robot_state.setToDefaultValues();
        return nominal_arm_target(target_position_m, gripper_tilt_radians, nominal_robot_state);
    }
    catch (const std::exception& error)
    {
        std::ostringstream error_description;
        error_description << stage_description << " at world (x=" << std::fixed << std::setprecision(4)
                          << target_position_m.x << ", y=" << target_position_m.y << ", z=" << target_position_m.z
                          << ") m, tilt=" << std::setprecision(1) << angles::to_degrees(gripper_tilt_radians)
                          << " deg: " << error.what();
        throw std::runtime_error(error_description.str());
    }
}

geometry_msgs::msg::Pose RobotMotion::observed_piece_pose(const msg::DetectedPiece& piece) const
{
    const auto& piece_base_position_m = piece.base.point;
    if (piece.base.header.frame_id != "world" || !std::isfinite(piece_base_position_m.x) ||
        !std::isfinite(piece_base_position_m.y) || !std::isfinite(piece_base_position_m.z))
        throw std::invalid_argument("Detected piece bases must contain finite world coordinates in metres.");
    geometry_msgs::msg::Pose observed_pose;
    observed_pose.position = piece_base_position_m;
    observed_pose.position.z += PIECE_CENTER_HEIGHT_M;
    observed_pose.orientation.w = 1.0;
    return observed_pose;
}

msg::TiltRange RobotMotion::get_tilt_intervals(const geometry_msgs::msg::Point& target_position_m,
                                               double min_tilt_radians, double max_tilt_radians,
                                               moveit::core::RobotState& tilt_search_robot_state,
                                               const planning_scene::PlanningScene* self_collision_scene) const
{
    msg::TiltRange reachable_tilt_ranges;
    reachable_tilt_ranges.distance = std::hypot(target_position_m.x - arm_geometry_.shoulder_position_m.x(),
                                                target_position_m.y - arm_geometry_.shoulder_position_m.y());
    reachable_tilt_ranges.height = target_position_m.z;
    const int tilt_sample_count =
        static_cast<int>(std::ceil((max_tilt_radians - min_tilt_radians) / (std::acos(-1.0) / 1800)));
    bool previous_tilt_was_reachable = false;
    for (int index = 0; index <= tilt_sample_count; ++index)
    {
        const double gripper_tilt_radians =
            min_tilt_radians + (max_tilt_radians - min_tilt_radians) * index / tilt_sample_count;
        try
        {
            nominal_arm_target(target_position_m, gripper_tilt_radians, tilt_search_robot_state);
            bool tilt_is_collision_free = true;
            if (self_collision_scene)
            {
                collision_detection::CollisionRequest collision_request;
                for (const auto* gripper_pose : {"open_piece", "close_piece"})
                {
                    if (tilt_is_collision_free)
                    {
                        tilt_search_robot_state.setVariablePosition("gripper_left_joint", gripper_joint_target(gripper_pose));
                        tilt_search_robot_state.update();
                        collision_detection::CollisionResult collision_result;
                        self_collision_scene->checkSelfCollision(collision_request, collision_result,
                                                                  tilt_search_robot_state);
                        tilt_is_collision_free = !collision_result.collision;
                    }
                }
            }
            if (tilt_is_collision_free)
            {
                if (!previous_tilt_was_reachable)
                {
                    reachable_tilt_ranges.min_tilts_radians.push_back(gripper_tilt_radians);
                    reachable_tilt_ranges.max_tilts_radians.push_back(gripper_tilt_radians);
                }
                reachable_tilt_ranges.max_tilts_radians.back() = gripper_tilt_radians;
            }
            previous_tilt_was_reachable = tilt_is_collision_free;
        }
        catch (const std::invalid_argument&)
        {
            previous_tilt_was_reachable = false;
        }
    }
    return reachable_tilt_ranges;
}

}  // namespace ludo_player
