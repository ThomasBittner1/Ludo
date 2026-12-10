#include <ludo_player/robot_motion.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <Eigen/Geometry>

namespace ludo_player
{
void RobotMotion::initialize_arm_geometry()
{
    moveit::core::RobotState zero_joint_robot_state(arm_interface_.getRobotModel());
    zero_joint_robot_state.setToDefaultValues();
    zero_joint_robot_state.setVariablePositions(
        std::map<std::string, double>{{"joint1", 0.0}, {"joint2", 0.0}, {"joint3", 0.0}, {"joint4", 0.0}});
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

std::map<std::string, double> RobotMotion::nominal_arm_target(const geometry_msgs::msg::Point& target_position_m,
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
        std::map<std::string, double> target_joint_positions_radians = {
            {"joint1",
             std::atan2(target_position_m.y - shoulder_position_m.y(), target_position_m.x - shoulder_position_m.x())},
            {"joint2", joint2_position_radians},
            {"joint3", joint3_position_radians},
            {"joint4", std::acos(-1.0) / 2 + gripper_tilt_radians - joint2_position_radians - joint3_position_radians}};
        candidate_robot_state.setVariablePositions(target_joint_positions_radians);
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

std::map<std::string, double> RobotMotion::get_arm_target_radians(const geometry_msgs::msg::Point& target_position_m,
                                                                  const std::array<double, 4>& joint_offsets_radians,
                                                                  double gripper_tilt_radians) const
{
    if (!std::isfinite(gripper_tilt_radians))
        throw std::invalid_argument("Gripper tilt must be a finite angle in radians.");
    if (!std::all_of(joint_offsets_radians.begin(), joint_offsets_radians.end(),
                     [](double joint_offset_radians) { return std::isfinite(joint_offset_radians); }))
        throw std::invalid_argument("Joint offsets must contain four finite angles in radians.");
    moveit::core::RobotState calibrated_robot_state(arm_interface_.getRobotModel());
    calibrated_robot_state.setToDefaultValues();
    auto target_joint_positions_radians =
        nominal_arm_target(target_position_m, gripper_tilt_radians, calibrated_robot_state);
    for (std::size_t index = 0; index < joint_offsets_radians.size(); ++index)
        target_joint_positions_radians.at("joint" + std::to_string(index + 1)) += joint_offsets_radians[index];
    calibrated_robot_state.setVariablePositions(target_joint_positions_radians);
    // Saturate the calibrated joint positions using the loaded robot model's limits.
    calibrated_robot_state.enforceBounds(calibrated_robot_state.getJointModelGroup("arm"));
    for (auto& [joint_name, joint_position_radians] : target_joint_positions_radians)
        joint_position_radians = calibrated_robot_state.getVariablePosition(joint_name);
    return target_joint_positions_radians;
}

geometry_msgs::msg::Pose RobotMotion::corrected_piece_pose(const msg::DetectedPiece& piece) const
{
    const auto& piece_base_position_m = piece.base.point;
    if (piece.base.header.frame_id != "world" || !std::isfinite(piece_base_position_m.x) ||
        !std::isfinite(piece_base_position_m.y) || !std::isfinite(piece_base_position_m.z))
        throw std::invalid_argument("Detected piece bases must contain finite world coordinates in metres.");
    if (!std::isfinite(piece.grasp_height) || piece.grasp_height <= 0.0)
        throw std::invalid_argument("Piece grasp height must be a positive finite distance above its base.");
    auto pickup_position_m = piece_base_position_m;
    pickup_position_m.z += piece.grasp_height;
    const auto corrected_joint_positions_radians =
        get_arm_target_radians(pickup_position_m, piece.joint_offsets, piece.gripper_tilt_radians);

    moveit::core::RobotState calibration_robot_state(arm_interface_.getRobotModel());
    calibration_robot_state.setToDefaultValues();
    nominal_arm_target(pickup_position_m, piece.gripper_tilt_radians, calibration_robot_state);
    const Eigen::Isometry3d nominal_grasp_transform =
        calibration_robot_state.getGlobalLinkTransform("piece_grasp_frame");
    calibration_robot_state.setVariablePositions(corrected_joint_positions_radians);
    calibration_robot_state.update();
    const Eigen::Isometry3d corrected_grasp_transform =
        calibration_robot_state.getGlobalLinkTransform("piece_grasp_frame");
    Eigen::Isometry3d nominal_piece_transform = Eigen::Isometry3d::Identity();
    nominal_piece_transform.translation() = Eigen::Vector3d(piece_base_position_m.x, piece_base_position_m.y,
                                                            piece_base_position_m.z + PIECE_CENTER_HEIGHT_M);
    const Eigen::Isometry3d corrected_piece_transform =
        corrected_grasp_transform * nominal_grasp_transform.inverse() * nominal_piece_transform;
    const Eigen::Quaterniond corrected_piece_orientation(corrected_piece_transform.rotation());
    geometry_msgs::msg::Pose corrected_pose;
    corrected_pose.position.x = corrected_piece_transform.translation().x();
    corrected_pose.position.y = corrected_piece_transform.translation().y();
    corrected_pose.position.z = corrected_piece_transform.translation().z();
    corrected_pose.orientation.x = corrected_piece_orientation.x();
    corrected_pose.orientation.y = corrected_piece_orientation.y();
    corrected_pose.orientation.z = corrected_piece_orientation.z();
    corrected_pose.orientation.w = corrected_piece_orientation.w();
    return corrected_pose;
}

msg::TiltRange RobotMotion::get_tilt_intervals(const geometry_msgs::msg::Point& target_position_m,
                                               double min_tilt_radians, double max_tilt_radians,
                                               moveit::core::RobotState& tilt_search_robot_state,
                                               const std::array<double, 4>* joint_offsets_radians) const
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
            auto target_joint_positions_radians =
                nominal_arm_target(target_position_m, gripper_tilt_radians, tilt_search_robot_state);
            if (joint_offsets_radians)
            {
                for (std::size_t joint_index = 0; joint_index < joint_offsets_radians->size(); ++joint_index)
                    target_joint_positions_radians.at("joint" + std::to_string(joint_index + 1)) +=
                        (*joint_offsets_radians)[joint_index];
                tilt_search_robot_state.setVariablePositions(target_joint_positions_radians);
                if (!tilt_search_robot_state.satisfiesBounds(tilt_search_robot_state.getJointModelGroup("arm")))
                    throw std::invalid_argument("Calibrated arm target exceeds joint limits.");
            }
            if (!previous_tilt_was_reachable)
            {
                reachable_tilt_ranges.min_tilts_radians.push_back(gripper_tilt_radians);
                reachable_tilt_ranges.max_tilts_radians.push_back(gripper_tilt_radians);
            }
            reachable_tilt_ranges.max_tilts_radians.back() = gripper_tilt_radians;
            previous_tilt_was_reachable = true;
        }
        catch (const std::invalid_argument&)
        {
            previous_tilt_was_reachable = false;
        }
    }
    return reachable_tilt_ranges;
}

}  // namespace ludo_player
