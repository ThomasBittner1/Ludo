#include <ludo_player/robot_motion.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <Eigen/Geometry>

namespace ludo_player
{
void RobotMotion::initialize_arm_geometry()
{
    moveit::core::RobotState state(arm_interface_.getRobotModel());
    state.setToDefaultValues();
    state.setVariablePositions(std::map<std::string, double>{
        {"joint1", 0.0}, {"joint2", 0.0}, {"joint3", 0.0}, {"joint4", 0.0}});
    state.update();
    const Eigen::Vector3d shoulder = state.getGlobalLinkTransform("link3").translation();
    const Eigen::Vector3d elbow = state.getGlobalLinkTransform("link4").translation();
    const Eigen::Vector3d wrist = state.getGlobalLinkTransform("link5").translation();
    const Eigen::Vector3d grasp = state.getGlobalLinkTransform("piece_grasp_frame").translation();
    geometry_ = {shoulder, (elbow - shoulder).norm(), (wrist - elbow).norm(), (grasp - wrist).norm(),
                 std::atan2((elbow - shoulder).z(), (elbow - shoulder).x())};
}

std::map<std::string, double> RobotMotion::nominal_arm_target(
    const geometry_msgs::msg::Point& point, double gripper_tilt_radians, moveit::core::RobotState& state) const
{
    // The vendor's position-only IK does not constrain the grasp-frame orientation.
    const auto& [shoulder, upper, lower, tool, upper_angle] = geometry_;
    const double radial = std::hypot(point.x - shoulder.x(), point.y - shoulder.y()) + tool * std::sin(gripper_tilt_radians);
    const double height = point.z + tool * std::cos(gripper_tilt_radians) - shoulder.z();
    const double cosine = (radial * radial + height * height - upper * upper - lower * lower) /
                          (2 * upper * lower);
    if (std::abs(cosine) > 1.0 + 1e-9)
        throw std::invalid_argument("That position is outside the robot's reach.");
    for (const double elbow_angle_radians : {-std::acos(std::clamp(cosine, -1.0, 1.0)),
                                    std::acos(std::clamp(cosine, -1.0, 1.0))})
    {
        const double shoulder_angle = std::atan2(height, radial) -
                                      std::atan2(lower * std::sin(elbow_angle_radians), upper + lower * std::cos(elbow_angle_radians));
        const double joint2 = upper_angle - shoulder_angle;
        const double joint3 = -elbow_angle_radians - upper_angle;
        std::map<std::string, double> target = {
            {"joint1", std::atan2(point.y - shoulder.y(), point.x - shoulder.x())},
            {"joint2", joint2}, {"joint3", joint3}, {"joint4", std::acos(-1.0) / 2 + gripper_tilt_radians - joint2 - joint3}};
        state.setVariablePositions(target);
        state.update();
        const Eigen::Vector3d expected(point.x, point.y, point.z);
        if (state.satisfiesBounds(state.getJointModelGroup("arm")) &&
            (state.getGlobalLinkTransform("piece_grasp_frame").translation() - expected).norm() < 1e-6)
            return target;
    }
    throw std::invalid_argument("The robot cannot reach that position with the requested gripper tilt.");
}

std::map<std::string, double> RobotMotion::get_arm_target_radians(
    const geometry_msgs::msg::Point& point, const std::array<double, 4>& joint_offsets,
    double gripper_tilt_radians) const
{
    if (!std::isfinite(gripper_tilt_radians))
        throw std::invalid_argument("Gripper tilt must be a finite angle in radians.");
    if (!std::all_of(joint_offsets.begin(), joint_offsets.end(),
                     [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("Joint offsets must contain four finite angles in radians.");
    moveit::core::RobotState state(arm_interface_.getRobotModel());
    state.setToDefaultValues();
    auto target = nominal_arm_target(point, gripper_tilt_radians, state);
    for (std::size_t index = 0; index < joint_offsets.size(); ++index)
        target.at("joint" + std::to_string(index + 1)) += joint_offsets[index];
    state.setVariablePositions(target);
    // Saturate the calibrated joint positions using the loaded robot model's limits.
    state.enforceBounds(state.getJointModelGroup("arm"));
    for (auto& [name, value] : target)
        value = state.getVariablePosition(name);
    return target;
}

geometry_msgs::msg::Pose RobotMotion::corrected_piece_pose(const msg::DetectedPiece& piece) const
{
    const auto& base = piece.base.point;
    if (piece.base.header.frame_id != "world" ||
        !std::isfinite(base.x) || !std::isfinite(base.y) || !std::isfinite(base.z))
        throw std::invalid_argument("Detected piece bases must contain finite world coordinates in metres.");
    if (!std::isfinite(piece.grasp_height) || piece.grasp_height <= 0.0)
        throw std::invalid_argument("Piece grasp height must be a positive finite distance above its base.");
    auto pickup = base;
    pickup.z += piece.grasp_height;
    const auto corrected_joints = get_arm_target_radians(pickup, piece.joint_offsets, piece.gripper_tilt_radians);

    moveit::core::RobotState state(arm_interface_.getRobotModel());
    state.setToDefaultValues();
    nominal_arm_target(pickup, piece.gripper_tilt_radians, state);
    const Eigen::Isometry3d nominal_grasp = state.getGlobalLinkTransform("piece_grasp_frame");
    state.setVariablePositions(corrected_joints);
    state.update();
    const Eigen::Isometry3d corrected_grasp = state.getGlobalLinkTransform("piece_grasp_frame");
    Eigen::Isometry3d nominal_piece = Eigen::Isometry3d::Identity();
    nominal_piece.translation() = Eigen::Vector3d(base.x, base.y, base.z + PIECE_CENTER_HEIGHT);
    const Eigen::Isometry3d proxy = corrected_grasp * nominal_grasp.inverse() * nominal_piece;
    const Eigen::Quaterniond rotation(proxy.rotation());
    geometry_msgs::msg::Pose result;
    result.position.x = proxy.translation().x();
    result.position.y = proxy.translation().y();
    result.position.z = proxy.translation().z();
    result.orientation.x = rotation.x();
    result.orientation.y = rotation.y();
    result.orientation.z = rotation.z();
    result.orientation.w = rotation.w();
    return result;
}

msg::TiltRange RobotMotion::get_tilt_intervals(
    const geometry_msgs::msg::Point& point, double min_tilt_radians, double max_tilt_radians,
    moveit::core::RobotState& state, const std::array<double, 4>* joint_offsets) const
{
    msg::TiltRange result;
    result.distance = std::hypot(point.x - geometry_.shoulder.x(), point.y - geometry_.shoulder.y());
    result.height = point.z;
    const int steps = static_cast<int>(std::ceil((max_tilt_radians - min_tilt_radians) / (std::acos(-1.0) / 1800)));
    bool in_interval = false;
    for (int index = 0; index <= steps; ++index)
    {
        const double gripper_tilt_radians = min_tilt_radians + (max_tilt_radians - min_tilt_radians) * index / steps;
        try
        {
            auto target = nominal_arm_target(point, gripper_tilt_radians, state);
            if (joint_offsets)
            {
                for (std::size_t joint = 0; joint < joint_offsets->size(); ++joint)
                    target.at("joint" + std::to_string(joint + 1)) += (*joint_offsets)[joint];
                state.setVariablePositions(target);
                if (!state.satisfiesBounds(state.getJointModelGroup("arm")))
                    throw std::invalid_argument("Calibrated arm target exceeds joint limits.");
            }
            if (!in_interval)
            {
                result.min_tilts_radians.push_back(gripper_tilt_radians);
                result.max_tilts_radians.push_back(gripper_tilt_radians);
            }
            result.max_tilts_radians.back() = gripper_tilt_radians;
            in_interval = true;
        }
        catch (const std::invalid_argument&)
        {
            in_interval = false;
        }
    }
    return result;
}

}  // namespace ludo_player
