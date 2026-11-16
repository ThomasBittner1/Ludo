#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include <ludo_player/scene.hpp>
#include <ludo_player/srv/move_piece.hpp>
#include <ludo_player/srv/jog_grasp.hpp>
#include <ludo_player/srv/default_pose.hpp>
#include <moveit/move_group_interface/move_group_interface.hpp>

namespace ludo_player
{
class PieceMover
{
public:
    PieceMover(const rclcpp::Node::SharedPtr& node, Scene& scene);
    srv::MovePiece::Response move(const srv::MovePiece::Request& request);
    srv::JogGrasp::Response jog(const srv::JogGrasp::Request& request);
    srv::DefaultPose::Response default_pose();

private:
    // Bend from vertically down, in radians; negative values tilt forward.
    std::map<std::string, double> arm_target(
        const geometry_msgs::msg::Point& point, const std::array<double, 4>& joint_offsets,
        double bend = -0.5235987755982988) const;  // -30 degrees.
    void move_arm(const std::map<std::string, double>& target, const std::string& stage_name);
    void move_gripper(const std::string& posture_name);

    std::map<std::string, double> default_joints_;
    Scene& scene_;
    // MoveIt interfaces for planning and executing arm and gripper motions.
    moveit::planning_interface::MoveGroupInterface arm_interface_;
    moveit::planning_interface::MoveGroupInterface gripper_interface_;
    const std::vector<std::string> touch_link_names_ = {
        "gripper_left_link", "gripper_right_link", "gripper_left_pad", "gripper_right_pad"};
};
}  // namespace ludo_player
