#pragma once

#include <map>
#include <string>
#include <vector>

#include <ludo_player/scene.hpp>
#include <ludo_player/srv/move_piece.hpp>
#include <ludo_player/srv/jog_grasp.hpp>
#include <moveit/move_group_interface/move_group_interface.hpp>

namespace ludo_player
{
class PieceMover
{
public:
    PieceMover(const rclcpp::Node::SharedPtr& node, Scene& scene);
    srv::AddPiece::Response move_to_piece(const srv::AddPiece::Request& request);
    srv::MovePiece::Response move(const srv::MovePiece::Request& request);
    srv::JogGrasp::Response jog(const srv::JogGrasp::Request& request);

private:
    std::map<std::string, double> arm_target(const geometry_msgs::msg::Point& point) const;
    void move_arm(const std::map<std::string, double>& target, const std::string& stage_name);
    void move_gripper(const std::string& posture_name);

    Scene& scene_;
    // MoveIt interfaces for planning and executing arm and gripper motions.
    moveit::planning_interface::MoveGroupInterface arm_interface_;
    moveit::planning_interface::MoveGroupInterface gripper_interface_;
    const std::vector<std::string> touch_link_names_ = {
        "gripper_left_link", "gripper_right_link", "gripper_left_pad", "gripper_right_pad"};
};
}  // namespace ludo_player
