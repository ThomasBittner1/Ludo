#pragma once

#include <map>
#include <optional>
#include <string>
#include <vector>

#include <ludo_player/piece_scene.hpp>
#include <ludo_player/srv/move_piece.hpp>
#include <moveit/move_group_interface/move_group_interface.hpp>

namespace ludo_player
{
class PieceMover
{
public:
    PieceMover(const rclcpp::Node::SharedPtr& node, PieceScene& scene);
    srv::MovePiece::Response move(const srv::MovePiece::Request& request);

private:
    std::map<std::string, double> arm_target(const geometry_msgs::msg::Point& point) const;
    void move_arm(const std::map<std::string, double>& target, const std::string& stage);
    void move_gripper(const std::string& posture);

    PieceScene& scene_;
    moveit::planning_interface::MoveGroupInterface arm_;
    moveit::planning_interface::MoveGroupInterface gripper_;
    std::optional<std::int32_t> held_id_;
    const std::vector<std::string> touch_links_ = {
        "gripper_left_link", "gripper_right_link", "gripper_left_pad", "gripper_right_pad"};
};
}  // namespace ludo_player
