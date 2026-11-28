#pragma once

#include <optional>
#include <string>
#include <vector>
#include <Eigen/Geometry>

#include <ludo_player/msg/detected_piece.hpp>
#include <moveit/planning_scene_interface/planning_scene_interface.hpp>
#include <moveit/robot_trajectory/robot_trajectory.hpp>
#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <moveit_msgs/srv/get_planning_scene.hpp>

namespace ludo_player
{
inline constexpr double PIECE_HEIGHT = 0.024;
inline constexpr double PIECE_RADIUS = 0.004;
inline constexpr double PIECE_CENTER_HEIGHT = PIECE_HEIGHT / 2;

class Scene
{
public:
    explicit Scene(const rclcpp::Node::SharedPtr& node);
    void initialize();
    void update_box();
    void clear_pieces();
    void replace(const std::vector<msg::DetectedPiece>& detections,
                 const std::vector<geometry_msgs::msg::Pose>& corrected_centers,
                 const std::optional<Eigen::Isometry3d>& piece_transfer);
    bool held_piece() const { return attached_.has_value(); }
    void allow_contact(const std::vector<std::string>& link_names, bool all_pieces = false);
    void restore_collisions();
    bool trajectory_is_collision_free(const robot_trajectory::RobotTrajectory& trajectory);
    void attach(const geometry_msgs::msg::Pose& grasp_pose,
                const std::vector<std::string>& touch_link_names);
    void place(const geometry_msgs::msg::Pose& grasp_pose);

private:
    const moveit_msgs::msg::CollisionObject& first_piece() const;
    void publish_environment();

    rclcpp::Node::SharedPtr node_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_publisher_;
    rclcpp::Client<moveit_msgs::srv::GetPlanningScene>::SharedPtr scene_client_;
    moveit::planning_interface::PlanningSceneInterface interface_;
    std::string box_yaml_;
    std::string box_geometry_;
    std::vector<geometry_msgs::msg::Point> box_tip_outline_;
    std::vector<moveit_msgs::msg::CollisionObject> pieces_;
    std::optional<moveit_msgs::msg::AttachedCollisionObject> attached_;
    std::optional<moveit_msgs::msg::AllowedCollisionMatrix> saved_collision_matrix_;
};
}  // namespace ludo_player
