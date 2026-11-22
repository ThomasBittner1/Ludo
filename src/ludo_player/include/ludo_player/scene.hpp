#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <ludo_player/srv/add_piece.hpp>
#include <ludo_player/msg/detected_piece.hpp>
#include <moveit/planning_scene_interface/planning_scene_interface.hpp>
#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <moveit_msgs/srv/get_planning_scene.hpp>

namespace ludo_player
{
inline constexpr double BOARD_SURFACE_Z = 0.001;
inline constexpr double PIECE_HEIGHT = 0.024;
inline constexpr double PIECE_RADIUS = 0.004;
inline constexpr double PIECE_CENTER_HEIGHT = 0.020;

class Scene
{
public:
    explicit Scene(const rclcpp::Node::SharedPtr& node);
    void initialize();
    void update_box();
    srv::AddPiece::Response add(const srv::AddPiece::Request& request);
    void replace(const std::vector<msg::DetectedPiece>& detections,
                 const std::vector<geometry_msgs::msg::Pose>& corrected_centers);
    std::optional<msg::DetectedPiece> detected_piece(std::int32_t id) const;
    void set_piece_pose(std::int32_t id, const geometry_msgs::msg::Pose& pose);
    std::vector<std::int32_t> ids() const;
    moveit_msgs::msg::CollisionObject piece(std::int32_t id) const;
    std::optional<std::int32_t> held_piece() const;
    void allow_contact(std::int32_t id, const std::vector<std::string>& object_names);
    void allow_contact(const std::vector<std::int32_t>& ids, const std::vector<std::string>& object_names);
    void restore_collisions();
    void attach(std::int32_t id, const geometry_msgs::msg::Pose& grasp_pose,
                const std::vector<std::string>& touch_link_names);
    geometry_msgs::msg::Pose place(std::int32_t id, const geometry_msgs::msg::Pose& grasp_pose);
    static void validate_position(const geometry_msgs::msg::PointStamped& base);

private:
    void publish_labels(const std::vector<std::int32_t>& removed_ids = {});

    rclcpp::Node::SharedPtr node_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr label_publisher_;
    rclcpp::Client<moveit_msgs::srv::GetPlanningScene>::SharedPtr scene_client_;
    moveit::planning_interface::PlanningSceneInterface interface_;
    std::string box_yaml_;
    std::string box_geometry_;
    std::vector<geometry_msgs::msg::Point> box_tip_outline_;
    std::map<std::int32_t, moveit_msgs::msg::CollisionObject> pieces_;
    std::map<std::int32_t, msg::DetectedPiece> detected_pieces_;
    std::map<std::int32_t, moveit_msgs::msg::AttachedCollisionObject> attached_;
    std::optional<moveit_msgs::msg::AllowedCollisionMatrix> saved_collision_matrix_;
};
}  // namespace ludo_player
