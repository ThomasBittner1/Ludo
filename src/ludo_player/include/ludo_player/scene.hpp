#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <set>
#include <string>
#include <vector>
#include <Eigen/Geometry>

#include <ludo_player/msg/detected_piece.hpp>
#include <moveit/planning_scene/planning_scene.hpp>
#include <moveit/planning_scene_interface/planning_scene_interface.hpp>
#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <moveit_msgs/srv/get_planning_scene.hpp>

namespace ludo_player
{
inline constexpr double PIECE_HEIGHT = 0.024;
// Collision footprint only; grasp positions and gripper openings are configured separately.
inline constexpr double PIECE_COLLISION_RADIUS = 0.0065;  // 13 mm diameter.
inline constexpr double PIECE_CENTER_HEIGHT = PIECE_HEIGHT / 2;
// Zero-based bowl corner labels shared by the release position and the tall guide.
inline constexpr std::array<std::size_t, 2> DICE_RELEASE_CORNERS = {1, 2};
// Scale bowl_tip about its centre for the release curve: 1.0 is the rim, smaller is inward.
inline constexpr double DICE_RELEASE_CURVE_SCALE = 0.9;
static_assert(DICE_RELEASE_CURVE_SCALE > 0.0 && DICE_RELEASE_CURVE_SCALE <= 1.0,
              "Dice release curve scale must be greater than zero and at most one.");
static_assert(DICE_RELEASE_CORNERS[0] < 4 && DICE_RELEASE_CORNERS[1] < 4 &&
              ((DICE_RELEASE_CORNERS[0] + 1) % 4 == DICE_RELEASE_CORNERS[1] ||
               (DICE_RELEASE_CORNERS[1] + 1) % 4 == DICE_RELEASE_CORNERS[0]),
              "Dice release corners must form a bowl edge.");

class Scene
{
public:
    explicit Scene(const rclcpp::Node::SharedPtr& node);
    void initialize();
    void update_bowl();
    void clear_pieces();
    // Private planning worlds never read another task's mutable execution scene.
    planning_scene::PlanningScenePtr environment_scene(const moveit::core::RobotModelConstPtr& model) const;
    planning_scene::PlanningScenePtr dice_scene(const moveit::core::RobotModelConstPtr& model,
                                               geometry_msgs::msg::Point& release_position) const;
    void require_dice_geometry(const planning_scene::PlanningScene& expected) const;
    // Build detected-piece geometry with collisions allowed; piece tasks enable their checks.
    planning_scene::PlanningScenePtr piece_scene(
        const moveit::core::RobotModelConstPtr& model,
        const std::vector<msg::DetectedPiece>& detections,
        const std::vector<geometry_msgs::msg::Pose>& corrected_centers,
        const std::optional<Eigen::Isometry3d>& piece_transfer,
        const planning_scene::PlanningSceneConstPtr& baseline = nullptr) const;
    void apply_task_scene(const moveit_msgs::msg::PlanningScene& update);
    // Save permissions before applying a task's temporary collision changes.
    void apply_task_scene(const moveit_msgs::msg::PlanningScene& update,
                          const moveit_msgs::msg::AllowedCollisionMatrix& collision_restore);
    // Temporarily ignore board objects and, optionally, the bowl during calibration.
    void allow_calibration_contact(bool include_bowl);
    void restore_collisions();

private:
    void publish_environment_markers();

    rclcpp::Node::SharedPtr node_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_publisher_;
    rclcpp::Client<moveit_msgs::srv::GetPlanningScene>::SharedPtr scene_client_;
    moveit::planning_interface::PlanningSceneInterface interface_;
    std::string bowl_yaml_;
    std::string bowl_geometry_;
    std::vector<geometry_msgs::msg::Point> bowl_tip_outline_;
    std::vector<geometry_msgs::msg::Point> short_extension_marker_points_;
    std::set<std::string> piece_ids_;
    std::optional<std::string> attached_piece_id_;
    std::optional<moveit_msgs::msg::AllowedCollisionMatrix> saved_collision_matrix_;
};
}  // namespace ludo_player
