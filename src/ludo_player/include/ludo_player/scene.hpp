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
#include <moveit_msgs/msg/constraints.hpp>
#include <moveit_msgs/srv/get_planning_scene.hpp>

namespace ludo_player
{
inline constexpr double PIECE_HEIGHT_M = 0.024;
// Collision footprint only; grasp positions and gripper openings are configured separately.
inline constexpr double PIECE_COLLISION_RADIUS_M = 0.0065; // 13 mm diameter.
inline constexpr double PIECE_CENTER_HEIGHT_M = PIECE_HEIGHT_M / 2;
// Zero-based bowl corner labels shared by the release position and the tall guide.
inline constexpr std::array<std::size_t, 2> DICE_RELEASE_CORNERS = {1, 2};
// Scale bowl_tip about its centre for the release curve: 1.0 is the rim, smaller is inward.
inline constexpr double DICE_RELEASE_CURVE_SCALE = 0.9;
// Random spread over the selected side's quarter-curve: 0 fixes its midpoint, 1 uses the whole section.
inline constexpr double DICE_RELEASE_CURVE_SPREAD_FRACTION = 1.0;
static_assert(DICE_RELEASE_CURVE_SCALE > 0.0 && DICE_RELEASE_CURVE_SCALE <= 1.0,
              "Dice release curve scale must be greater than zero and at most one.");
static_assert(DICE_RELEASE_CURVE_SPREAD_FRACTION >= 0.0 && DICE_RELEASE_CURVE_SPREAD_FRACTION <= 1.0,
              "Dice release curve spread must be between zero and one.");
static_assert(DICE_RELEASE_CORNERS[0] < 4 && DICE_RELEASE_CORNERS[1] < 4 &&
              ((DICE_RELEASE_CORNERS[0] + 1) % 4 == DICE_RELEASE_CORNERS[1] ||
               (DICE_RELEASE_CORNERS[1] + 1) % 4 == DICE_RELEASE_CORNERS[0]),
              "Dice release corners must form a bowl edge.");

// Set cylinder radii for world and attached pieces, preserving attachments, poses and heights.
void set_piece_collision_radius(planning_scene::PlanningScene& planning_scene, double radius_m);

// Bound the grasp-frame origin during transfer without containing the complete gripper.
moveit_msgs::msg::Constraints make_piece_transfer_constraints(const Eigen::Vector3d& pickup_grasp_position_m,
                                                             const Eigen::Vector3d& destination_grasp_position_m);

class Scene
{
public:
    explicit Scene(const rclcpp::Node::SharedPtr& node);
    void initialize();
    void update_bowl();
    void clear_pieces();
    void show_piece_transfer_workspace(const moveit_msgs::msg::Constraints& transfer_constraints);
    void clear_piece_transfer_workspace();
    // Private planning worlds never read another task's mutable execution scene.
    planning_scene::PlanningScenePtr environment_scene(const moveit::core::RobotModelConstPtr& robot_model) const;
    planning_scene::PlanningScenePtr dice_scene(const moveit::core::RobotModelConstPtr& robot_model,
                                                geometry_msgs::msg::Point& release_position_m,
                                                double release_curve_fraction = 0.5) const;
    void require_dice_geometry(const planning_scene::PlanningScene& planned_scene) const;
    // Build detected-piece geometry with collisions allowed; piece tasks enable their checks.
    planning_scene::PlanningScenePtr
    piece_scene(const moveit::core::RobotModelConstPtr& robot_model,
                const std::vector<msg::DetectedPiece>& piece_snapshots,
                const std::vector<geometry_msgs::msg::Pose>& observed_piece_poses,
                const planning_scene::PlanningSceneConstPtr& planning_scene_before_move = nullptr) const;
    void apply_task_scene(const moveit_msgs::msg::PlanningScene& task_scene_message);
    // Save permissions before applying a task's temporary collision changes.
    void apply_task_scene(const moveit_msgs::msg::PlanningScene& task_scene_message,
                          const moveit_msgs::msg::AllowedCollisionMatrix& collision_matrix_to_restore);
    // Temporarily ignore board objects and, optionally, the bowl during calibration.
    void allow_calibration_contact(bool include_bowl);
    // Restore saved permissions and full world and attached piece radii after temporary task changes.
    void restore_collisions();

private:
    void publish_environment_markers(const moveit_msgs::msg::Constraints* transfer_constraints = nullptr);

    rclcpp::Node::SharedPtr node_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr environment_marker_publisher_;
    rclcpp::Client<moveit_msgs::srv::GetPlanningScene>::SharedPtr planning_scene_client_;
    moveit::planning_interface::PlanningSceneInterface planning_scene_interface_;
    std::string bowl_yaml_path_;
    std::string cached_bowl_geometry_yaml_;
    std::set<std::string> known_piece_ids_;
    std::optional<std::string> attached_piece_id_;
    std::optional<moveit_msgs::msg::AllowedCollisionMatrix> collision_matrix_before_contact_;
};
}  // namespace ludo_player
