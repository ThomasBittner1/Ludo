#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include <Eigen/Geometry>

#include <ludo_player/msg/detected_piece.hpp>
#include <moveit_msgs/msg/constraints.hpp>
#include <moveit/planning_scene/planning_scene.hpp>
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
// Zero-based box corner labels shared by the release position and the tall guide.
inline constexpr std::array<std::size_t, 2> DICE_RELEASE_CORNERS = {1, 2};
static_assert(DICE_RELEASE_CORNERS[0] < 4 && DICE_RELEASE_CORNERS[1] < 4 &&
              ((DICE_RELEASE_CORNERS[0] + 1) % 4 == DICE_RELEASE_CORNERS[1] ||
               (DICE_RELEASE_CORNERS[1] + 1) % 4 == DICE_RELEASE_CORNERS[0]),
              "Dice release corners must form a box edge.");

class Scene
{
public:
    explicit Scene(const rclcpp::Node::SharedPtr& node);
    void initialize();
    void update_box();
    // The configured edge midpoint lies on the box_mid curve.
    geometry_msgs::msg::Point dice_release_position(double release_height) const;
    const moveit_msgs::msg::Constraints& dice_transfer_constraints() const;
    void clear_pieces();
    planning_scene::PlanningScenePtr snapshot(const moveit::core::RobotModelConstPtr& model) const;
    planning_scene::PlanningScenePtr piece_scene(
        const moveit::core::RobotModelConstPtr& model,
        const std::vector<msg::DetectedPiece>& detections,
        const std::vector<geometry_msgs::msg::Pose>& corrected_centers,
        const std::optional<Eigen::Isometry3d>& piece_transfer) const;
    void apply_task_scene(const moveit_msgs::msg::PlanningScene& update);
    std::size_t revision() const { return revision_; }
    bool held_piece() const { return attached_.has_value(); }
    void allow_contact(const std::vector<std::string>& link_names, bool all_pieces = false);
    void with_bowl_collisions_disabled(const std::vector<std::string>& robot_links,
                                      const std::function<void()>& operation);
    void with_long_bowl_extension(const std::function<void()>& operation);
    void restore_collisions();
    bool trajectory_is_collision_free(const robot_trajectory::RobotTrajectory& trajectory,
                                     const planning_scene::PlanningSceneConstPtr& scene,
                                     const moveit_msgs::msg::Constraints* constraints = nullptr) const;

private:
    void publish_environment();
    void set_collision_permissions(const std::vector<std::string>& object_ids,
                                   const std::vector<std::string>& link_names, bool allowed);

    rclcpp::Node::SharedPtr node_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_publisher_;
    rclcpp::Client<moveit_msgs::srv::GetPlanningScene>::SharedPtr scene_client_;
    moveit::planning_interface::PlanningSceneInterface interface_;
    std::string box_yaml_;
    std::string box_geometry_;
    std::optional<geometry_msgs::msg::Point> dice_release_position_;
    std::vector<geometry_msgs::msg::Point> box_tip_outline_;
    std::vector<geometry_msgs::msg::Point> box_extension_triangles_;
    moveit_msgs::msg::Constraints dice_transfer_constraints_;
    std::vector<moveit_msgs::msg::CollisionObject> pieces_;
    std::optional<moveit_msgs::msg::AttachedCollisionObject> attached_;
    std::optional<moveit_msgs::msg::AllowedCollisionMatrix> saved_collision_matrix_;
    std::size_t revision_ = 0;
};
}  // namespace ludo_player
