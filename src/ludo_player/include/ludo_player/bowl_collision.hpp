#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include <geometry_msgs/msg/point.hpp>
#include <moveit_msgs/msg/collision_object.hpp>

namespace ludo_player
{
inline constexpr double BOWL_OUTWARD_THICKNESS = 0.010;  // Metres beyond the saved outline.
inline constexpr double BOWL_INWARD_THICKNESS = 0.004;   // Metres into the saved opening.
inline constexpr double BOWL_FLOOR_DEPTH = 0.050;        // Metres below the saved base plane.
inline constexpr double BOWL_TOP_CLEARANCE = 0.030;     // Vertical extension above the saved rim.
inline constexpr char TALL_BOWL_EXTENSION_ID[] = "ludo_bowl_extension";
inline constexpr double BOWL_TRANSFER_TOP_CLEARANCE = 0.150;  // Extension while carrying dice over the rim.
inline constexpr double BOWL_TRANSFER_OUTWARD_THICKNESS = 0.020;  // Outer face offset beyond the saved outline.
inline constexpr double BOWL_TRANSFER_INWARD_THICKNESS = -0.010;  // Negative shifts the inner face outward.

// Sample the same four cubic Bezier arcs used by the Dice circle preview.
// Circle control corners are in world-frame metres, ordered top-left, top-right,
// bottom-right, bottom-left (robot -X is up, -Y is left after the base remount).
std::vector<geometry_msgs::msg::Point> sample_bowl_circle(
    const std::array<geometry_msgs::msg::Point, 4>& corners);

// Loft the sampled circles linearly from base to mid to tip. Both thicknesses
// extend in global XY, with closed wall ends and a vertical safety extension above
// the saved rim. A rectangular floor covers the bowl footprint; there is no lid.
moveit_msgs::msg::CollisionObject make_bowl_collision(
    const std::array<geometry_msgs::msg::Point, 4>& base,
    const std::array<geometry_msgs::msg::Point, 4>& mid,
    const std::array<geometry_msgs::msg::Point, 4>& tip);

// Separate closed tall wall over the quarter-curve centered on the selected edge.
moveit_msgs::msg::CollisionObject make_tall_bowl_extension_collision(
    const std::array<geometry_msgs::msg::Point, 4>& tip,
    std::array<std::size_t, 2> edge);
}  // namespace ludo_player
