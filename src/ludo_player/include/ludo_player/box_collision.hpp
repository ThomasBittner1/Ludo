#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include <geometry_msgs/msg/point.hpp>
#include <moveit_msgs/msg/collision_object.hpp>

namespace ludo_player
{
inline constexpr double BOX_OUTWARD_THICKNESS = 0.010;  // Metres beyond the saved outline.
inline constexpr double BOX_INWARD_THICKNESS = 0.004;   // Metres into the saved opening.
inline constexpr double BOX_FLOOR_DEPTH = 0.050;        // Metres below the saved base plane.
inline constexpr double BOX_TOP_CLEARANCE = 0.030;     // Vertical extension above the saved rim.
inline constexpr char BOX_EXTENSION_ID[] = "ludo_box_extension";
inline constexpr double BOX_TRANSFER_TOP_CLEARANCE = 0.150;  // Extension while carrying dice over the rim.
inline constexpr double BOX_TRANSFER_OUTWARD_THICKNESS = 0.020;  // Outer face offset beyond the saved outline.
inline constexpr double BOX_TRANSFER_INWARD_THICKNESS = -0.010;  // Negative shifts the inner face outward.

// Sample the same four cubic Bezier arcs used by the Dice circle preview.
// Rectangle corners are in world-frame metres, ordered top-left, top-right,
// bottom-right, bottom-left (robot +X is up, +Y is left).
std::vector<geometry_msgs::msg::Point> sample_box_circle(
    const std::array<geometry_msgs::msg::Point, 4>& corners);

// A solid prism over the sampled opening, used to constrain the held-dice point.
shape_msgs::msg::Mesh make_box_containment_mesh(
    const std::array<geometry_msgs::msg::Point, 4>& tip, double min_height, double max_height);

// Loft the sampled circles linearly from base to mid to tip. Both thicknesses
// extend in global XY, with closed wall ends and a vertical safety extension above
// the saved rim. A rectangular floor covers the box footprint; there is no lid.
moveit_msgs::msg::CollisionObject make_box_collision(
    const std::array<geometry_msgs::msg::Point, 4>& base,
    const std::array<geometry_msgs::msg::Point, 4>& mid,
    const std::array<geometry_msgs::msg::Point, 4>& tip,
    double top_clearance = BOX_TOP_CLEARANCE);

// Separate closed tall wall over the quarter-curve centered on the selected edge.
moveit_msgs::msg::CollisionObject make_box_extension_collision(
    const std::array<geometry_msgs::msg::Point, 4>& tip,
    std::array<std::size_t, 2> edge);
}  // namespace ludo_player
