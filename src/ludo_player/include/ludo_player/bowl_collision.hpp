#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include <geometry_msgs/msg/point.hpp>
#include <moveit_msgs/msg/collision_object.hpp>

namespace ludo_player
{
inline constexpr double BOWL_OUTWARD_THICKNESS_M = 0.010; // Metres beyond the saved outline.
inline constexpr double BOWL_INWARD_THICKNESS_M = 0.004;  // Metres into the saved opening.
inline constexpr double BOWL_FLOOR_DEPTH_M = 0.050;       // Metres below ground (world Z=0).
inline constexpr double BOWL_WALL_HEIGHT_OFFSET_M = 0.025; // Bowl walls end this far above the saved rim.
inline constexpr char TALL_BOWL_EXTENSION_ID[] = "ludo_bowl_extension";
inline constexpr double BOWL_TRANSFER_TOP_CLEARANCE_M = 0.150;     // Extension while carrying dice over the rim.
inline constexpr double BOWL_TRANSFER_OUTWARD_THICKNESS_M = 0.020; // Outer face offset beyond the saved outline.
inline constexpr double BOWL_TRANSFER_INWARD_THICKNESS_M = -0.010; // Negative shifts the inner face outward.

// Sample the same four cubic Bezier arcs used by the Dice circle preview.
// Circle control corners are in world-frame metres, ordered top-left, top-right,
// bottom-right, bottom-left (robot -X is up, -Y is left after the base remount).
// Arc i runs from midpoint(i, i+1) to midpoint(i+1, i+2), with fraction in [0, 1].
geometry_msgs::msg::Point
bowl_circle_point(const std::array<geometry_msgs::msg::Point, 4>& corner_positions_m,
                   std::size_t arc_index, double arc_fraction);

std::vector<geometry_msgs::msg::Point>
sample_bowl_circle(const std::array<geometry_msgs::msg::Point, 4>& corner_positions_m);

// Extrude the sampled tip outline vertically from ground (world Z=0) to the
// wall top above the saved rim. Both thicknesses extend in global XY.
// A rectangular floor covers the footprint below ground; there is no lid.
moveit_msgs::msg::CollisionObject
make_bowl_collision(const std::array<geometry_msgs::msg::Point, 4>& rim_corner_positions_m);

// Separate closed tall wall over the quarter-curve centered on the selected edge.
moveit_msgs::msg::CollisionObject
make_tall_bowl_extension_collision(const std::array<geometry_msgs::msg::Point, 4>& rim_corner_positions_m,
                                   std::array<std::size_t, 2> edge_corner_indices);
}  // namespace ludo_player
