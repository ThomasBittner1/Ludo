#pragma once

#include <array>

#include <geometry_msgs/msg/point.hpp>
#include <moveit_msgs/msg/collision_object.hpp>

namespace ludo_player
{
inline constexpr double BOX_OUTWARD_THICKNESS = 0.010;  // Metres beyond the saved outline.
inline constexpr double BOX_INWARD_THICKNESS = 0.010;   // Metres into the saved opening.

// Inner corners in world-frame metres, ordered top-left, top-right, bottom-right,
// bottom-left (robot +X is up, +Y is left). Both thicknesses extend in global XY;
// the box has no floor or lid. Matching base/tip indices form each vertical edge.
moveit_msgs::msg::CollisionObject make_box_collision(
    const std::array<geometry_msgs::msg::Point, 4>& base,
    const std::array<geometry_msgs::msg::Point, 4>& tip);
}  // namespace ludo_player
