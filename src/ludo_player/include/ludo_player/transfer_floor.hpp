#pragma once

#include <Eigen/Geometry>
#include <moveit_msgs/msg/collision_object.hpp>

namespace ludo_player
{
inline constexpr char TRANSFER_FLOOR_ID[] = "ludo_transfer_floor";

// Piece-center poses at the floor's start (pickup or lifted) and release, including calibration and rotation.
// Orient the floor along their base centers, then lower it to clear both piece cylinders.
moveit_msgs::msg::CollisionObject make_transfer_floor(const Eigen::Isometry3d& start_piece_transform,
                                                      const Eigen::Isometry3d& destination_piece_transform);
}  // namespace ludo_player
