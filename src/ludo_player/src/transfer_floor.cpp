#include <ludo_player/transfer_floor.hpp>
#include <ludo_player/scene.hpp>

#include <algorithm>
#include <cmath>

namespace ludo_player
{
namespace
{
constexpr double FLOOR_CLEARANCE_M = 0.001;
constexpr double FLOOR_DEPTH_M = 0.05;
constexpr double FLOOR_SIDE_EXTENSION_M = 0.30; // Extra metres beyond each footprint edge.

Eigen::Vector3d closest_base_point(const Eigen::Isometry3d& piece_transform, const Eigen::Vector3d& target_position_m)
{
    const Eigen::Vector3d piece_base_position_m = piece_transform * Eigen::Vector3d(0.0, 0.0, -PIECE_CENTER_HEIGHT_M);
    const Eigen::Vector3d piece_axis_direction = piece_transform.linear().col(2);
    Eigen::Vector3d radial_direction = target_position_m - piece_base_position_m;
    radial_direction -= piece_axis_direction * radial_direction.dot(piece_axis_direction);
    if (radial_direction.norm() < 1e-9)
        radial_direction = piece_transform.linear().col(0);
    return piece_base_position_m + PIECE_COLLISION_RADIUS_M * radial_direction.normalized();
}

double cylinder_extent(const Eigen::Isometry3d& piece_transform, const Eigen::Vector3d& projection_direction)
{
    const double axis_alignment_cosine = projection_direction.dot(piece_transform.linear().col(2));
    return PIECE_CENTER_HEIGHT_M * std::abs(axis_alignment_cosine) +
           PIECE_COLLISION_RADIUS_M * std::sqrt(std::max(0.0, 1.0 - axis_alignment_cosine * axis_alignment_cosine));
}
}  // namespace

moveit_msgs::msg::CollisionObject make_transfer_floor(const Eigen::Isometry3d& pickup_piece_transform,
                                                      const Eigen::Isometry3d& destination_piece_transform)
{
    // Alternate projections onto the two base circles to find the facing rim points.
    Eigen::Vector3d destination_rim_point_m =
        destination_piece_transform * Eigen::Vector3d(0.0, 0.0, -PIECE_CENTER_HEIGHT_M);
    Eigen::Vector3d pickup_rim_point_m = closest_base_point(pickup_piece_transform, destination_rim_point_m);
    for (int iteration = 0; iteration < 32; ++iteration)
    {
        const Eigen::Vector3d next_destination_rim_point_m =
            closest_base_point(destination_piece_transform, pickup_rim_point_m);
        const Eigen::Vector3d next_pickup_rim_point_m =
            closest_base_point(pickup_piece_transform, next_destination_rim_point_m);
        const double projection_change_m = (next_pickup_rim_point_m - pickup_rim_point_m).norm() +
                                           (next_destination_rim_point_m - destination_rim_point_m).norm();
        pickup_rim_point_m = next_pickup_rim_point_m;
        destination_rim_point_m = next_destination_rim_point_m;
        if (projection_change_m < 1e-9)
            break;
    }

    Eigen::Vector3d forward_direction = destination_rim_point_m - pickup_rim_point_m;
    // Coincident or vertically aligned bases have no preferred horizontal heading.
    if (forward_direction.head<2>().norm() < 1e-6)
        forward_direction = Eigen::Vector3d::UnitX();
    forward_direction.normalize();
    const Eigen::Vector3d lateral_direction = Eigen::Vector3d::UnitZ().cross(forward_direction).normalized();
    const Eigen::Vector3d up_direction = forward_direction.cross(lateral_direction);
    const Eigen::Vector3d rim_midpoint_m = (pickup_rim_point_m + destination_rim_point_m) / 2;

    double floor_side_length_m = 1.5 * (destination_rim_point_m - pickup_rim_point_m).norm();
    double floor_top_projection_m = up_direction.dot(rim_midpoint_m);
    for (const auto* endpoint_piece_transform : {&pickup_piece_transform, &destination_piece_transform})
    {
        // Keep the slab clear of both complete endpoint cylinders, including tilt.
        floor_top_projection_m =
            std::min(floor_top_projection_m, up_direction.dot(endpoint_piece_transform->translation()) -
                                                 cylinder_extent(*endpoint_piece_transform, up_direction));
        for (const auto& direction : {forward_direction, lateral_direction})
            floor_side_length_m =
                std::max(floor_side_length_m,
                         2 * (std::abs(direction.dot(endpoint_piece_transform->translation() - rim_midpoint_m)) +
                              cylinder_extent(*endpoint_piece_transform, direction) + FLOOR_CLEARANCE_M));
    }
    floor_side_length_m += 2 * FLOOR_SIDE_EXTENSION_M;

    Eigen::Isometry3d floor_transform = Eigen::Isometry3d::Identity();
    floor_transform.linear().col(0) = forward_direction;
    floor_transform.linear().col(1) = lateral_direction;
    floor_transform.linear().col(2) = up_direction;
    floor_transform.translation() =
        rim_midpoint_m - up_direction * (up_direction.dot(rim_midpoint_m) - floor_top_projection_m + FLOOR_CLEARANCE_M +
                                         FLOOR_DEPTH_M / 2);
    const Eigen::Quaterniond floor_orientation(floor_transform.rotation());

    moveit_msgs::msg::CollisionObject floor_collision_object;
    floor_collision_object.id = TRANSFER_FLOOR_ID;
    floor_collision_object.header.frame_id = "world";
    floor_collision_object.operation = floor_collision_object.ADD;
    floor_collision_object.pose.position.x = floor_transform.translation().x();
    floor_collision_object.pose.position.y = floor_transform.translation().y();
    floor_collision_object.pose.position.z = floor_transform.translation().z();
    floor_collision_object.pose.orientation.x = floor_orientation.x();
    floor_collision_object.pose.orientation.y = floor_orientation.y();
    floor_collision_object.pose.orientation.z = floor_orientation.z();
    floor_collision_object.pose.orientation.w = floor_orientation.w();
    floor_collision_object.primitives.resize(1);
    floor_collision_object.primitives[0].type = shape_msgs::msg::SolidPrimitive::BOX;
    floor_collision_object.primitives[0].dimensions = {floor_side_length_m, floor_side_length_m, FLOOR_DEPTH_M};
    return floor_collision_object;
}
}  // namespace ludo_player
