#include <ludo_player/transfer_floor.hpp>
#include <ludo_player/scene.hpp>

#include <algorithm>
#include <cmath>

namespace ludo_player
{
namespace
{
constexpr double FLOOR_CLEARANCE = 0.001;
constexpr double FLOOR_DEPTH = 0.05;
constexpr double FLOOR_SIDE_EXTENSION = 0.30;  // Extra metres beyond each footprint edge.

Eigen::Vector3d closest_base_point(const Eigen::Isometry3d& piece, const Eigen::Vector3d& point)
{
    const Eigen::Vector3d base = piece * Eigen::Vector3d(0.0, 0.0, -PIECE_CENTER_HEIGHT);
    const Eigen::Vector3d axis = piece.linear().col(2);
    Eigen::Vector3d radial = point - base;
    radial -= axis * radial.dot(axis);
    if (radial.norm() < 1e-9)
        radial = piece.linear().col(0);
    return base + PIECE_COLLISION_RADIUS * radial.normalized();
}

double cylinder_extent(const Eigen::Isometry3d& piece, const Eigen::Vector3d& direction)
{
    const double cosine = direction.dot(piece.linear().col(2));
    return PIECE_CENTER_HEIGHT * std::abs(cosine) +
           PIECE_COLLISION_RADIUS * std::sqrt(std::max(0.0, 1.0 - cosine * cosine));
}
}  // namespace

moveit_msgs::msg::CollisionObject make_transfer_floor(const Eigen::Isometry3d& pickup,
                                                     const Eigen::Isometry3d& destination)
{
    // Alternate projections onto the two base circles to find the facing rim points.
    Eigen::Vector3d b = destination * Eigen::Vector3d(0.0, 0.0, -PIECE_CENTER_HEIGHT);
    Eigen::Vector3d a = closest_base_point(pickup, b);
    for (int iteration = 0; iteration < 32; ++iteration)
    {
        const Eigen::Vector3d next_b = closest_base_point(destination, a);
        const Eigen::Vector3d next_a = closest_base_point(pickup, next_b);
        const double change = (next_a - a).norm() + (next_b - b).norm();
        a = next_a;
        b = next_b;
        if (change < 1e-9)
            break;
    }

    Eigen::Vector3d forward = b - a;
    // Coincident or vertically aligned bases have no preferred horizontal heading.
    if (forward.head<2>().norm() < 1e-6)
        forward = Eigen::Vector3d::UnitX();
    forward.normalize();
    const Eigen::Vector3d lateral = Eigen::Vector3d::UnitZ().cross(forward).normalized();
    const Eigen::Vector3d up = forward.cross(lateral);
    const Eigen::Vector3d midpoint = (a + b) / 2;

    double size = 1.5 * (b - a).norm();
    double top = up.dot(midpoint);
    for (const auto* piece : {&pickup, &destination})
    {
        // Keep the slab clear of both complete endpoint cylinders, including tilt.
        top = std::min(top, up.dot(piece->translation()) - cylinder_extent(*piece, up));
        for (const auto& direction : {forward, lateral})
            size = std::max(size, 2 * (std::abs(direction.dot(piece->translation() - midpoint)) +
                                      cylinder_extent(*piece, direction) + FLOOR_CLEARANCE));
    }
    size += 2 * FLOOR_SIDE_EXTENSION;

    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear().col(0) = forward;
    pose.linear().col(1) = lateral;
    pose.linear().col(2) = up;
    pose.translation() = midpoint - up * (up.dot(midpoint) - top + FLOOR_CLEARANCE + FLOOR_DEPTH / 2);
    const Eigen::Quaterniond rotation(pose.rotation());

    moveit_msgs::msg::CollisionObject floor;
    floor.id = TRANSFER_FLOOR_ID;
    floor.header.frame_id = "world";
    floor.operation = floor.ADD;
    floor.pose.position.x = pose.translation().x();
    floor.pose.position.y = pose.translation().y();
    floor.pose.position.z = pose.translation().z();
    floor.pose.orientation.x = rotation.x();
    floor.pose.orientation.y = rotation.y();
    floor.pose.orientation.z = rotation.z();
    floor.pose.orientation.w = rotation.w();
    floor.primitives.resize(1);
    floor.primitives[0].type = shape_msgs::msg::SolidPrimitive::BOX;
    floor.primitives[0].dimensions = {size, size, FLOOR_DEPTH};
    return floor;
}
}  // namespace ludo_player
