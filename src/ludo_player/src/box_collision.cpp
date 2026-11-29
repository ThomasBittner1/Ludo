#include <ludo_player/box_collision.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include <shape_msgs/msg/mesh.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>

namespace ludo_player
{
namespace
{
using Corners = std::array<geometry_msgs::msg::Point, 4>;
using Ring = std::vector<geometry_msgs::msg::Point>;
constexpr double EPSILON = 1e-9;
constexpr double TURN_EPSILON = 1e-10;
constexpr std::size_t SAMPLES_PER_ARC = 32;
static_assert(BOX_OUTWARD_THICKNESS >= 0 && BOX_INWARD_THICKNESS >= 0 &&
              BOX_OUTWARD_THICKNESS + BOX_INWARD_THICKNESS > 0, "Box wall thickness must be positive.");
static_assert(BOX_TRANSFER_OUTWARD_THICKNESS + BOX_TRANSFER_INWARD_THICKNESS > 0,
              "Tall box wall thickness must be positive.");
static_assert(BOX_TRANSFER_TOP_CLEARANCE > BOX_TOP_CLEARANCE,
              "Tall box extension must rise above the default extension.");
static_assert(BOX_FLOOR_DEPTH > 0, "Box floor depth must be positive.");

template<class Points>
bool convex_clockwise(const Points& points)
{
    for (std::size_t index = 0; index < points.size(); ++index)
    {
        const auto& first = points[index];
        const auto& second = points[(index + 1) % points.size()];
        const auto& third = points[(index + 2) % points.size()];
        const double ux = second.x - first.x;
        const double uy = second.y - first.y;
        const double vx = third.x - second.x;
        const double vy = third.y - second.y;
        const double first_length = std::hypot(ux, uy);
        const double second_length = std::hypot(vx, vy);
        if (!std::isfinite(first_length) || !std::isfinite(second_length) ||
            first_length <= EPSILON || second_length <= EPSILON)
            return false;
        const double turn = (ux / first_length) * (vy / second_length) -
                            (uy / first_length) * (vx / second_length);
        if (!std::isfinite(turn) || turn >= -TURN_EPSILON)
            return false;
    }
    return true;
}

bool negative_between(double a, double b, double c, double tolerance)
{
    if (c >= -tolerance || a + b + c >= -tolerance)
        return false;
    if (a < 0.0)
    {
        const double fraction = -b / (2 * a);
        if (fraction > 0.0 && fraction < 1.0 &&
            (a * fraction + b) * fraction + c >= -tolerance)
            return false;
    }
    return true;
}

bool convex_between(const Ring& base, const Ring& tip)
{
    for (std::size_t index = 0; index < base.size(); ++index)
    {
        const auto second = (index + 1) % base.size();
        const auto third = (index + 2) % base.size();
        const double ux = base[second].x - base[index].x;
        const double uy = base[second].y - base[index].y;
        const double vx = base[third].x - base[second].x;
        const double vy = base[third].y - base[second].y;
        const double dux = tip[second].x - tip[index].x - ux;
        const double duy = tip[second].y - tip[index].y - uy;
        const double dvx = tip[third].x - tip[second].x - vx;
        const double dvy = tip[third].y - tip[second].y - vy;
        const double tolerance = TURN_EPSILON *
            std::max(std::hypot(ux, uy), std::hypot(ux + dux, uy + duy)) *
            std::max(std::hypot(vx, vy), std::hypot(vx + dvx, vy + dvy));
        // Every interpolated ring must remain strictly clockwise and convex.
        if (!negative_between(dux * dvy - duy * dvx,
                              dux * vy - duy * vx + ux * dvy - uy * dvx,
                              ux * vy - uy * vx, tolerance))
            return false;
    }
    return true;
}

bool nested_between(const Ring& inside_base, const Ring& inside_tip,
                    const Ring& outside_base, const Ring& outside_tip)
{
    for (std::size_t index = 0; index < outside_base.size(); ++index)
    {
        const auto next = (index + 1) % outside_base.size();
        const double ux = outside_base[next].x - outside_base[index].x;
        const double uy = outside_base[next].y - outside_base[index].y;
        const double dux = outside_tip[next].x - outside_tip[index].x - ux;
        const double duy = outside_tip[next].y - outside_tip[index].y - uy;
        const double tolerance = EPSILON *
            std::max(std::hypot(ux, uy), std::hypot(ux + dux, uy + duy));
        for (std::size_t vertex = 0; vertex < inside_base.size(); ++vertex)
        {
            const double vx = inside_base[vertex].x - outside_base[index].x;
            const double vy = inside_base[vertex].y - outside_base[index].y;
            const double dvx = inside_tip[vertex].x - outside_tip[index].x - vx;
            const double dvy = inside_tip[vertex].y - outside_tip[index].y - vy;
            // Inner vertices stay on the inside of every outer edge throughout the loft.
            if (!negative_between(dux * dvy - duy * dvx,
                                  dux * vy - duy * vx + ux * dvy - uy * dvx,
                                  ux * vy - uy * vx, tolerance))
                return false;
        }
    }
    return true;
}

void validate_corners(const Corners& points, const std::string& name)
{
    for (const auto& point : points)
    {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
            throw std::invalid_argument(name + " must contain finite XYZ coordinates in metres.");
        if (std::abs(point.z - points.front().z) > EPSILON)
            throw std::invalid_argument(name + " must lie on one horizontal plane.");
    }
    if (!convex_clockwise(points))
        throw std::invalid_argument(name + " must be convex and ordered top-left, top-right, bottom-right, bottom-left.");
}

Ring offset_ring(const Ring& ring, double distance)
{
    Ring result = ring;
    for (std::size_t index = 0; index < ring.size(); ++index)
    {
        const auto& previous = ring[(index + ring.size() - 1) % ring.size()];
        const auto& point = ring[index];
        const auto& next = ring[(index + 1) % ring.size()];
        const double previous_length = std::hypot(point.x - previous.x, point.y - previous.y);
        const double next_length = std::hypot(next.x - point.x, next.y - point.y);
        const double previous_x = -(point.y - previous.y) / previous_length;
        const double previous_y = (point.x - previous.x) / previous_length;
        const double next_x = -(next.y - point.y) / next_length;
        const double next_y = (next.x - point.x) / next_length;
        const double denominator = 1.0 + previous_x * next_x + previous_y * next_y;
        if (denominator <= EPSILON)
            throw std::invalid_argument("Box circle is too sharp to offset.");
        result[index].x += distance * (previous_x + next_x) / denominator;
        result[index].y += distance * (previous_y + next_y) / denominator;
    }
    if (!convex_clockwise(result))
        throw std::invalid_argument("Box wall thickness collapses a circle.");
    for (std::size_t index = 0; index < ring.size(); ++index)
    {
        const auto next = (index + 1) % ring.size();
        const double ux = ring[next].x - ring[index].x;
        const double uy = ring[next].y - ring[index].y;
        const double alignment = ((result[next].x - result[index].x) * ux +
                                  (result[next].y - result[index].y) * uy) / std::hypot(ux, uy);
        if (alignment <= EPSILON)
            throw std::invalid_argument("Box wall thickness is too large for the opening.");
    }
    return result;
}

shape_msgs::msg::Mesh tall_edge_wall(const Ring& inside, const Ring& outside,
                                    std::size_t edge, double extra_height)
{
    constexpr std::size_t count = SAMPLES_PER_ARC + 1;
    const auto start = (edge * SAMPLES_PER_ARC + inside.size() - SAMPLES_PER_ARC / 2) % inside.size();
    shape_msgs::msg::Mesh wall;
    wall.vertices.reserve(4 * count);
    for (const auto* ring : {&inside, &outside})
        for (std::size_t level = 0; level < 2; ++level)
            for (std::size_t sample = 0; sample < count; ++sample)
            {
                auto point = (*ring)[(start + sample) % ring->size()];
                point.z += level * extra_height;
                wall.vertices.push_back(point);
            }
    const auto vertex = [](std::size_t side, std::size_t level, std::size_t sample) {
        return static_cast<std::uint32_t>((side * 2 + level) * count + sample);
    };
    const auto triangle = [&wall](std::uint32_t first, std::uint32_t second, std::uint32_t third) {
        shape_msgs::msg::MeshTriangle face;
        face.vertex_indices = {first, second, third};
        wall.triangles.push_back(face);
    };
    wall.triangles.reserve(8 * SAMPLES_PER_ARC + 4);
    for (std::size_t sample = 0; sample + 1 < count; ++sample)
    {
        const auto next = sample + 1;
        triangle(vertex(0, 0, sample), vertex(0, 0, next), vertex(0, 1, next));
        triangle(vertex(0, 0, sample), vertex(0, 1, next), vertex(0, 1, sample));
        triangle(vertex(1, 0, sample), vertex(1, 1, next), vertex(1, 0, next));
        triangle(vertex(1, 0, sample), vertex(1, 1, sample), vertex(1, 1, next));
        triangle(vertex(0, 0, sample), vertex(1, 0, next), vertex(0, 0, next));
        triangle(vertex(0, 0, sample), vertex(1, 0, sample), vertex(1, 0, next));
        triangle(vertex(0, 1, sample), vertex(0, 1, next), vertex(1, 1, next));
        triangle(vertex(0, 1, sample), vertex(1, 1, next), vertex(1, 1, sample));
    }
    triangle(vertex(0, 0, 0), vertex(0, 1, 0), vertex(1, 1, 0));
    triangle(vertex(0, 0, 0), vertex(1, 1, 0), vertex(1, 0, 0));
    triangle(vertex(0, 0, count - 1), vertex(1, 0, count - 1), vertex(1, 1, count - 1));
    triangle(vertex(0, 0, count - 1), vertex(1, 1, count - 1), vertex(0, 1, count - 1));
    return wall;
}
}  // namespace

std::vector<geometry_msgs::msg::Point> sample_box_circle(const Corners& corners)
{
    validate_corners(corners, "Box circle rectangle");
    const double control_scale = 4 * (std::sqrt(2.0) - 1) / 3;
    Ring ring;
    ring.reserve(corners.size() * SAMPLES_PER_ARC);
    for (std::size_t index = 0; index < corners.size(); ++index)
    {
        const auto& first = corners[index];
        const auto& corner = corners[(index + 1) % corners.size()];
        const auto& next = corners[(index + 2) % corners.size()];
        const double start_x = (first.x + corner.x) / 2;
        const double start_y = (first.y + corner.y) / 2;
        const double end_x = (corner.x + next.x) / 2;
        const double end_y = (corner.y + next.y) / 2;
        const double first_x = start_x + control_scale * (corner.x - start_x);
        const double first_y = start_y + control_scale * (corner.y - start_y);
        const double second_x = end_x + control_scale * (corner.x - end_x);
        const double second_y = end_y + control_scale * (corner.y - end_y);
        for (std::size_t sample = 0; sample < SAMPLES_PER_ARC; ++sample)
        {
            const double t = static_cast<double>(sample) / SAMPLES_PER_ARC;
            const double u = 1 - t;
            geometry_msgs::msg::Point point;
            point.x = u * u * u * start_x + 3 * u * u * t * first_x +
                      3 * u * t * t * second_x + t * t * t * end_x;
            point.y = u * u * u * start_y + 3 * u * u * t * first_y +
                      3 * u * t * t * second_y + t * t * t * end_y;
            point.z = corners.front().z;
            ring.push_back(point);
        }
    }
    if (!convex_clockwise(ring))
        throw std::invalid_argument("Box circle must be convex and clockwise.");
    return ring;
}

shape_msgs::msg::Mesh make_box_containment_mesh(const Corners& tip,
                                               double min_height, double max_height)
{
    if (!std::isfinite(min_height) || !std::isfinite(max_height) || min_height >= max_height)
        throw std::invalid_argument("Box containment needs finite heights with minimum below maximum.");
    const auto ring = sample_box_circle(tip);
    const auto count = ring.size();
    shape_msgs::msg::Mesh mesh;
    mesh.vertices.reserve(2 * count);
    for (const double height : {min_height, max_height})
        for (auto point : ring)
        {
            point.z = height;
            mesh.vertices.push_back(point);
        }
    const auto triangle = [&mesh](std::size_t first, std::size_t second, std::size_t third) {
        shape_msgs::msg::MeshTriangle face;
        face.vertex_indices = {static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(second),
                               static_cast<std::uint32_t>(third)};
        mesh.triangles.push_back(face);
    };
    mesh.triangles.reserve(4 * count - 4);
    for (std::size_t index = 0; index < count; ++index)
    {
        const auto next = (index + 1) % count;
        triangle(index, count + index, count + next);
        triangle(index, count + next, next);
    }
    for (std::size_t index = 1; index + 1 < count; ++index)
    {
        triangle(0, index, index + 1);
        triangle(count, count + index + 1, count + index);
    }
    return mesh;
}

moveit_msgs::msg::CollisionObject make_box_collision(const Corners& base_points,
                                                     const Corners& mid_points,
                                                     const Corners& tip_points,
                                                     double top_clearance)
{
    if (!std::isfinite(top_clearance) || top_clearance <= 0.0)
        throw std::invalid_argument("Box top clearance must be a finite positive distance in metres.");
    validate_corners(base_points, "box_base");
    validate_corners(mid_points, "box_mid");
    validate_corners(tip_points, "box_tip");
    if (mid_points.front().z <= base_points.front().z + EPSILON ||
        tip_points.front().z <= mid_points.front().z + EPSILON)
        throw std::invalid_argument("Box heights must satisfy box_base < box_mid < box_tip.");
    auto raised_tip = tip_points;
    for (auto& point : raised_tip)
        point.z += top_clearance;
    constexpr std::size_t levels = 4;
    const std::array<Ring, levels> circles{
        sample_box_circle(base_points), sample_box_circle(mid_points),
        sample_box_circle(tip_points), sample_box_circle(raised_tip)};
    std::array<Ring, levels> inside;
    std::array<Ring, levels> outside;
    for (std::size_t level = 0; level < circles.size(); ++level)
    {
        inside[level] = offset_ring(circles[level], -BOX_INWARD_THICKNESS);
        outside[level] = offset_ring(circles[level], BOX_OUTWARD_THICKNESS);
        if (level > 0 && (!convex_between(circles[level - 1], circles[level]) ||
                          !convex_between(inside[level - 1], inside[level]) ||
                          !convex_between(outside[level - 1], outside[level]) ||
                          !nested_between(inside[level - 1], inside[level], outside[level - 1], outside[level])))
            throw std::invalid_argument("Box circle walls cross or collapse between saved heights.");
    }

    shape_msgs::msg::Mesh wall;
    const auto count = circles.front().size();
    wall.vertices.reserve(2 * circles.size() * count);
    for (const auto& ring : inside)
        wall.vertices.insert(wall.vertices.end(), ring.begin(), ring.end());
    for (const auto& ring : outside)
        wall.vertices.insert(wall.vertices.end(), ring.begin(), ring.end());
    const auto vertex = [count](std::size_t side, std::size_t level, std::size_t point) {
        return static_cast<std::uint32_t>((side * levels + level) * count + point);
    };
    const auto triangle = [&wall](std::uint32_t first, std::uint32_t second, std::uint32_t third) {
        shape_msgs::msg::MeshTriangle face;
        face.vertex_indices = {first, second, third};
        wall.triangles.push_back(face);
    };
    wall.triangles.reserve(4 * levels * count);
    for (std::size_t index = 0; index < count; ++index)
    {
        const auto next = (index + 1) % count;
        for (std::size_t level = 0; level + 1 < circles.size(); ++level)
        {
            // The clockwise inner wall faces the opening; the outer wall faces away.
            triangle(vertex(0, level, index), vertex(0, level, next), vertex(0, level + 1, next));
            triangle(vertex(0, level, index), vertex(0, level + 1, next), vertex(0, level + 1, index));
            triangle(vertex(1, level, index), vertex(1, level + 1, index), vertex(1, level + 1, next));
            triangle(vertex(1, level, index), vertex(1, level + 1, next), vertex(1, level, next));
        }
        // Close only the wall thickness at the base and rim, leaving the center open.
        triangle(vertex(0, 0, index), vertex(1, 0, next), vertex(0, 0, next));
        triangle(vertex(0, 0, index), vertex(1, 0, index), vertex(1, 0, next));
        triangle(vertex(0, levels - 1, index), vertex(0, levels - 1, next), vertex(1, levels - 1, next));
        triangle(vertex(0, levels - 1, index), vertex(1, levels - 1, next), vertex(1, levels - 1, index));
    }

    moveit_msgs::msg::CollisionObject object;
    object.id = "ludo_box";
    object.header.frame_id = "world";
    object.operation = object.ADD;
    object.pose.orientation.w = 1.0;
    object.meshes.push_back(std::move(wall));
    geometry_msgs::msg::Pose pose;
    pose.orientation.w = 1.0;
    object.mesh_poses.push_back(pose);

    double min_x = base_points.front().x;
    double max_x = min_x;
    double min_y = base_points.front().y;
    double max_y = min_y;
    for (const auto* corners : {&base_points, &mid_points, &tip_points})
        for (const auto& point : *corners)
        {
            min_x = std::min(min_x, point.x);
            max_x = std::max(max_x, point.x);
            min_y = std::min(min_y, point.y);
            max_y = std::max(max_y, point.y);
        }
    shape_msgs::msg::SolidPrimitive floor;
    floor.type = floor.BOX;
    floor.dimensions = {max_x - min_x + 2 * BOX_OUTWARD_THICKNESS,
                        max_y - min_y + 2 * BOX_OUTWARD_THICKNESS, BOX_FLOOR_DEPTH};
    object.primitives.push_back(floor);
    pose.position.x = (min_x + max_x) / 2;
    pose.position.y = (min_y + max_y) / 2;
    pose.position.z = base_points.front().z - BOX_FLOOR_DEPTH / 2;
    object.primitive_poses.push_back(pose);
    return object;
}

moveit_msgs::msg::CollisionObject make_box_extension_collision(const Corners& tip,
                                                               std::array<std::size_t, 2> edge)
{
    const auto first = edge[0];
    const auto second = edge[1];
    if (first >= 4 || second >= 4 || ((first + 1) % 4 != second && (second + 1) % 4 != first))
        throw std::invalid_argument("The tall box edge needs two adjacent corner indices from 0 through 3.");
    const auto start = (first + 1) % 4 == second ? first : second;
    auto ring = sample_box_circle(tip);
    for (auto& point : ring)
        point.z += BOX_TOP_CLEARANCE;
    moveit_msgs::msg::CollisionObject object;
    object.id = BOX_EXTENSION_ID;
    object.header.frame_id = "world";
    object.operation = object.ADD;
    object.pose.orientation.w = 1.0;
    object.meshes.push_back(tall_edge_wall(
        offset_ring(ring, -BOX_TRANSFER_INWARD_THICKNESS),
        offset_ring(ring, BOX_TRANSFER_OUTWARD_THICKNESS),
        start, BOX_TRANSFER_TOP_CLEARANCE - BOX_TOP_CLEARANCE));
    object.mesh_poses.resize(1);
    object.mesh_poses.front().orientation.w = 1.0;
    return object;
}
}  // namespace ludo_player
