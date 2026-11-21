#include <ludo_player/box_collision.hpp>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <shape_msgs/msg/mesh.hpp>

namespace ludo_player
{
namespace
{
using Corners = std::array<geometry_msgs::msg::Point, 4>;
constexpr double EPSILON = 1e-9;
static_assert(BOX_OUTWARD_THICKNESS >= 0 && BOX_INWARD_THICKNESS >= 0 &&
              BOX_OUTWARD_THICKNESS + BOX_INWARD_THICKNESS > 0, "Box wall thickness must be positive.");

bool convex_clockwise(const Corners& points)
{
    for (std::size_t index = 0; index < points.size(); ++index)
    {
        const auto& first = points[index];
        const auto& second = points[(index + 1) % points.size()];
        const auto& third = points[(index + 2) % points.size()];
        const double cross = (second.x - first.x) * (third.y - second.y) -
                             (second.y - first.y) * (third.x - second.x);
        if (!std::isfinite(cross) || cross >= -EPSILON)
            return false;
    }
    return true;
}

bool convex_between(const Corners& base, const Corners& tip)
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
        // Clockwise corner areas must stay negative; check the interior maximum.
        const double a = dux * dvy - duy * dvx;
        const double b = dux * vy - duy * vx + ux * dvy - uy * dvx;
        const double c = ux * vy - uy * vx;
        if (a < 0.0)
        {
            const double height = -b / (2 * a);
            if (height > 0.0 && height < 1.0 && (a * height + b) * height + c >= -EPSILON)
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

Corners offset_corners(const Corners& inside, double distance)
{
    Corners outside = inside;
    for (std::size_t index = 0; index < inside.size(); ++index)
    {
        const auto& previous = inside[(index + inside.size() - 1) % inside.size()];
        const auto& point = inside[index];
        const auto& next = inside[(index + 1) % inside.size()];
        const double previous_length = std::hypot(point.x - previous.x, point.y - previous.y);
        const double next_length = std::hypot(next.x - point.x, next.y - point.y);
        const double previous_x = -(point.y - previous.y) / previous_length;
        const double previous_y = (point.x - previous.x) / previous_length;
        const double next_x = -(next.y - point.y) / next_length;
        const double next_y = (next.x - point.x) / next_length;
        const double denominator = 1.0 + previous_x * next_x + previous_y * next_y;
        if (denominator <= EPSILON)
            throw std::invalid_argument("Box wall corner is too sharp to offset.");
        outside[index].x += distance * (previous_x + next_x) / denominator;
        outside[index].y += distance * (previous_y + next_y) / denominator;
    }
    if (!convex_clockwise(outside))
        throw std::invalid_argument("Box wall thickness collapses the outline.");
    for (std::size_t index = 0; index < inside.size(); ++index)
    {
        const auto next = (index + 1) % inside.size();
        const double alignment = (inside[next].x - inside[index].x) * (outside[next].x - outside[index].x) +
                                 (inside[next].y - inside[index].y) * (outside[next].y - outside[index].y);
        if (alignment <= EPSILON)
            throw std::invalid_argument("Box wall thickness is too large for the opening.");
    }
    return outside;
}
}  // namespace

moveit_msgs::msg::CollisionObject make_box_collision(const Corners& base_points, const Corners& tip_points)
{
    const auto& base = base_points;
    const auto& tip = tip_points;
    validate_corners(base, "box_base");
    validate_corners(tip, "box_tip");
    if (tip.front().z <= base.front().z + EPSILON)
        throw std::invalid_argument("box_tip must be above box_base.");
    if (!convex_between(base, tip))
        throw std::invalid_argument("The box's inner wall corners cross between base and tip.");
    const auto inside_base = offset_corners(base, -BOX_INWARD_THICKNESS);
    const auto inside_tip = offset_corners(tip, -BOX_INWARD_THICKNESS);
    if (!convex_between(inside_base, inside_tip))
        throw std::invalid_argument("The box's inward wall corners cross between base and tip.");
    const auto outside_base = offset_corners(base, BOX_OUTWARD_THICKNESS);
    const auto outside_tip = offset_corners(tip, BOX_OUTWARD_THICKNESS);
    if (!convex_between(outside_base, outside_tip))
        throw std::invalid_argument("The box's outer wall corners cross between base and tip.");

    moveit_msgs::msg::CollisionObject object;
    object.id = "ludo_box";
    object.header.frame_id = "world";
    object.operation = object.ADD;
    object.pose.orientation.w = 1.0;
    // Each wall is closed; the box's interior, floor and opening remain empty.
    constexpr std::array<std::array<std::uint32_t, 3>, 12> faces{{
        {{0, 1, 2}}, {{0, 2, 3}},  // Bottom.
        {{4, 7, 6}}, {{4, 6, 5}},  // Top rim.
        {{0, 4, 5}}, {{0, 5, 1}},  // Inner face.
        {{3, 2, 6}}, {{3, 6, 7}},  // Outer face.
        {{0, 3, 7}}, {{0, 7, 4}},  // First corner.
        {{1, 5, 6}}, {{1, 6, 2}},  // Second corner.
    }};
    for (std::size_t index = 0; index < base.size(); ++index)
    {
        const auto next = (index + 1) % base.size();
        shape_msgs::msg::Mesh wall;
        wall.vertices = {inside_base[index], inside_base[next], outside_base[next], outside_base[index],
                         inside_tip[index], inside_tip[next], outside_tip[next], outside_tip[index]};
        for (const auto& vertices : faces)
        {
            shape_msgs::msg::MeshTriangle triangle;
            triangle.vertex_indices = {vertices[0], vertices[2], vertices[1]};
            wall.triangles.push_back(triangle);
        }
        object.meshes.push_back(wall);
        geometry_msgs::msg::Pose pose;
        pose.orientation.w = 1.0;
        object.mesh_poses.push_back(pose);
    }
    return object;
}
}  // namespace ludo_player
