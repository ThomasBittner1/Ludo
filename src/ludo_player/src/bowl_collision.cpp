#include <ludo_player/bowl_collision.hpp>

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
static_assert(BOWL_OUTWARD_THICKNESS_M >= 0 && BOWL_INWARD_THICKNESS_M >= 0 &&
                  BOWL_OUTWARD_THICKNESS_M + BOWL_INWARD_THICKNESS_M > 0,
              "Bowl wall thickness must be positive.");
static_assert(BOWL_WALL_HEIGHT_OFFSET_M > 0, "Bowl wall height offset must be positive.");
static_assert(BOWL_TRANSFER_OUTWARD_THICKNESS_M + BOWL_TRANSFER_INWARD_THICKNESS_M > 0,
              "Tall bowl wall thickness must be positive.");
static_assert(BOWL_TRANSFER_TOP_CLEARANCE_M > BOWL_WALL_HEIGHT_OFFSET_M,
              "Tall bowl extension must rise above the bowl wall.");
static_assert(BOWL_FLOOR_DEPTH_M > 0, "Bowl floor depth must be positive.");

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

void validate_corners(const Corners& corner_positions_m, const std::string& geometry_name)
{
    for (const auto& point : corner_positions_m)
    {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
            throw std::invalid_argument(geometry_name + " must contain finite XYZ coordinates in metres.");
        if (std::abs(point.z - corner_positions_m.front().z) > EPSILON)
            throw std::invalid_argument(geometry_name + " must lie on one horizontal plane.");
    }
    if (!convex_clockwise(corner_positions_m))
        throw std::invalid_argument(geometry_name +
                                    " must be convex and ordered top-left, top-right, bottom-right, bottom-left.");
}

Ring offset_ring(const Ring& outline_points_m, double offset_distance_m)
{
    Ring offset_outline_m = outline_points_m;
    for (std::size_t index = 0; index < outline_points_m.size(); ++index)
    {
        const auto& previous_point_m =
            outline_points_m[(index + outline_points_m.size() - 1) % outline_points_m.size()];
        const auto& current_point_m = outline_points_m[index];
        const auto& next_point_m = outline_points_m[(index + 1) % outline_points_m.size()];
        const double previous_edge_length_m =
            std::hypot(current_point_m.x - previous_point_m.x, current_point_m.y - previous_point_m.y);
        const double next_edge_length_m =
            std::hypot(next_point_m.x - current_point_m.x, next_point_m.y - current_point_m.y);
        const double previous_normal_x = -(current_point_m.y - previous_point_m.y) / previous_edge_length_m;
        const double previous_normal_y = (current_point_m.x - previous_point_m.x) / previous_edge_length_m;
        const double next_normal_x = -(next_point_m.y - current_point_m.y) / next_edge_length_m;
        const double next_normal_y = (next_point_m.x - current_point_m.x) / next_edge_length_m;
        const double miter_denominator = 1.0 + previous_normal_x * next_normal_x + previous_normal_y * next_normal_y;
        if (miter_denominator <= EPSILON)
            throw std::invalid_argument("Bowl circle is too sharp to offset.");
        offset_outline_m[index].x += offset_distance_m * (previous_normal_x + next_normal_x) / miter_denominator;
        offset_outline_m[index].y += offset_distance_m * (previous_normal_y + next_normal_y) / miter_denominator;
    }
    if (!convex_clockwise(offset_outline_m))
        throw std::invalid_argument("Bowl wall thickness collapses a circle.");
    for (std::size_t index = 0; index < outline_points_m.size(); ++index)
    {
        const auto next_point_index = (index + 1) % outline_points_m.size();
        const double edge_x_m = outline_points_m[next_point_index].x - outline_points_m[index].x;
        const double edge_y_m = outline_points_m[next_point_index].y - outline_points_m[index].y;
        const double offset_edge_projection_m =
            ((offset_outline_m[next_point_index].x - offset_outline_m[index].x) * edge_x_m +
             (offset_outline_m[next_point_index].y - offset_outline_m[index].y) * edge_y_m) /
            std::hypot(edge_x_m, edge_y_m);
        if (offset_edge_projection_m <= EPSILON)
            throw std::invalid_argument("Bowl wall thickness is too large for the opening.");
    }
    return offset_outline_m;
}

shape_msgs::msg::Mesh tall_edge_wall(const Ring& inner_outline_m, const Ring& outer_outline_m, std::size_t edge_index,
                                     double extra_height_m)
{
    constexpr std::size_t arc_vertex_count = SAMPLES_PER_ARC + 1;
    const auto first_arc_point_index =
        (edge_index * SAMPLES_PER_ARC + inner_outline_m.size() - SAMPLES_PER_ARC / 2) % inner_outline_m.size();
    shape_msgs::msg::Mesh wall_mesh;
    wall_mesh.vertices.reserve(4 * arc_vertex_count);
    for (const auto* ring : {&inner_outline_m, &outer_outline_m})
        for (std::size_t level = 0; level < 2; ++level)
            for (std::size_t sample = 0; sample < arc_vertex_count; ++sample)
            {
                auto point = (*ring)[(first_arc_point_index + sample) % ring->size()];
                point.z += level * extra_height_m;
                wall_mesh.vertices.push_back(point);
            }
    const auto vertex_index = [](std::size_t side, std::size_t level, std::size_t sample)
    {
        return static_cast<std::uint32_t>((side * 2 + level) * arc_vertex_count + sample);
    };
    const auto append_triangle = [&wall_mesh](std::uint32_t first, std::uint32_t second, std::uint32_t third)
    {
        shape_msgs::msg::MeshTriangle mesh_triangle;
        mesh_triangle.vertex_indices = {first, second, third};
        wall_mesh.triangles.push_back(mesh_triangle);
    };
    wall_mesh.triangles.reserve(8 * SAMPLES_PER_ARC + 4);
    for (std::size_t sample = 0; sample + 1 < arc_vertex_count; ++sample)
    {
        const auto next_sample_index = sample + 1;
        append_triangle(vertex_index(0, 0, sample), vertex_index(0, 0, next_sample_index),
                        vertex_index(0, 1, next_sample_index));
        append_triangle(vertex_index(0, 0, sample), vertex_index(0, 1, next_sample_index), vertex_index(0, 1, sample));
        append_triangle(vertex_index(1, 0, sample), vertex_index(1, 1, next_sample_index),
                        vertex_index(1, 0, next_sample_index));
        append_triangle(vertex_index(1, 0, sample), vertex_index(1, 1, sample), vertex_index(1, 1, next_sample_index));
        append_triangle(vertex_index(0, 0, sample), vertex_index(1, 0, next_sample_index),
                        vertex_index(0, 0, next_sample_index));
        append_triangle(vertex_index(0, 0, sample), vertex_index(1, 0, sample), vertex_index(1, 0, next_sample_index));
        append_triangle(vertex_index(0, 1, sample), vertex_index(0, 1, next_sample_index),
                        vertex_index(1, 1, next_sample_index));
        append_triangle(vertex_index(0, 1, sample), vertex_index(1, 1, next_sample_index), vertex_index(1, 1, sample));
    }
    append_triangle(vertex_index(0, 0, 0), vertex_index(0, 1, 0), vertex_index(1, 1, 0));
    append_triangle(vertex_index(0, 0, 0), vertex_index(1, 1, 0), vertex_index(1, 0, 0));
    append_triangle(vertex_index(0, 0, arc_vertex_count - 1), vertex_index(1, 0, arc_vertex_count - 1),
                    vertex_index(1, 1, arc_vertex_count - 1));
    append_triangle(vertex_index(0, 0, arc_vertex_count - 1), vertex_index(1, 1, arc_vertex_count - 1),
                    vertex_index(0, 1, arc_vertex_count - 1));
    return wall_mesh;
}
}  // namespace

geometry_msgs::msg::Point bowl_circle_point(const Corners& corner_positions_m,
                                            std::size_t arc_index, double arc_fraction)
{
    if (arc_index >= corner_positions_m.size() || !std::isfinite(arc_fraction) || arc_fraction < 0.0 || arc_fraction > 1.0)
        throw std::invalid_argument("Bowl circle needs an arc index from 0 to 3 and a finite fraction from 0 to 1.");
    validate_corners(corner_positions_m, "Bowl circle corners");
    const double control_scale = 4 * (std::sqrt(2.0) - 1) / 3;
    const auto& first_corner_m = corner_positions_m[arc_index];
    const auto& control_corner_m = corner_positions_m[(arc_index + 1) % corner_positions_m.size()];
    const auto& next_corner_m = corner_positions_m[(arc_index + 2) % corner_positions_m.size()];
    const double arc_start_x_m = (first_corner_m.x + control_corner_m.x) / 2;
    const double arc_start_y_m = (first_corner_m.y + control_corner_m.y) / 2;
    const double arc_end_x_m = (control_corner_m.x + next_corner_m.x) / 2;
    const double arc_end_y_m = (control_corner_m.y + next_corner_m.y) / 2;
    const double first_control_x_m = arc_start_x_m + control_scale * (control_corner_m.x - arc_start_x_m);
    const double first_control_y_m = arc_start_y_m + control_scale * (control_corner_m.y - arc_start_y_m);
    const double second_control_x_m = arc_end_x_m + control_scale * (control_corner_m.x - arc_end_x_m);
    const double second_control_y_m = arc_end_y_m + control_scale * (control_corner_m.y - arc_end_y_m);
    const double remaining_arc_fraction = 1 - arc_fraction;
    geometry_msgs::msg::Point outline_point_m;
    outline_point_m.x =
        remaining_arc_fraction * remaining_arc_fraction * remaining_arc_fraction * arc_start_x_m +
        3 * remaining_arc_fraction * remaining_arc_fraction * arc_fraction * first_control_x_m +
        3 * remaining_arc_fraction * arc_fraction * arc_fraction * second_control_x_m +
        arc_fraction * arc_fraction * arc_fraction * arc_end_x_m;
    outline_point_m.y =
        remaining_arc_fraction * remaining_arc_fraction * remaining_arc_fraction * arc_start_y_m +
        3 * remaining_arc_fraction * remaining_arc_fraction * arc_fraction * first_control_y_m +
        3 * remaining_arc_fraction * arc_fraction * arc_fraction * second_control_y_m +
        arc_fraction * arc_fraction * arc_fraction * arc_end_y_m;
    outline_point_m.z = corner_positions_m.front().z;
    return outline_point_m;
}

std::vector<geometry_msgs::msg::Point> sample_bowl_circle(const Corners& corner_positions_m)
{
    Ring outline_points_m;
    outline_points_m.reserve(corner_positions_m.size() * SAMPLES_PER_ARC);
    for (std::size_t index = 0; index < corner_positions_m.size(); ++index)
        for (std::size_t sample = 0; sample < SAMPLES_PER_ARC; ++sample)
            outline_points_m.push_back(bowl_circle_point(corner_positions_m, index,
                                                         static_cast<double>(sample) / SAMPLES_PER_ARC));
    if (!convex_clockwise(outline_points_m))
        throw std::invalid_argument("Bowl circle must be convex and clockwise.");
    return outline_points_m;
}

moveit_msgs::msg::CollisionObject make_bowl_collision(const Corners& rim_corner_positions_m)
{
    validate_corners(rim_corner_positions_m, "bowl_tip");
    if (rim_corner_positions_m.front().z <= EPSILON)
        throw std::invalid_argument("bowl_tip must lie above ground (world Z=0).");
    auto ground_corner_positions_m = rim_corner_positions_m;
    for (auto& point : ground_corner_positions_m)
        point.z = 0.0;
    auto wall_top_corner_positions_m = rim_corner_positions_m;
    for (auto& point : wall_top_corner_positions_m)
        point.z += BOWL_WALL_HEIGHT_OFFSET_M;
    constexpr std::size_t ring_level_count = 2;
    const std::array<Ring, ring_level_count> outline_rings_m{sample_bowl_circle(ground_corner_positions_m),
                                                             sample_bowl_circle(wall_top_corner_positions_m)};
    std::array<Ring, ring_level_count> inner_rings_m;
    std::array<Ring, ring_level_count> outer_rings_m;
    for (std::size_t level = 0; level < outline_rings_m.size(); ++level)
    {
        inner_rings_m[level] = offset_ring(outline_rings_m[level], -BOWL_INWARD_THICKNESS_M);
        outer_rings_m[level] = offset_ring(outline_rings_m[level], BOWL_OUTWARD_THICKNESS_M);
    }

    shape_msgs::msg::Mesh wall_mesh;
    const auto vertices_per_ring = outline_rings_m.front().size();
    wall_mesh.vertices.reserve(2 * outline_rings_m.size() * vertices_per_ring);
    for (const auto& ring : inner_rings_m)
        wall_mesh.vertices.insert(wall_mesh.vertices.end(), ring.begin(), ring.end());
    for (const auto& ring : outer_rings_m)
        wall_mesh.vertices.insert(wall_mesh.vertices.end(), ring.begin(), ring.end());
    const auto vertex_index = [vertices_per_ring](std::size_t side, std::size_t level, std::size_t point)
    {
        return static_cast<std::uint32_t>((side * ring_level_count + level) * vertices_per_ring + point);
    };
    const auto append_triangle = [&wall_mesh](std::uint32_t first, std::uint32_t second, std::uint32_t third)
    {
        shape_msgs::msg::MeshTriangle mesh_triangle;
        mesh_triangle.vertex_indices = {first, second, third};
        wall_mesh.triangles.push_back(mesh_triangle);
    };
    wall_mesh.triangles.reserve(4 * ring_level_count * vertices_per_ring);
    for (std::size_t index = 0; index < vertices_per_ring; ++index)
    {
        const auto next_vertex_index = (index + 1) % vertices_per_ring;
        for (std::size_t level = 0; level + 1 < outline_rings_m.size(); ++level)
        {
            // The clockwise inner wall faces the opening; the outer wall faces away.
            append_triangle(vertex_index(0, level, index), vertex_index(0, level, next_vertex_index),
                            vertex_index(0, level + 1, next_vertex_index));
            append_triangle(vertex_index(0, level, index), vertex_index(0, level + 1, next_vertex_index),
                            vertex_index(0, level + 1, index));
            append_triangle(vertex_index(1, level, index), vertex_index(1, level + 1, index),
                            vertex_index(1, level + 1, next_vertex_index));
            append_triangle(vertex_index(1, level, index), vertex_index(1, level + 1, next_vertex_index),
                            vertex_index(1, level, next_vertex_index));
        }
        // Close only the wall thickness at the base and rim, leaving the center open.
        append_triangle(vertex_index(0, 0, index), vertex_index(1, 0, next_vertex_index),
                        vertex_index(0, 0, next_vertex_index));
        append_triangle(vertex_index(0, 0, index), vertex_index(1, 0, index), vertex_index(1, 0, next_vertex_index));
        append_triangle(vertex_index(0, ring_level_count - 1, index),
                        vertex_index(0, ring_level_count - 1, next_vertex_index),
                        vertex_index(1, ring_level_count - 1, next_vertex_index));
        append_triangle(vertex_index(0, ring_level_count - 1, index),
                        vertex_index(1, ring_level_count - 1, next_vertex_index),
                        vertex_index(1, ring_level_count - 1, index));
    }

    moveit_msgs::msg::CollisionObject bowl_collision_object;
    bowl_collision_object.id = "ludo_bowl";
    bowl_collision_object.header.frame_id = "world";
    bowl_collision_object.operation = bowl_collision_object.ADD;
    bowl_collision_object.pose.orientation.w = 1.0;
    bowl_collision_object.meshes.push_back(std::move(wall_mesh));
    geometry_msgs::msg::Pose primitive_pose;
    primitive_pose.orientation.w = 1.0;
    bowl_collision_object.mesh_poses.push_back(primitive_pose);

    double min_x_m = rim_corner_positions_m.front().x;
    double max_x_m = min_x_m;
    double min_y_m = rim_corner_positions_m.front().y;
    double max_y_m = min_y_m;
    for (const auto& point : rim_corner_positions_m)
    {
        min_x_m = std::min(min_x_m, point.x);
        max_x_m = std::max(max_x_m, point.x);
        min_y_m = std::min(min_y_m, point.y);
        max_y_m = std::max(max_y_m, point.y);
    }
    shape_msgs::msg::SolidPrimitive floor_primitive;
    floor_primitive.type = floor_primitive.BOX;
    floor_primitive.dimensions = {max_x_m - min_x_m + 2 * BOWL_OUTWARD_THICKNESS_M,
                                  max_y_m - min_y_m + 2 * BOWL_OUTWARD_THICKNESS_M, BOWL_FLOOR_DEPTH_M};
    bowl_collision_object.primitives.push_back(floor_primitive);
    primitive_pose.position.x = (min_x_m + max_x_m) / 2;
    primitive_pose.position.y = (min_y_m + max_y_m) / 2;
    primitive_pose.position.z = -BOWL_FLOOR_DEPTH_M / 2;
    bowl_collision_object.primitive_poses.push_back(primitive_pose);
    return bowl_collision_object;
}

moveit_msgs::msg::CollisionObject make_tall_bowl_extension_collision(const Corners& rim_corner_positions_m,
                                                                     std::array<std::size_t, 2> edge_corner_indices)
{
    const auto first_corner_index = edge_corner_indices[0];
    const auto second_corner_index = edge_corner_indices[1];
    if (first_corner_index >= 4 || second_corner_index >= 4 ||
        ((first_corner_index + 1) % 4 != second_corner_index && (second_corner_index + 1) % 4 != first_corner_index))
        throw std::invalid_argument("The tall bowl edge needs two adjacent corner indices from 0 through 3.");
    const auto first_edge_corner_index =
        (first_corner_index + 1) % 4 == second_corner_index ? first_corner_index : second_corner_index;
    auto extension_outline_m = sample_bowl_circle(rim_corner_positions_m);
    for (auto& point : extension_outline_m)
        point.z += BOWL_WALL_HEIGHT_OFFSET_M;
    moveit_msgs::msg::CollisionObject extension_collision_object;
    extension_collision_object.id = TALL_BOWL_EXTENSION_ID;
    extension_collision_object.header.frame_id = "world";
    extension_collision_object.operation = extension_collision_object.ADD;
    extension_collision_object.pose.orientation.w = 1.0;
    extension_collision_object.meshes.push_back(
        tall_edge_wall(offset_ring(extension_outline_m, -BOWL_TRANSFER_INWARD_THICKNESS_M),
                       offset_ring(extension_outline_m, BOWL_TRANSFER_OUTWARD_THICKNESS_M), first_edge_corner_index,
                       BOWL_TRANSFER_TOP_CLEARANCE_M - BOWL_WALL_HEIGHT_OFFSET_M));
    extension_collision_object.mesh_poses.resize(1);
    extension_collision_object.mesh_poses.front().orientation.w = 1.0;
    return extension_collision_object;
}
}  // namespace ludo_player
