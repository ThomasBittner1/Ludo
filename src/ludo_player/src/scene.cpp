#include <ludo_player/scene.hpp>
#include <ludo_player/bowl_collision.hpp>
#include <ludo_player/transfer_floor.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <future>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <Eigen/Geometry>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <moveit/collision_detection/collision_matrix.hpp>
#include <moveit/planning_scene/planning_scene.hpp>
#include <yaml-cpp/yaml.h>

namespace ludo_player
{
namespace
{
constexpr double CEILING_HEIGHT_M = 0.4255;
constexpr double CEILING_SIZE_M = 1.0;
constexpr double CEILING_THICKNESS_M = 0.2;
// The board is on -Y after rotating the mounted robot base by 180 degrees.
constexpr double CEILING_MAX_Y_M = -0.01425;
// The far board edge includes the same -12 mm Y offset as board_helpers.py.
constexpr double BOARD_FAR_EDGE_Y_M = -0.31475;
constexpr double BOARD_SIDE_WALL_WIDTH_M = 0.28;
constexpr double BOARD_SIDE_WALL_THICKNESS_M = 0.02;
constexpr double BOARD_SIDE_WALL_HEIGHT_M = 0.38;
constexpr double BOARD_SIDE_WALL_GAP_M = 0.02;
constexpr double PIECE_COLLISION_EXTRA_HEIGHT_M = 0.005;
// Separate the colored overlay from the collision surface to prevent flickering.
constexpr double SHORT_EXTENSION_VISUAL_OFFSET_M = 0.0001;

void configure_environment_collisions(collision_detection::AllowedCollisionMatrix& collision_matrix)
{
    // Every task scene must retain the same baseline as startup, including
    // permissions for bowl objects that may be added after a piece task ends.
    collision_matrix.setEntry("link1", true);
    collision_matrix.setDefaultEntry("link1", true);
    collision_matrix.setDefaultEntry("ludo_bowl", false);
    collision_matrix.setEntry("ludo_bowl", std::vector<std::string>{"link1", "link2", "link3"}, true);
    collision_matrix.setEntry("ludo_bowl",
                              std::vector<std::string>{"link4", "link5", "gripper_left_link", "gripper_right_link",
                                                       "gripper_left_pad", "gripper_right_pad"},
                              false);
    collision_matrix.setEntry(TALL_BOWL_EXTENSION_ID, true);
    collision_matrix.setDefaultEntry(TALL_BOWL_EXTENSION_ID, true);
    // Board walls are visual guides; transfer constrains only the grasp-frame origin.
    collision_matrix.setEntry(BOARD_SIDE_WALL_ID, true);
    collision_matrix.setDefaultEntry(BOARD_SIDE_WALL_ID, true);
}

std::vector<geometry_msgs::msg::Point>
short_extension_marker_points(const moveit_msgs::msg::CollisionObject& bowl_collision_object, double rim_height_m)
{
    std::vector<geometry_msgs::msg::Point> marker_vertices_m;
    for (const auto& mesh : bowl_collision_object.meshes)
        for (const auto& triangle : mesh.triangles)
        {
            const auto& triangle_vertex_indices = triangle.vertex_indices;
            if (!std::all_of(triangle_vertex_indices.begin(), triangle_vertex_indices.end(),
                             [&](auto index) { return mesh.vertices[index].z >= rim_height_m - 1e-9; }))
                continue;
            const auto vertex = [&](auto index)
            {
                const auto& marker_vertex_m = mesh.vertices[index];
                return Eigen::Vector3d(marker_vertex_m.x, marker_vertex_m.y, marker_vertex_m.z);
            };
            const Eigen::Vector3d triangle_normal =
                (vertex(triangle_vertex_indices[1]) - vertex(triangle_vertex_indices[0]))
                    .cross(vertex(triangle_vertex_indices[2]) - vertex(triangle_vertex_indices[0]));
            if (triangle_normal.norm() < 1e-12)
                continue;
            const Eigen::Vector3d visual_offset_m = triangle_normal.normalized() * SHORT_EXTENSION_VISUAL_OFFSET_M;
            for (const auto index : triangle_vertex_indices)
            {
                auto marker_vertex_m = mesh.vertices[index];
                marker_vertex_m.x += visual_offset_m.x();
                marker_vertex_m.y += visual_offset_m.y();
                marker_vertex_m.z += visual_offset_m.z();
                marker_vertices_m.push_back(marker_vertex_m);
            }
        }
    return marker_vertices_m;
}

moveit_msgs::msg::CollisionObject ceiling_object()
{
    moveit_msgs::msg::CollisionObject ceiling;
    ceiling.id = "ludo_ceiling";
    ceiling.header.frame_id = "world";
    ceiling.operation = ceiling.ADD;
    ceiling.pose.position.y = CEILING_MAX_Y_M - CEILING_SIZE_M / 2;
    ceiling.pose.position.z = CEILING_HEIGHT_M + CEILING_THICKNESS_M / 2;
    ceiling.pose.orientation.w = 1.0;
    ceiling.primitives.resize(1);
    ceiling.primitives[0].type = shape_msgs::msg::SolidPrimitive::BOX;
    ceiling.primitives[0].dimensions = {CEILING_SIZE_M, CEILING_SIZE_M, CEILING_THICKNESS_M};
    return ceiling;
}

moveit_msgs::msg::CollisionObject board_side_wall_object()
{
    moveit_msgs::msg::CollisionObject wall;
    wall.id = BOARD_SIDE_WALL_ID;
    wall.header.frame_id = "world";
    wall.operation = wall.ADD;
    // All primitive poses use world coordinates in this identity object frame.
    wall.pose.orientation.w = 1.0;
    wall.primitives.resize(3);
    wall.primitive_poses.resize(3);
    for (std::size_t wall_index = 0; wall_index < wall.primitives.size(); ++wall_index)
    {
        wall.primitives[wall_index].type = shape_msgs::msg::SolidPrimitive::BOX;
        wall.primitive_poses[wall_index].position.z = BOARD_SIDE_WALL_HEIGHT_M / 2;
        wall.primitive_poses[wall_index].orientation.w = 1.0;
    }
    // Retain the original far wall and extend both sides outward from the board edges.
    wall.primitives[0].dimensions = {
        BOARD_SIDE_WALL_WIDTH_M, BOARD_SIDE_WALL_THICKNESS_M, BOARD_SIDE_WALL_HEIGHT_M};
    wall.primitive_poses[0].position.y = BOARD_FAR_EDGE_Y_M - BOARD_SIDE_WALL_THICKNESS_M / 2;
    for (std::size_t wall_index = 1; wall_index < wall.primitives.size(); ++wall_index)
    {
        // The side walls reach the far wall's outer face and leave the robot-facing edge open.
        wall.primitives[wall_index].dimensions = {
            BOARD_SIDE_WALL_THICKNESS_M, BOARD_SIDE_WALL_WIDTH_M + BOARD_SIDE_WALL_THICKNESS_M,
            BOARD_SIDE_WALL_HEIGHT_M};
        wall.primitive_poses[wall_index].position.x =
            (wall_index == 1 ? -1.0 : 1.0) *
            ((BOARD_SIDE_WALL_WIDTH_M + BOARD_SIDE_WALL_THICKNESS_M) / 2 + BOARD_SIDE_WALL_GAP_M);
        wall.primitive_poses[wall_index].position.y =
            BOARD_FAR_EDGE_Y_M + (BOARD_SIDE_WALL_WIDTH_M - BOARD_SIDE_WALL_THICKNESS_M) / 2;
    }
    return wall;
}

bool is_piece(const std::string& collision_object_id)
{
    return collision_object_id.compare(0, 11, "ludo_piece_") == 0;
}

bool set_piece_radius(moveit_msgs::msg::CollisionObject& piece, double radius_m)
{
    if (!std::isfinite(radius_m) || radius_m <= 0.0)
        throw std::invalid_argument("Piece collision radius must be positive and finite.");
    bool radius_changed = false;
    if (is_piece(piece.id))
    {
        for (auto& primitive : piece.primitives)
        {
            if (primitive.type == shape_msgs::msg::SolidPrimitive::CYLINDER)
            {
                const auto radius_index = shape_msgs::msg::SolidPrimitive::CYLINDER_RADIUS;
                if (primitive.dimensions.size() <= radius_index)
                    throw std::invalid_argument("Piece collision cylinder has no radius.");
                if (primitive.dimensions[radius_index] != radius_m)
                {
                    primitive.dimensions[radius_index] = radius_m;
                    radius_changed = true;
                }
            }
        }
    }
    return radius_changed;
}

std_msgs::msg::ColorRGBA piece_color(const std::string& piece_color_name)
{
    std_msgs::msg::ColorRGBA color;
    color.a = 1.0;
    if (piece_color_name == "blue")
        color.b = 1.0;
    else if (piece_color_name == "red")
        color.r = 1.0;
    else if (piece_color_name == "yellow")
        color.r = color.g = 1.0;
    else if (piece_color_name == "green")
        color.g = 1.0;
    else throw std::invalid_argument("Unknown piece color.");
    return color;
}

void validate_piece_pose(const geometry_msgs::msg::Pose& pose)
{
    const auto& piece_position_m = pose.position;
    const auto& piece_orientation = pose.orientation;
    const Eigen::Quaterniond piece_rotation(piece_orientation.w, piece_orientation.x, piece_orientation.y,
                                            piece_orientation.z);
    if (!std::isfinite(piece_position_m.x) || !std::isfinite(piece_position_m.y) ||
        !std::isfinite(piece_position_m.z) || !piece_rotation.coeffs().allFinite() ||
        std::abs(piece_rotation.norm() - 1.0) > 1e-6)
        throw std::invalid_argument("Piece pose needs a finite position and a unit quaternion.");
}

moveit_msgs::msg::CollisionObject piece_object(std::size_t piece_index, const geometry_msgs::msg::Pose& piece_pose)
{
    moveit_msgs::msg::CollisionObject piece_collision_object;
    piece_collision_object.id = "ludo_piece_" + std::to_string(piece_index);
    piece_collision_object.header.frame_id = "world";
    piece_collision_object.operation = piece_collision_object.ADD;
    piece_collision_object.pose = piece_pose;
    piece_collision_object.primitives.resize(1);
    piece_collision_object.primitives[0].type = shape_msgs::msg::SolidPrimitive::CYLINDER;
    piece_collision_object.primitives[0].dimensions = {PIECE_HEIGHT_M + PIECE_COLLISION_EXTRA_HEIGHT_M, 0.0};
    set_piece_radius(piece_collision_object, PIECE_COLLISION_RADIUS_M);
    // Extend only the top, retaining the physical piece frame and base for grasping.
    piece_collision_object.primitive_poses.resize(1);
    piece_collision_object.primitive_poses[0].position.z = PIECE_COLLISION_EXTRA_HEIGHT_M / 2;
    piece_collision_object.primitive_poses[0].orientation.w = 1.0;
    return piece_collision_object;
}

Eigen::Isometry3d transform(const geometry_msgs::msg::Pose& pose)
{
    Eigen::Isometry3d pose_transform = Eigen::Isometry3d::Identity();
    pose_transform.translation() = Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
    pose_transform.linear() =
        Eigen::Quaterniond(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z)
            .toRotationMatrix();
    return pose_transform;
}

moveit_msgs::msg::PlanningScene
detected_piece_update(const std::vector<msg::DetectedPiece>& piece_snapshots,
                      const std::vector<geometry_msgs::msg::Pose>& corrected_piece_poses,
                      const std::optional<Eigen::Isometry3d>& piece_transfer_transform,
                      const std::vector<std::string>& previous_collision_object_ids)
{
    if (piece_snapshots.size() != corrected_piece_poses.size())
        throw std::invalid_argument("Every detected piece needs a corrected scene pose.");
    moveit_msgs::msg::PlanningScene piece_scene_diff;
    piece_scene_diff.is_diff = true;
    piece_scene_diff.robot_state.is_diff = true;
    for (const auto& collision_object_id : previous_collision_object_ids)
    {
        if (!is_piece(collision_object_id) && collision_object_id != TRANSFER_FLOOR_ID)
            continue;
        moveit_msgs::msg::CollisionObject removal;
        removal.id = collision_object_id;
        removal.header.frame_id = "world";
        removal.operation = removal.REMOVE;
        piece_scene_diff.world.collision_objects.push_back(removal);
    }
    for (std::size_t index = 0; index < piece_snapshots.size(); ++index)
    {
        const auto& detection = piece_snapshots[index];
        const auto& piece_base_position_m = detection.base.point;
        if (detection.base.header.frame_id != "world" || !std::isfinite(piece_base_position_m.x) ||
            !std::isfinite(piece_base_position_m.y) || !std::isfinite(piece_base_position_m.z))
            throw std::invalid_argument("Detected pieces need finite world base positions.");
        validate_piece_pose(corrected_piece_poses[index]);
        auto piece_collision_object = piece_object(index, corrected_piece_poses[index]);
        moveit_msgs::msg::ObjectColor collision_object_color;
        collision_object_color.id = piece_collision_object.id;
        collision_object_color.color = piece_color(detection.color);
        piece_scene_diff.object_colors.push_back(collision_object_color);
        piece_scene_diff.world.collision_objects.push_back(std::move(piece_collision_object));
    }
    if (piece_transfer_transform && !piece_snapshots.empty())
    {
        const auto pickup_piece_transform = transform(corrected_piece_poses.front());
        piece_scene_diff.world.collision_objects.push_back(
            make_transfer_floor(pickup_piece_transform, *piece_transfer_transform * pickup_piece_transform));
        moveit_msgs::msg::ObjectColor collision_object_color;
        collision_object_color.id = TRANSFER_FLOOR_ID;
        collision_object_color.color.g = 0.7;
        collision_object_color.color.b = 1.0;
        collision_object_color.color.a = 0.4;
        piece_scene_diff.object_colors.push_back(collision_object_color);
    }
    return piece_scene_diff;
}

std::array<geometry_msgs::msg::Point, 4> circle_corners(const YAML::Node& circle_configuration,
                                                        const std::string& circle_name)
{
    const auto corner_coordinates = circle_configuration["corners"];
    const double circle_height_m = circle_configuration["z"].as<double>();
    if (!std::isfinite(circle_height_m))
        throw std::invalid_argument(circle_name + " needs a finite Z height in metres.");
    if (!corner_coordinates.IsSequence() || corner_coordinates.size() != 4)
        throw std::invalid_argument("Draw all four " + circle_name + " corners in bowl.yaml before moving the robot.");
    std::array<geometry_msgs::msg::Point, 4> corner_positions_m;
    for (std::size_t index = 0; index < corner_positions_m.size(); ++index)
    {
        const auto corner_coordinate_pair = corner_coordinates[index];
        if (!corner_coordinate_pair.IsSequence() || corner_coordinate_pair.size() != 2)
            throw std::invalid_argument(circle_name + " needs robot XY corners in metres.");
        auto& corner_position_m = corner_positions_m[index];
        corner_position_m.x = corner_coordinate_pair[0].as<double>();
        corner_position_m.y = corner_coordinate_pair[1].as<double>();
        corner_position_m.z = circle_height_m;
        if (!std::isfinite(corner_position_m.x) || !std::isfinite(corner_position_m.y))
            throw std::invalid_argument(circle_name + " corners must contain finite XY coordinates.");
    }
    return corner_positions_m;
}
}  // namespace

moveit_msgs::msg::Constraints make_piece_transfer_constraints()
{
    moveit_msgs::msg::Constraints transfer_constraints;
    transfer_constraints.name = "piece_transfer_workspace";
    transfer_constraints.position_constraints.resize(1);
    auto& grasp_position_constraint = transfer_constraints.position_constraints.front();
    grasp_position_constraint.header.frame_id = "world";
    grasp_position_constraint.link_name = "piece_grasp_frame";
    grasp_position_constraint.target_point_offset.x = 0.0;
    grasp_position_constraint.target_point_offset.y = 0.0;
    grasp_position_constraint.target_point_offset.z = 0.0;
    grasp_position_constraint.weight = 1.0;

    // Match the inner wall faces, close the robot-facing edge, and extend up to the ceiling.
    auto& workspace_region = grasp_position_constraint.constraint_region;
    workspace_region.primitives.resize(1);
    workspace_region.primitives.front().type = shape_msgs::msg::SolidPrimitive::BOX;
    workspace_region.primitives.front().dimensions = {
        BOARD_SIDE_WALL_WIDTH_M + 2 * BOARD_SIDE_WALL_GAP_M, BOARD_SIDE_WALL_WIDTH_M, CEILING_HEIGHT_M};
    workspace_region.primitive_poses.resize(1);
    auto& workspace_pose = workspace_region.primitive_poses.front();
    workspace_pose.position.y = BOARD_FAR_EDGE_Y_M + BOARD_SIDE_WALL_WIDTH_M / 2;
    workspace_pose.position.z = CEILING_HEIGHT_M / 2;
    workspace_pose.orientation.w = 1.0;
    return transfer_constraints;
}

void set_piece_collision_radius(planning_scene::PlanningScene& planning_scene, double radius_m)
{
    std::vector<moveit_msgs::msg::CollisionObject> world_pieces;
    planning_scene.getCollisionObjectMsgs(world_pieces);
    for (auto& piece : world_pieces)
    {
        if (set_piece_radius(piece, radius_m) && !planning_scene.processCollisionObjectMsg(piece))
            throw std::runtime_error("Could not resize world piece collision geometry: " + piece.id);
    }
    std::vector<moveit_msgs::msg::AttachedCollisionObject> attached_pieces;
    planning_scene.getAttachedCollisionObjectMsgs(attached_pieces);
    for (auto& attached_piece : attached_pieces)
    {
        if (set_piece_radius(attached_piece.object, radius_m) &&
            !planning_scene.processAttachedCollisionObjectMsg(attached_piece))
            throw std::runtime_error("Could not resize attached piece collision geometry: " + attached_piece.object.id);
    }
}

Scene::Scene(const rclcpp::Node::SharedPtr& node) : node_(node)
{
    if (!node_->has_parameter("bowl_yaml"))
        node_->declare_parameter("bowl_yaml", std::string{});
    bowl_yaml_path_ = node_->get_parameter("bowl_yaml").as_string();
    if (bowl_yaml_path_.empty())
    {
        bowl_yaml_path_ = LUDO_BOWL_YAML;
        if (!std::filesystem::exists(bowl_yaml_path_))
            bowl_yaml_path_ = ament_index_cpp::get_package_share_directory("ludo_player") + "/config/bowl.yaml";
    }
    environment_marker_publisher_ = node_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "environment_markers", rclcpp::QoS(1).transient_local());
    planning_scene_client_ = node_->create_client<moveit_msgs::srv::GetPlanningScene>("get_planning_scene");
}

void Scene::initialize()
{
    const auto ceiling = ceiling_object();
    std::vector<moveit_msgs::msg::CollisionObject> initial_collision_objects{ceiling, board_side_wall_object()};
    // Clear the previous transfer floor and old bowl IDs if only this node was restarted.
    for (const auto& [collision_object_id, object] :
         planning_scene_interface_.getObjects({TRANSFER_FLOOR_ID, "ludo_box", "ludo_box_extension"}))
    {
        auto removal = object;
        removal.operation = removal.REMOVE;
        initial_collision_objects.push_back(removal);
    }
    if (!planning_scene_interface_.applyCollisionObjects(initial_collision_objects))
        throw std::runtime_error("Could not initialize the collision ceiling and board walls.");

    auto collision_matrix_request = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
    collision_matrix_request->components.components =
        moveit_msgs::msg::PlanningSceneComponents::ALLOWED_COLLISION_MATRIX;
    auto collision_matrix_future = planning_scene_client_->async_send_request(collision_matrix_request);
    // initialize() runs before the node's main executor starts.
    if (rclcpp::spin_until_future_complete(node_, collision_matrix_future, std::chrono::seconds(5)) !=
        rclcpp::FutureReturnCode::SUCCESS)
    {
        planning_scene_client_->remove_pending_request(collision_matrix_future);
        throw std::runtime_error("Could not read startup collision permissions.");
    }
    collision_detection::AllowedCollisionMatrix collision_matrix(
        collision_matrix_future.get()->scene.allowed_collision_matrix);
    configure_environment_collisions(collision_matrix);
    // Pieces and their floor are ignored unless a piece task enables their checks.
    auto collision_object_ids = planning_scene_interface_.getKnownObjectNames();
    for (const auto& [collision_object_id, attachment] : planning_scene_interface_.getAttachedObjects())
        collision_object_ids.push_back(collision_object_id);
    collision_object_ids.emplace_back(TRANSFER_FLOOR_ID);
    for (const auto& collision_object_id : collision_object_ids)
    {
        if (!is_piece(collision_object_id) && collision_object_id != TRANSFER_FLOOR_ID)
            continue;
        collision_matrix.setEntry(collision_object_id, true);
        collision_matrix.setDefaultEntry(collision_object_id, true);
    }
    moveit_msgs::msg::PlanningScene collision_scene_diff;
    collision_scene_diff.is_diff = true;
    collision_matrix.getMessage(collision_scene_diff.allowed_collision_matrix);
    if (!planning_scene_interface_.applyPlanningScene(collision_scene_diff))
        throw std::runtime_error("Could not configure robot collision permissions.");
    try
    {
        update_bowl();
    }
    catch (const std::exception& error)
    {
        RCLCPP_WARN(node_->get_logger(), "Bowl collisions are not ready: %s Motion requests will retry.", error.what());
    }
    publish_environment_markers();
}

void Scene::update_bowl()
{
    // Retry any interrupted contact scope before another request can plan or move.
    restore_collisions();
    try
    {
        const auto circle_configuration = YAML::LoadFile(bowl_yaml_path_)["circles"];
        const auto rim_corner_positions_m = circle_corners(circle_configuration["bowl_tip"], "bowl_tip");
        const auto bowl_geometry_yaml = YAML::Dump(circle_configuration["bowl_tip"]);
        const auto existing_bowl_objects = planning_scene_interface_.getObjects({"ludo_bowl", TALL_BOWL_EXTENSION_ID});
        if (bowl_geometry_yaml == cached_bowl_geometry_yaml_ && existing_bowl_objects.size() == 2)
            return;
        const auto bowl_collision_object = make_bowl_collision(rim_corner_positions_m);
        const auto tall_extension_collision_object =
            make_tall_bowl_extension_collision(rim_corner_positions_m, DICE_RELEASE_CORNERS);
        auto short_extension_marker_vertices_m =
            short_extension_marker_points(bowl_collision_object, rim_corner_positions_m.front().z);
        moveit_msgs::msg::ObjectColor tall_extension_color;
        tall_extension_color.id = TALL_BOWL_EXTENSION_ID;
        tall_extension_color.color.r = 1.0;
        tall_extension_color.color.g = 0.45;
        tall_extension_color.color.b = 0.05;
        tall_extension_color.color.a = 0.5;
        if (!planning_scene_interface_.applyCollisionObjects({bowl_collision_object, tall_extension_collision_object},
                                                             {tall_extension_color}))
            throw std::runtime_error("MoveIt rejected the bowl walls.");
        short_extension_marker_vertices_m_ = std::move(short_extension_marker_vertices_m);
        cached_bowl_geometry_yaml_ = bowl_geometry_yaml;
        bowl_rim_outline_m_ = sample_bowl_circle(rim_corner_positions_m);
        for (auto& point : bowl_rim_outline_m_)
            point.z += BOWL_TOP_CLEARANCE_M;
        bowl_rim_outline_m_.push_back(bowl_rim_outline_m_.front());
        publish_environment_markers();
        RCLCPP_INFO(node_->get_logger(),
                    "Loaded vertical bowl walls from bowl_tip in %s: %.1f mm outward, %.1f mm inward.",
                    bowl_yaml_path_.c_str(), BOWL_OUTWARD_THICKNESS_M * 1000, BOWL_INWARD_THICKNESS_M * 1000);
    }
    catch (const YAML::Exception& error)
    {
        throw std::runtime_error("Cannot load bowl collisions from " + bowl_yaml_path_ + ": " + error.what());
    }
}

void Scene::clear_pieces()
{
    moveit_msgs::msg::PlanningScene piece_removal_scene_diff;
    piece_removal_scene_diff.is_diff = true;
    piece_removal_scene_diff.robot_state.is_diff = true;
    std::set<std::string> collision_object_ids_to_remove;
    const std::string piece_id_prefix = "ludo_piece_";
    for (const auto& [collision_object_id, attachment] : planning_scene_interface_.getAttachedObjects())
    {
        if (collision_object_id.compare(0, piece_id_prefix.size(), piece_id_prefix) != 0)
            continue;
        auto removal = attachment;
        removal.object.operation = removal.object.REMOVE;
        piece_removal_scene_diff.robot_state.attached_collision_objects.push_back(removal);
        collision_object_ids_to_remove.insert(collision_object_id);
    }
    for (const auto& [collision_object_id, object] : planning_scene_interface_.getObjects())
        if (collision_object_id.compare(0, piece_id_prefix.size(), piece_id_prefix) == 0 ||
            collision_object_id == TRANSFER_FLOOR_ID)
            collision_object_ids_to_remove.insert(collision_object_id);
    // Detachment can put a held object back into the world; remove that object too.
    for (const auto& collision_object_id : collision_object_ids_to_remove)
    {
        moveit_msgs::msg::CollisionObject removal;
        removal.id = collision_object_id;
        removal.header.frame_id = "world";
        removal.operation = removal.REMOVE;
        piece_removal_scene_diff.world.collision_objects.push_back(removal);
    }
    if (collision_matrix_before_contact_)
        piece_removal_scene_diff.allowed_collision_matrix = *collision_matrix_before_contact_;
    if (!planning_scene_interface_.applyPlanningScene(piece_removal_scene_diff))
        throw std::runtime_error("MoveIt rejected clearing the ROS pieces and transfer floor.");
    known_piece_ids_.clear();
    attached_piece_id_.reset();
    collision_matrix_before_contact_.reset();
}

planning_scene::PlanningScenePtr Scene::environment_scene(const moveit::core::RobotModelConstPtr& robot_model) const
{
    auto environment_planning_scene = std::make_shared<planning_scene::PlanningScene>(robot_model);
    if (!environment_planning_scene->processCollisionObjectMsg(ceiling_object()))
        throw std::runtime_error("Could not construct the planning ceiling.");
    if (!environment_planning_scene->processCollisionObjectMsg(board_side_wall_object()))
        throw std::runtime_error("Could not construct the planning board walls.");
    auto& collision_matrix = environment_planning_scene->getAllowedCollisionMatrixNonConst();
    configure_environment_collisions(collision_matrix);
    return environment_planning_scene;
}

planning_scene::PlanningScenePtr Scene::dice_scene(const moveit::core::RobotModelConstPtr& robot_model,
                                                   geometry_msgs::msg::Point& release_position_m) const
{
    auto dice_planning_scene = environment_scene(robot_model);
    try
    {
        const auto circle_configuration = YAML::LoadFile(bowl_yaml_path_)["circles"];
        const auto rim_corner_positions_m = circle_corners(circle_configuration["bowl_tip"], "bowl_tip");
        if (!dice_planning_scene->processCollisionObjectMsg(make_bowl_collision(rim_corner_positions_m)) ||
            !dice_planning_scene->processCollisionObjectMsg(
                make_tall_bowl_extension_collision(rim_corner_positions_m, DICE_RELEASE_CORNERS)))
            throw std::runtime_error("Could not construct the dice planning scene.");
        geometry_msgs::msg::Point rim_center_m;
        for (const auto& point : rim_corner_positions_m)
        {
            rim_center_m.x += point.x / rim_corner_positions_m.size();
            rim_center_m.y += point.y / rim_corner_positions_m.size();
        }
        const auto& first_release_corner_m = rim_corner_positions_m[DICE_RELEASE_CORNERS[0]];
        const auto& second_release_corner_m = rim_corner_positions_m[DICE_RELEASE_CORNERS[1]];
        auto dice_release_position_m = first_release_corner_m;
        // Every edge midpoint is on the inscribed curve; scale it toward the centre.
        dice_release_position_m.x =
            rim_center_m.x +
            DICE_RELEASE_CURVE_SCALE * ((first_release_corner_m.x + second_release_corner_m.x) / 2 - rim_center_m.x);
        dice_release_position_m.y =
            rim_center_m.y +
            DICE_RELEASE_CURVE_SCALE * ((first_release_corner_m.y + second_release_corner_m.y) / 2 - rim_center_m.y);
        release_position_m = dice_release_position_m;
    }
    catch (const YAML::Exception& error)
    {
        throw std::runtime_error("Cannot load bowl collisions from " + bowl_yaml_path_ + ": " + error.what());
    }
    return dice_planning_scene;
}

void Scene::require_dice_geometry(const planning_scene::PlanningScene& planned_scene) const
{
    geometry_msgs::msg::Point current_release_position_m;
    const auto current_dice_scene = dice_scene(planned_scene.getRobotModel(), current_release_position_m);
    std::vector<moveit_msgs::msg::CollisionObject> current_collision_objects, planned_collision_objects;
    current_dice_scene->getCollisionObjectMsgs(current_collision_objects);
    planned_scene.getCollisionObjectMsgs(planned_collision_objects);
    if (current_collision_objects != planned_collision_objects)
        throw std::runtime_error("Bowl geometry changed since planning; prepare the dice motion again.");
}

planning_scene::PlanningScenePtr
Scene::piece_scene(const moveit::core::RobotModelConstPtr& robot_model,
                   const std::vector<msg::DetectedPiece>& piece_snapshots,
                   const std::vector<geometry_msgs::msg::Pose>& corrected_piece_poses,
                   const std::optional<Eigen::Isometry3d>& piece_transfer_transform,
                   const planning_scene::PlanningSceneConstPtr& planning_scene_before_move) const
{
    auto piece_planning_scene =
        planning_scene_before_move ? planning_scene_before_move->diff() : environment_scene(robot_model)->diff();
    std::vector<const moveit::core::AttachedBody*> attached_bodies;
    piece_planning_scene->getCurrentState().getAttachedBodies(attached_bodies);
    for (const auto* body : attached_bodies)
    {
        if (!is_piece(body->getName()))
            continue;
        moveit_msgs::msg::AttachedCollisionObject removal;
        removal.link_name = body->getAttachedLinkName();
        removal.object.id = body->getName();
        removal.object.operation = removal.object.REMOVE;
        if (!piece_planning_scene->processAttachedCollisionObjectMsg(removal))
            throw std::runtime_error("Could not clear a previous piece attachment in the task scene.");
    }
    const auto detected_piece_scene_diff =
        detected_piece_update(piece_snapshots, corrected_piece_poses, piece_transfer_transform,
                              piece_planning_scene->getWorld()->getObjectIds());
    if (!piece_planning_scene->setPlanningSceneDiffMsg(detected_piece_scene_diff))
        throw std::runtime_error("Could not construct the detected-piece task scene.");
    // Reset new and reused IDs to the shared default: collisions are allowed.
    // Piece tasks separately enable their collision checks.
    auto& collision_matrix = piece_planning_scene->getAllowedCollisionMatrixNonConst();
    for (const auto& object : detected_piece_scene_diff.world.collision_objects)
        if (object.operation == object.ADD)
        {
            collision_matrix.setEntry(object.id, true);
            collision_matrix.setDefaultEntry(object.id, true);
        }
    return piece_planning_scene;
}

void Scene::apply_task_scene(const moveit_msgs::msg::PlanningScene& task_scene_message,
                             const moveit_msgs::msg::AllowedCollisionMatrix& collision_matrix_to_restore)
{
    if (collision_matrix_before_contact_)
        throw std::runtime_error("Restore collision permissions before starting another task.");
    collision_matrix_before_contact_ = collision_matrix_to_restore;
    apply_task_scene(task_scene_message);
}

void Scene::apply_task_scene(const moveit_msgs::msg::PlanningScene& task_scene_message)
{
    auto geometry_scene_message = task_scene_message;
    geometry_scene_message.robot_state.joint_state = sensor_msgs::msg::JointState();
    geometry_scene_message.robot_state.multi_dof_joint_state = sensor_msgs::msg::MultiDOFJointState();
    geometry_scene_message.robot_state.is_diff = true;
    if (!planning_scene_interface_.applyPlanningScene(geometry_scene_message))
        throw std::runtime_error("MoveIt rejected a task planning-scene update.");

    if (!task_scene_message.is_diff)
    {
        known_piece_ids_.clear();
        attached_piece_id_.reset();
    }
    for (const auto& attachment : geometry_scene_message.robot_state.attached_collision_objects)
    {
        const auto& piece_id = attachment.object.id;
        if (!is_piece(piece_id))
            continue;
        if (attachment.object.operation == attachment.object.REMOVE)
        {
            if (attached_piece_id_ == piece_id)
                attached_piece_id_.reset();
        }
        else
        {
            attached_piece_id_ = piece_id;
            known_piece_ids_.insert(piece_id);
        }
    }
    for (const auto& object : geometry_scene_message.world.collision_objects)
    {
        if (!is_piece(object.id))
            continue;
        if (object.operation == object.REMOVE)
        {
            // Attaching removes the world object, but it remains a known piece.
            if (attached_piece_id_ != object.id)
                known_piece_ids_.erase(object.id);
        }
        else
            known_piece_ids_.insert(object.id);
    }
}

void Scene::allow_calibration_contact(bool include_bowl)
{
    if (collision_matrix_before_contact_)
        throw std::runtime_error("Contact permissions have not been restored.");
    auto collision_matrix_request = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
    collision_matrix_request->components.components =
        moveit_msgs::msg::PlanningSceneComponents::ALLOWED_COLLISION_MATRIX;
    auto collision_matrix_future = planning_scene_client_->async_send_request(collision_matrix_request);
    if (collision_matrix_future.wait_for(std::chrono::seconds(5)) != std::future_status::ready)
    {
        planning_scene_client_->remove_pending_request(collision_matrix_future);
        throw std::runtime_error("Could not read collision permissions.");
    }
    const auto collision_matrix_before_contact = collision_matrix_future.get()->scene.allowed_collision_matrix;
    collision_detection::AllowedCollisionMatrix calibration_collision_matrix(collision_matrix_before_contact);
    auto ignored_collision_object_ids = known_piece_ids_;
    ignored_collision_object_ids.insert(TRANSFER_FLOOR_ID);
    for (const auto& collision_object_id : planning_scene_interface_.getKnownObjectNames())
        if (is_piece(collision_object_id))
            ignored_collision_object_ids.insert(collision_object_id);
    if (include_bowl)
    {
        ignored_collision_object_ids.insert("ludo_bowl");
        ignored_collision_object_ids.insert(TALL_BOWL_EXTENSION_ID);
    }
    for (const auto& collision_object_id : ignored_collision_object_ids)
    {
        calibration_collision_matrix.setEntry(collision_object_id, true);
        calibration_collision_matrix.setDefaultEntry(collision_object_id, true);
    }
    moveit_msgs::msg::PlanningScene collision_scene_diff;
    collision_scene_diff.is_diff = true;
    calibration_collision_matrix.getMessage(collision_scene_diff.allowed_collision_matrix);
    // Keep the backup even if applying the change fails after reaching MoveIt.
    collision_matrix_before_contact_ = collision_matrix_before_contact;
    if (!planning_scene_interface_.applyPlanningScene(collision_scene_diff))
        throw std::runtime_error("Could not update collision permissions.");
}

void Scene::restore_collisions()
{
    if (collision_matrix_before_contact_)
    {
        moveit_msgs::msg::PlanningScene collision_restore_scene_diff;
        collision_restore_scene_diff.is_diff = true;
        collision_restore_scene_diff.robot_state.is_diff = true;
        collision_restore_scene_diff.allowed_collision_matrix = *collision_matrix_before_contact_;
        // An interrupted pickup may leave world or attached pieces at reduced radius.
        for (auto& [object_id, piece] : planning_scene_interface_.getObjects())
        {
            if (set_piece_radius(piece, PIECE_COLLISION_RADIUS_M))
                collision_restore_scene_diff.world.collision_objects.push_back(std::move(piece));
        }
        for (auto& [object_id, attached_piece] : planning_scene_interface_.getAttachedObjects())
        {
            if (set_piece_radius(attached_piece.object, PIECE_COLLISION_RADIUS_M))
                collision_restore_scene_diff.robot_state.attached_collision_objects.push_back(std::move(attached_piece));
        }
        if (!planning_scene_interface_.applyPlanningScene(collision_restore_scene_diff))
            throw std::runtime_error("Could not restore collision permissions and piece radii.");
        collision_matrix_before_contact_.reset();
    }
}

void Scene::publish_environment_markers()
{
    visualization_msgs::msg::MarkerArray environment_markers;
    // Mark the saved rim's XY curve at the top of the first extension.
    visualization_msgs::msg::Marker rim_marker;
    rim_marker.header.frame_id = "world";
    rim_marker.header.stamp = node_->now();
    rim_marker.ns = "bowl_tip";
    rim_marker.id = 0;
    rim_marker.type = rim_marker.LINE_STRIP;
    rim_marker.action = bowl_rim_outline_m_.empty() ? rim_marker.DELETE : rim_marker.ADD;
    rim_marker.pose.orientation.w = 1.0;
    rim_marker.scale.x = 0.002;
    rim_marker.color.r = rim_marker.color.g = rim_marker.color.a = 1.0;
    rim_marker.points = bowl_rim_outline_m_;
    environment_markers.markers.push_back(rim_marker);
    visualization_msgs::msg::Marker short_extension_marker;
    // Highlight the short extension; the tall arc has its own object color.
    const auto& short_extension_vertices_m = short_extension_marker_vertices_m_;
    short_extension_marker.header = rim_marker.header;
    short_extension_marker.ns = "bowl_extension";
    short_extension_marker.id = 0;
    short_extension_marker.type = short_extension_marker.TRIANGLE_LIST;
    short_extension_marker.action =
        short_extension_vertices_m.empty() ? short_extension_marker.DELETE : short_extension_marker.ADD;
    short_extension_marker.pose.orientation.w = 1.0;
    short_extension_marker.scale.x = short_extension_marker.scale.y = short_extension_marker.scale.z = 1.0;
    short_extension_marker.color.r = 1.0;
    short_extension_marker.color.g = 0.45;
    short_extension_marker.color.b = 0.05;
    short_extension_marker.color.a = 0.5;
    short_extension_marker.points = short_extension_vertices_m;
    environment_markers.markers.push_back(short_extension_marker);
    // Show the same finite ceiling used by collision checking.
    visualization_msgs::msg::Marker ceiling_marker;
    ceiling_marker.header.frame_id = "world";
    ceiling_marker.header.stamp = node_->now();
    ceiling_marker.ns = "ceiling";
    ceiling_marker.id = 0;
    ceiling_marker.type = ceiling_marker.CUBE;
    ceiling_marker.action = ceiling_marker.ADD;
    ceiling_marker.pose.position.y = CEILING_MAX_Y_M - CEILING_SIZE_M / 2;
    ceiling_marker.pose.position.z = CEILING_HEIGHT_M + CEILING_THICKNESS_M / 2;
    ceiling_marker.pose.orientation.w = 1.0;
    ceiling_marker.scale.x = CEILING_SIZE_M;
    ceiling_marker.scale.y = CEILING_SIZE_M;
    ceiling_marker.scale.z = CEILING_THICKNESS_M;
    ceiling_marker.color.r = 0.3;
    ceiling_marker.color.g = 0.6;
    ceiling_marker.color.b = 1.0;
    ceiling_marker.color.a = 0.2;
    environment_markers.markers.push_back(ceiling_marker);
    // Keep the original board walls as visual guides for the transfer workspace.
    const auto wall = board_side_wall_object();
    for (std::size_t wall_index = 0; wall_index < wall.primitives.size(); ++wall_index)
    {
        visualization_msgs::msg::Marker wall_marker;
        wall_marker.header = ceiling_marker.header;
        wall_marker.ns = "board_side_wall";
        wall_marker.id = static_cast<int>(wall_index);
        wall_marker.type = wall_marker.CUBE;
        wall_marker.action = wall_marker.ADD;
        wall_marker.pose = wall.primitive_poses[wall_index];
        wall_marker.scale.x = wall.primitives[wall_index].dimensions[0];
        wall_marker.scale.y = wall.primitives[wall_index].dimensions[1];
        wall_marker.scale.z = wall.primitives[wall_index].dimensions[2];
        wall_marker.color.r = 1.0;
        wall_marker.color.g = 0.4;
        wall_marker.color.b = 0.1;
        wall_marker.color.a = 0.3;
        environment_markers.markers.push_back(wall_marker);
    }
    // Visualize the permitted region using exactly the geometry passed to MoveIt.
    const auto transfer_constraints = make_piece_transfer_constraints();
    const auto& workspace_region = transfer_constraints.position_constraints.front().constraint_region;
    visualization_msgs::msg::Marker workspace_marker;
    workspace_marker.header = ceiling_marker.header;
    workspace_marker.ns = "piece_transfer_workspace";
    workspace_marker.id = 0;
    workspace_marker.type = workspace_marker.CUBE;
    workspace_marker.action = workspace_marker.ADD;
    workspace_marker.pose = workspace_region.primitive_poses.front();
    workspace_marker.scale.x = workspace_region.primitives.front().dimensions[0];
    workspace_marker.scale.y = workspace_region.primitives.front().dimensions[1];
    workspace_marker.scale.z = workspace_region.primitives.front().dimensions[2];
    workspace_marker.color.r = 0.1;
    workspace_marker.color.g = 1.0;
    workspace_marker.color.b = 0.3;
    workspace_marker.color.a = 0.1;
    environment_markers.markers.push_back(workspace_marker);
    environment_marker_publisher_->publish(environment_markers);
}
}  // namespace ludo_player
