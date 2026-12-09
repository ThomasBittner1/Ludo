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
constexpr double CEILING_HEIGHT = 0.38;
constexpr double CEILING_SIZE = 1.0;
constexpr double CEILING_THICKNESS = 0.2;
// The board is on -Y after rotating the mounted robot base by 180 degrees.
constexpr double CEILING_MAX_Y = -0.01425;
constexpr double PIECE_COLLISION_EXTRA_HEIGHT = 0.005;
// Separate the colored overlay from the collision surface to prevent flickering.
constexpr double SHORT_EXTENSION_VISUAL_OFFSET = 0.0001;

std::vector<geometry_msgs::msg::Point> short_extension_marker_points(
    const moveit_msgs::msg::CollisionObject& bowl, double rim_height)
{
    std::vector<geometry_msgs::msg::Point> result;
    for (const auto& mesh : bowl.meshes)
        for (const auto& triangle : mesh.triangles)
        {
            const auto& indices = triangle.vertex_indices;
            if (!std::all_of(indices.begin(), indices.end(), [&](auto index) {
                    return mesh.vertices[index].z >= rim_height - 1e-9;
                }))
                continue;
            const auto vertex = [&](auto index) {
                const auto& point = mesh.vertices[index];
                return Eigen::Vector3d(point.x, point.y, point.z);
            };
            const Eigen::Vector3d normal = (vertex(indices[1]) - vertex(indices[0])).cross(
                vertex(indices[2]) - vertex(indices[0]));
            if (normal.norm() < 1e-12)
                continue;
            const Eigen::Vector3d offset = normal.normalized() * SHORT_EXTENSION_VISUAL_OFFSET;
            for (const auto index : indices)
            {
                auto point = mesh.vertices[index];
                point.x += offset.x();
                point.y += offset.y();
                point.z += offset.z();
                result.push_back(point);
            }
        }
    return result;
}

moveit_msgs::msg::CollisionObject ceiling_object()
{
    moveit_msgs::msg::CollisionObject ceiling;
    ceiling.id = "ludo_ceiling";
    ceiling.header.frame_id = "world";
    ceiling.operation = ceiling.ADD;
    ceiling.pose.position.y = CEILING_MAX_Y - CEILING_SIZE / 2;
    ceiling.pose.position.z = CEILING_HEIGHT + CEILING_THICKNESS / 2;
    ceiling.pose.orientation.w = 1.0;
    ceiling.primitives.resize(1);
    ceiling.primitives[0].type = shape_msgs::msg::SolidPrimitive::BOX;
    ceiling.primitives[0].dimensions = {CEILING_SIZE, CEILING_SIZE, CEILING_THICKNESS};
    return ceiling;
}

bool is_piece(const std::string& name)
{
    return name.compare(0, 11, "ludo_piece_") == 0;
}

std_msgs::msg::ColorRGBA piece_color(const std::string& name)
{
    std_msgs::msg::ColorRGBA color;
    color.a = 1.0;
    if (name == "blue") color.b = 1.0;
    else if (name == "red") color.r = 1.0;
    else if (name == "yellow") color.r = color.g = 1.0;
    else if (name == "green") color.g = 1.0;
    else throw std::invalid_argument("Unknown piece color.");
    return color;
}

void validate_piece_pose(const geometry_msgs::msg::Pose& pose)
{
    const auto& point = pose.position;
    const auto& rotation = pose.orientation;
    const Eigen::Quaterniond quaternion(rotation.w, rotation.x, rotation.y, rotation.z);
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z) ||
        !quaternion.coeffs().allFinite() || std::abs(quaternion.norm() - 1.0) > 1e-6)
        throw std::invalid_argument("Piece pose needs a finite position and a unit quaternion.");
}

moveit_msgs::msg::CollisionObject piece_object(std::size_t index,
                                              const geometry_msgs::msg::Pose& pose)
{
    moveit_msgs::msg::CollisionObject object;
    object.id = "ludo_piece_" + std::to_string(index);
    object.header.frame_id = "world";
    object.operation = object.ADD;
    object.pose = pose;
    object.primitives.resize(1);
    object.primitives[0].type = shape_msgs::msg::SolidPrimitive::CYLINDER;
    object.primitives[0].dimensions = {PIECE_HEIGHT + PIECE_COLLISION_EXTRA_HEIGHT, PIECE_COLLISION_RADIUS};
    // Extend only the top, retaining the physical piece frame and base for grasping.
    object.primitive_poses.resize(1);
    object.primitive_poses[0].position.z = PIECE_COLLISION_EXTRA_HEIGHT / 2;
    object.primitive_poses[0].orientation.w = 1.0;
    return object;
}

Eigen::Isometry3d transform(const geometry_msgs::msg::Pose& pose)
{
    Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
    result.translation() = Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
    result.linear() = Eigen::Quaterniond(pose.orientation.w, pose.orientation.x,
                                        pose.orientation.y, pose.orientation.z).toRotationMatrix();
    return result;
}

moveit_msgs::msg::PlanningScene detected_piece_update(
    const std::vector<msg::DetectedPiece>& detections,
    const std::vector<geometry_msgs::msg::Pose>& corrected_centers,
    const std::optional<Eigen::Isometry3d>& piece_transfer,
    const std::vector<std::string>& old_objects)
{
    if (detections.size() != corrected_centers.size())
        throw std::invalid_argument("Every detected piece needs a corrected scene pose.");
    moveit_msgs::msg::PlanningScene update;
    update.is_diff = true;
    update.robot_state.is_diff = true;
    for (const auto& name : old_objects)
    {
        if (!is_piece(name) && name != TRANSFER_FLOOR_ID)
            continue;
        moveit_msgs::msg::CollisionObject removal;
        removal.id = name;
        removal.header.frame_id = "world";
        removal.operation = removal.REMOVE;
        update.world.collision_objects.push_back(removal);
    }
    for (std::size_t index = 0; index < detections.size(); ++index)
    {
        const auto& detection = detections[index];
        const auto& base = detection.base.point;
        if (detection.base.header.frame_id != "world" ||
            !std::isfinite(base.x) || !std::isfinite(base.y) || !std::isfinite(base.z))
            throw std::invalid_argument("Detected pieces need finite world base positions.");
        validate_piece_pose(corrected_centers[index]);
        auto object = piece_object(index, corrected_centers[index]);
        moveit_msgs::msg::ObjectColor color;
        color.id = object.id;
        color.color = piece_color(detection.color);
        update.object_colors.push_back(color);
        update.world.collision_objects.push_back(std::move(object));
    }
    if (piece_transfer && !detections.empty())
    {
        const auto pickup = transform(corrected_centers.front());
        update.world.collision_objects.push_back(make_transfer_floor(pickup, *piece_transfer * pickup));
        moveit_msgs::msg::ObjectColor color;
        color.id = TRANSFER_FLOOR_ID;
        color.color.g = 0.7;
        color.color.b = 1.0;
        color.color.a = 0.4;
        update.object_colors.push_back(color);
    }
    return update;
}

std::array<geometry_msgs::msg::Point, 4> circle_corners(const YAML::Node& circle, const std::string& name)
{
    const auto points = circle["corners"];
    const double height = circle["z"].as<double>();
    if (!std::isfinite(height))
        throw std::invalid_argument(name + " needs a finite Z height in metres.");
    if (!points.IsSequence() || points.size() != 4)
        throw std::invalid_argument("Draw all four " + name + " corners in bowl.yaml before moving the robot.");
    std::array<geometry_msgs::msg::Point, 4> result;
    for (std::size_t index = 0; index < result.size(); ++index)
    {
        const auto point = points[index];
        if (!point.IsSequence() || point.size() != 2)
            throw std::invalid_argument(name + " needs robot XY corners in metres.");
        auto& value = result[index];
        value.x = point[0].as<double>();
        value.y = point[1].as<double>();
        value.z = height;
        if (!std::isfinite(value.x) || !std::isfinite(value.y))
            throw std::invalid_argument(name + " corners must contain finite XY coordinates.");
    }
    return result;
}
}  // namespace

Scene::Scene(const rclcpp::Node::SharedPtr& node) : node_(node)
{
    if (!node_->has_parameter("bowl_yaml"))
        node_->declare_parameter("bowl_yaml", std::string{});
    bowl_yaml_ = node_->get_parameter("bowl_yaml").as_string();
    if (bowl_yaml_.empty())
    {
        bowl_yaml_ = LUDO_BOWL_YAML;
        if (!std::filesystem::exists(bowl_yaml_))
            bowl_yaml_ = ament_index_cpp::get_package_share_directory("ludo_player") + "/config/bowl.yaml";
    }
    marker_publisher_ = node_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "environment_markers", rclcpp::QoS(1).transient_local());
    scene_client_ = node_->create_client<moveit_msgs::srv::GetPlanningScene>("get_planning_scene");
}

void Scene::initialize()
{
    const auto ceiling = ceiling_object();
    std::vector<moveit_msgs::msg::CollisionObject> objects{ceiling};
    // Clear the previous transfer floor and old bowl IDs if only this node was restarted.
    for (const auto& [name, object] : interface_.getObjects({TRANSFER_FLOOR_ID, "ludo_box", "ludo_box_extension"}))
    {
        auto removal = object;
        removal.operation = removal.REMOVE;
        objects.push_back(removal);
    }
    if (!interface_.applyCollisionObjects(objects))
        throw std::runtime_error("Could not initialize the collision ceiling.");

    auto request = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
    request->components.components = moveit_msgs::msg::PlanningSceneComponents::ALLOWED_COLLISION_MATRIX;
    auto future = scene_client_->async_send_request(request);
    // initialize() runs before the node's main executor starts.
    if (rclcpp::spin_until_future_complete(node_, future, std::chrono::seconds(5)) !=
        rclcpp::FutureReturnCode::SUCCESS)
    {
        scene_client_->remove_pending_request(future);
        throw std::runtime_error("Could not read startup collision permissions.");
    }
    collision_detection::AllowedCollisionMatrix collisions(future.get()->scene.allowed_collision_matrix);
    // link1 is fixed to world: ignore it for existing pairs and future objects.
    collisions.setEntry("link1", true);
    collisions.setDefaultEntry("link1", true);
    // Pieces and their floor are ignored unless a piece task enables their checks.
    auto object_names = interface_.getKnownObjectNames();
    for (const auto& [name, attachment] : interface_.getAttachedObjects())
        object_names.push_back(name);
    object_names.emplace_back(TRANSFER_FLOOR_ID);
    for (const auto& name : object_names)
    {
        if (!is_piece(name) && name != TRANSFER_FLOOR_ID)
            continue;
        collisions.setEntry(name, true);
        collisions.setDefaultEntry(name, true);
    }
    // The whole bowl, including its extension, checks only the final arm sections.
    collisions.setDefaultEntry("ludo_bowl", false);
    collisions.setEntry("ludo_bowl", std::vector<std::string>{"link1", "link2", "link3"}, true);
    collisions.setEntry("ludo_bowl", std::vector<std::string>{
        "link4", "link5", "gripper_left_link", "gripper_right_link",
        "gripper_left_pad", "gripper_right_pad"}, false);
    // The separate tall arc is enabled only for the pads during transfer.
    collisions.setEntry(TALL_BOWL_EXTENSION_ID, true);
    collisions.setDefaultEntry(TALL_BOWL_EXTENSION_ID, true);
    moveit_msgs::msg::PlanningScene update;
    update.is_diff = true;
    collisions.getMessage(update.allowed_collision_matrix);
    if (!interface_.applyPlanningScene(update))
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
        const auto circles = YAML::LoadFile(bowl_yaml_)["circles"];
        const auto tip = circle_corners(circles["bowl_tip"], "bowl_tip");
        const auto geometry = YAML::Dump(circles["bowl_tip"]);
        const auto objects = interface_.getObjects({"ludo_bowl", TALL_BOWL_EXTENSION_ID});
        if (geometry == bowl_geometry_ && objects.size() == 2)
            return;
        const auto bowl = make_bowl_collision(tip);
        const auto tall_extension = make_tall_bowl_extension_collision(tip, DICE_RELEASE_CORNERS);
        auto short_extension_points = short_extension_marker_points(bowl, tip.front().z);
        moveit_msgs::msg::ObjectColor tall_extension_color;
        tall_extension_color.id = TALL_BOWL_EXTENSION_ID;
        tall_extension_color.color.r = 1.0;
        tall_extension_color.color.g = 0.45;
        tall_extension_color.color.b = 0.05;
        tall_extension_color.color.a = 0.5;
        if (!interface_.applyCollisionObjects({bowl, tall_extension}, {tall_extension_color}))
            throw std::runtime_error("MoveIt rejected the bowl walls.");
        short_extension_marker_points_ = std::move(short_extension_points);
        bowl_geometry_ = geometry;
        bowl_tip_outline_ = sample_bowl_circle(tip);
        for (auto& point : bowl_tip_outline_)
            point.z += BOWL_TOP_CLEARANCE;
        bowl_tip_outline_.push_back(bowl_tip_outline_.front());
        publish_environment_markers();
        RCLCPP_INFO(node_->get_logger(), "Loaded vertical bowl walls from bowl_tip in %s: %.1f mm outward, %.1f mm inward.",
                    bowl_yaml_.c_str(), BOWL_OUTWARD_THICKNESS * 1000, BOWL_INWARD_THICKNESS * 1000);
    }
    catch (const YAML::Exception& error)
    {
        throw std::runtime_error("Cannot load bowl collisions from " + bowl_yaml_ + ": " + error.what());
    }
}

void Scene::clear_pieces()
{
    moveit_msgs::msg::PlanningScene update;
    update.is_diff = true;
    update.robot_state.is_diff = true;
    std::set<std::string> names;
    const std::string prefix = "ludo_piece_";
    for (const auto& [name, attachment] : interface_.getAttachedObjects())
    {
        if (name.compare(0, prefix.size(), prefix) != 0)
            continue;
        auto removal = attachment;
        removal.object.operation = removal.object.REMOVE;
        update.robot_state.attached_collision_objects.push_back(removal);
        names.insert(name);
    }
    for (const auto& [name, object] : interface_.getObjects())
        if (name.compare(0, prefix.size(), prefix) == 0 || name == TRANSFER_FLOOR_ID)
            names.insert(name);
    // Detachment can put a held object back into the world; remove that object too.
    for (const auto& name : names)
    {
        moveit_msgs::msg::CollisionObject removal;
        removal.id = name;
        removal.header.frame_id = "world";
        removal.operation = removal.REMOVE;
        update.world.collision_objects.push_back(removal);
    }
    if (saved_collision_matrix_)
        update.allowed_collision_matrix = *saved_collision_matrix_;
    if (!interface_.applyPlanningScene(update))
        throw std::runtime_error("MoveIt rejected clearing the ROS pieces and transfer floor.");
    piece_ids_.clear();
    attached_piece_id_.reset();
    saved_collision_matrix_.reset();
}

planning_scene::PlanningScenePtr Scene::environment_scene(const moveit::core::RobotModelConstPtr& model) const
{
    auto result = std::make_shared<planning_scene::PlanningScene>(model);
    if (!result->processCollisionObjectMsg(ceiling_object()))
        throw std::runtime_error("Could not construct the planning ceiling.");
    auto& collisions = result->getAllowedCollisionMatrixNonConst();
    collisions.setEntry("link1", true);
    collisions.setDefaultEntry("link1", true);
    return result;
}

planning_scene::PlanningScenePtr Scene::dice_scene(const moveit::core::RobotModelConstPtr& model,
                                                  geometry_msgs::msg::Point& release_position) const
{
    auto result = environment_scene(model);
    try
    {
        const auto circles = YAML::LoadFile(bowl_yaml_)["circles"];
        const auto tip = circle_corners(circles["bowl_tip"], "bowl_tip");
        if (!result->processCollisionObjectMsg(make_bowl_collision(tip)) ||
            !result->processCollisionObjectMsg(make_tall_bowl_extension_collision(tip, DICE_RELEASE_CORNERS)))
            throw std::runtime_error("Could not construct the dice planning scene.");
        geometry_msgs::msg::Point centre;
        for (const auto& point : tip)
        {
            centre.x += point.x / tip.size();
            centre.y += point.y / tip.size();
        }
        const auto& first = tip[DICE_RELEASE_CORNERS[0]];
        const auto& second = tip[DICE_RELEASE_CORNERS[1]];
        auto release = first;
        // Every edge midpoint is on the inscribed curve; scale it toward the centre.
        release.x = centre.x + DICE_RELEASE_CURVE_SCALE * ((first.x + second.x) / 2 - centre.x);
        release.y = centre.y + DICE_RELEASE_CURVE_SCALE * ((first.y + second.y) / 2 - centre.y);
        release_position = release;
    }
    catch (const YAML::Exception& error)
    {
        throw std::runtime_error("Cannot load bowl collisions from " + bowl_yaml_ + ": " + error.what());
    }
    auto& collisions = result->getAllowedCollisionMatrixNonConst();
    collisions.setEntry("ludo_bowl", std::vector<std::string>{"link1", "link2", "link3"}, true);
    collisions.setEntry(TALL_BOWL_EXTENSION_ID, true);
    collisions.setDefaultEntry(TALL_BOWL_EXTENSION_ID, true);
    return result;
}

void Scene::require_dice_geometry(const planning_scene::PlanningScene& expected) const
{
    geometry_msgs::msg::Point release;
    const auto current = dice_scene(expected.getRobotModel(), release);
    std::vector<moveit_msgs::msg::CollisionObject> a, b;
    current->getCollisionObjectMsgs(a);
    expected.getCollisionObjectMsgs(b);
    if (a != b)
        throw std::runtime_error("Bowl geometry changed since planning; prepare the dice motion again.");
}

planning_scene::PlanningScenePtr Scene::piece_scene(
    const moveit::core::RobotModelConstPtr& model,
    const std::vector<msg::DetectedPiece>& detections,
    const std::vector<geometry_msgs::msg::Pose>& corrected_centers,
    const std::optional<Eigen::Isometry3d>& piece_transfer,
    const planning_scene::PlanningSceneConstPtr& baseline) const
{
    auto result = baseline ? baseline->diff() : environment_scene(model)->diff();
    std::vector<const moveit::core::AttachedBody*> attached;
    result->getCurrentState().getAttachedBodies(attached);
    for (const auto* body : attached)
    {
        if (!is_piece(body->getName()))
            continue;
        moveit_msgs::msg::AttachedCollisionObject removal;
        removal.link_name = body->getAttachedLinkName();
        removal.object.id = body->getName();
        removal.object.operation = removal.object.REMOVE;
        if (!result->processAttachedCollisionObjectMsg(removal))
            throw std::runtime_error("Could not clear a previous piece attachment in the task scene.");
    }
    const auto update = detected_piece_update(
        detections, corrected_centers, piece_transfer, result->getWorld()->getObjectIds());
    if (!result->setPlanningSceneDiffMsg(update))
        throw std::runtime_error("Could not construct the detected-piece task scene.");
    // Reset new and reused IDs to the shared default: collisions are allowed.
    // Piece tasks separately enable their collision checks.
    auto& collisions = result->getAllowedCollisionMatrixNonConst();
    for (const auto& object : update.world.collision_objects)
        if (object.operation == object.ADD)
        {
            collisions.setEntry(object.id, true);
            collisions.setDefaultEntry(object.id, true);
        }
    return result;
}

void Scene::apply_task_scene(const moveit_msgs::msg::PlanningScene& update,
                             const moveit_msgs::msg::AllowedCollisionMatrix& collision_restore)
{
    if (saved_collision_matrix_)
        throw std::runtime_error("Restore collision permissions before starting another task.");
    saved_collision_matrix_ = collision_restore;
    apply_task_scene(update);
}

void Scene::apply_task_scene(const moveit_msgs::msg::PlanningScene& update)
{
    auto changes = update;
    changes.robot_state.joint_state = sensor_msgs::msg::JointState();
    changes.robot_state.multi_dof_joint_state = sensor_msgs::msg::MultiDOFJointState();
    changes.robot_state.is_diff = true;
    if (!interface_.applyPlanningScene(changes))
        throw std::runtime_error("MoveIt rejected a task planning-scene update.");

    if (!update.is_diff)
    {
        piece_ids_.clear();
        attached_piece_id_.reset();
    }
    for (const auto& attachment : changes.robot_state.attached_collision_objects)
    {
        const auto& name = attachment.object.id;
        if (!is_piece(name))
            continue;
        if (attachment.object.operation == attachment.object.REMOVE)
        {
            if (attached_piece_id_ == name)
                attached_piece_id_.reset();
        }
        else
        {
            attached_piece_id_ = name;
            piece_ids_.insert(name);
        }
    }
    for (const auto& object : changes.world.collision_objects)
    {
        if (!is_piece(object.id))
            continue;
        if (object.operation == object.REMOVE)
        {
            // Attaching removes the world object, but it remains a known piece.
            if (attached_piece_id_ != object.id)
                piece_ids_.erase(object.id);
        }
        else
            piece_ids_.insert(object.id);
    }
}

void Scene::allow_calibration_contact(bool include_bowl)
{
    if (saved_collision_matrix_)
        throw std::runtime_error("Contact permissions have not been restored.");
    auto request = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
    request->components.components = moveit_msgs::msg::PlanningSceneComponents::ALLOWED_COLLISION_MATRIX;
    auto future = scene_client_->async_send_request(request);
    if (future.wait_for(std::chrono::seconds(5)) != std::future_status::ready)
    {
        scene_client_->remove_pending_request(future);
        throw std::runtime_error("Could not read collision permissions.");
    }
    const auto original_matrix = future.get()->scene.allowed_collision_matrix;
    collision_detection::AllowedCollisionMatrix editable_matrix(original_matrix);
    auto ignored_objects = piece_ids_;
    ignored_objects.insert(TRANSFER_FLOOR_ID);
    for (const auto& id : interface_.getKnownObjectNames())
        if (is_piece(id))
            ignored_objects.insert(id);
    if (include_bowl)
    {
        ignored_objects.insert("ludo_bowl");
        ignored_objects.insert(TALL_BOWL_EXTENSION_ID);
    }
    for (const auto& id : ignored_objects)
    {
        editable_matrix.setEntry(id, true);
        editable_matrix.setDefaultEntry(id, true);
    }
    moveit_msgs::msg::PlanningScene scene_update;
    scene_update.is_diff = true;
    editable_matrix.getMessage(scene_update.allowed_collision_matrix);
    // Keep the backup even if applying the change fails after reaching MoveIt.
    saved_collision_matrix_ = original_matrix;
    if (!interface_.applyPlanningScene(scene_update))
        throw std::runtime_error("Could not update collision permissions.");
}

void Scene::restore_collisions()
{
    if (!saved_collision_matrix_)
        return;
    moveit_msgs::msg::PlanningScene update;
    update.is_diff = true;
    update.allowed_collision_matrix = *saved_collision_matrix_;
    if (!interface_.applyPlanningScene(update))
        throw std::runtime_error("Could not restore collision permissions.");
    saved_collision_matrix_.reset();
}

void Scene::publish_environment_markers()
{
    visualization_msgs::msg::MarkerArray markers;
    // Mark the saved rim's XY curve at the top of the first extension.
    visualization_msgs::msg::Marker rim;
    rim.header.frame_id = "world";
    rim.header.stamp = node_->now();
    rim.ns = "bowl_tip";
    rim.id = 0;
    rim.type = rim.LINE_STRIP;
    rim.action = bowl_tip_outline_.empty() ? rim.DELETE : rim.ADD;
    rim.pose.orientation.w = 1.0;
    rim.scale.x = 0.002;
    rim.color.r = rim.color.g = rim.color.a = 1.0;
    rim.points = bowl_tip_outline_;
    markers.markers.push_back(rim);
    visualization_msgs::msg::Marker extension;
    // Highlight the short extension; the tall arc has its own object color.
    const auto& extension_points = short_extension_marker_points_;
    extension.header = rim.header;
    extension.ns = "bowl_extension";
    extension.id = 0;
    extension.type = extension.TRIANGLE_LIST;
    extension.action = extension_points.empty() ? extension.DELETE : extension.ADD;
    extension.pose.orientation.w = 1.0;
    extension.scale.x = extension.scale.y = extension.scale.z = 1.0;
    extension.color.r = 1.0;
    extension.color.g = 0.45;
    extension.color.b = 0.05;
    extension.color.a = 0.5;
    extension.points = extension_points;
    markers.markers.push_back(extension);
    // Show the same finite ceiling used by collision checking.
    visualization_msgs::msg::Marker ceiling;
    ceiling.header.frame_id = "world";
    ceiling.header.stamp = node_->now();
    ceiling.ns = "ceiling";
    ceiling.id = 0;
    ceiling.type = ceiling.CUBE;
    ceiling.action = ceiling.ADD;
    ceiling.pose.position.y = CEILING_MAX_Y - CEILING_SIZE / 2;
    ceiling.pose.position.z = CEILING_HEIGHT + CEILING_THICKNESS / 2;
    ceiling.pose.orientation.w = 1.0;
    ceiling.scale.x = CEILING_SIZE;
    ceiling.scale.y = CEILING_SIZE;
    ceiling.scale.z = CEILING_THICKNESS;
    ceiling.color.r = 0.3;
    ceiling.color.g = 0.6;
    ceiling.color.b = 1.0;
    ceiling.color.a = 0.2;
    markers.markers.push_back(ceiling);
    marker_publisher_->publish(markers);
}
}  // namespace ludo_player
