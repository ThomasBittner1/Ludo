#include <ludo_player/scene.hpp>
#include <ludo_player/box_collision.hpp>

#include <array>
#include <charconv>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <future>
#include <stdexcept>
#include <string>
#include <utility>
#include <Eigen/Geometry>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <moveit/collision_detection/collision_matrix.hpp>
#include <yaml-cpp/yaml.h>

namespace ludo_player
{
namespace
{
constexpr bool DISABLE_CEILING_COLLISIONS = false;
constexpr double CEILING_HEIGHT = 0.31;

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

moveit_msgs::msg::CollisionObject piece_object(std::int32_t id,
                                              const geometry_msgs::msg::Pose& pose)
{
    moveit_msgs::msg::CollisionObject object;
    object.id = "ludo_piece_" + std::to_string(id);
    object.header.frame_id = "world";
    object.operation = object.ADD;
    object.pose = pose;
    object.primitives.resize(1);
    object.primitives[0].type = shape_msgs::msg::SolidPrimitive::CYLINDER;
    object.primitives[0].dimensions = {PIECE_HEIGHT, PIECE_RADIUS};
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

geometry_msgs::msg::Pose pose_message(const Eigen::Isometry3d& value)
{
    geometry_msgs::msg::Pose pose;
    pose.position.x = value.translation().x();
    pose.position.y = value.translation().y();
    pose.position.z = value.translation().z();
    const Eigen::Quaterniond rotation(value.rotation());
    pose.orientation.x = rotation.x();
    pose.orientation.y = rotation.y();
    pose.orientation.z = rotation.z();
    pose.orientation.w = rotation.w();
    return pose;
}

std::array<geometry_msgs::msg::Point, 4> box_corners(const YAML::Node& rectangle, const std::string& name)
{
    const auto points = rectangle["corners"];
    const double height = rectangle["z"].as<double>();
    if (!std::isfinite(height))
        throw std::invalid_argument(name + " needs a finite Z height in metres.");
    if (!points.IsSequence() || points.size() != 4)
        throw std::invalid_argument("Draw all four " + name + " corners in box.yaml before moving the robot.");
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
    if (!node_->has_parameter("box_yaml"))
        node_->declare_parameter("box_yaml", std::string{});
    box_yaml_ = node_->get_parameter("box_yaml").as_string();
    if (box_yaml_.empty())
    {
        box_yaml_ = LUDO_BOX_YAML;
        if (!std::filesystem::exists(box_yaml_))
            box_yaml_ = ament_index_cpp::get_package_share_directory("ludo_player") + "/config/box.yaml";
    }
    label_publisher_ = node_->create_publisher<visualization_msgs::msg::MarkerArray>(
        "piece_labels", rclcpp::QoS(1).transient_local());
    scene_client_ = node_->create_client<moveit_msgs::srv::GetPlanningScene>("get_planning_scene");
}

void Scene::initialize()
{
    moveit_msgs::msg::CollisionObject ceiling;
    ceiling.id = "ludo_ceiling";
    ceiling.header.frame_id = "world";
    ceiling.operation = DISABLE_CEILING_COLLISIONS ? ceiling.REMOVE : ceiling.ADD;
    ceiling.pose.position.x = 0.02325 + 1.0 / 2;
    ceiling.pose.position.z = CEILING_HEIGHT + 0.1;
    ceiling.pose.orientation.w = 1.0;
    ceiling.primitives.resize(1);
    ceiling.primitives[0].type = shape_msgs::msg::SolidPrimitive::BOX;
    ceiling.primitives[0].dimensions = {1.0, 1.0, 0.2};
    std::vector<moveit_msgs::msg::CollisionObject> objects;
    if (!DISABLE_CEILING_COLLISIONS || !interface_.getObjects({ceiling.id}).empty())
        objects.push_back(ceiling);
    if (!interface_.getObjects({"ludo_board"}).empty())
    {
        moveit_msgs::msg::CollisionObject board;
        board.id = "ludo_board";
        board.header.frame_id = "world";
        board.operation = board.REMOVE;
        objects.push_back(board);
    }
    if (!objects.empty() && !interface_.applyCollisionObjects(objects))
        throw std::runtime_error("Could not initialize the collision ceiling.");
    try
    {
        update_box();
    }
    catch (const std::exception& error)
    {
        RCLCPP_WARN(node_->get_logger(), "Box collisions are not ready: %s Motion requests will retry.", error.what());
    }
    publish_labels();
}

void Scene::update_box()
{
    try
    {
        const auto rectangles = YAML::LoadFile(box_yaml_)["rectangles"];
        const auto base = box_corners(rectangles["box_base"], "box_base");
        const auto tip = box_corners(rectangles["box_tip"], "box_tip");
        const auto geometry = YAML::Dump(rectangles["box_base"]) + "\n" + YAML::Dump(rectangles["box_tip"]);
        if (geometry == box_geometry_)
            return;
        const auto box = make_box_collision(base, tip);
        if (!interface_.applyCollisionObject(box))
            throw std::runtime_error("MoveIt rejected the box walls.");
        box_geometry_ = geometry;
        box_tip_outline_.assign(tip.begin(), tip.end());
        box_tip_outline_.push_back(tip.front());
        publish_labels();
        RCLCPP_INFO(node_->get_logger(), "Loaded box walls from %s: %.1f mm outward, %.1f mm inward.",
                    box_yaml_.c_str(), BOX_OUTWARD_THICKNESS * 1000, BOX_INWARD_THICKNESS * 1000);
    }
    catch (const YAML::Exception& error)
    {
        throw std::runtime_error("Cannot load box collisions from " + box_yaml_ + ": " + error.what());
    }
}

void Scene::validate_position(const geometry_msgs::msg::PointStamped& base)
{
    if (base.header.frame_id != "world")
        throw std::invalid_argument("Position must be in the world frame, in metres.");
    const auto& point = base.point;
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
        throw std::invalid_argument("Position must contain finite coordinates.");
    if (std::abs(point.z - BOARD_SURFACE_Z) > 0.0001)
        throw std::invalid_argument("Piece base must lie on the board plane at Z=0.001 m.");
}

srv::AddPiece::Response Scene::add(const srv::AddPiece::Request& request)
{
    validate_position(request.base);
    if (request.id < 0)
        throw std::invalid_argument("Piece ID must be nonnegative.");
    if (attached_.count(request.id))
        throw std::invalid_argument("That piece is currently held by the robot. Place it first.");
    const auto& point = request.base.point;

    const auto color = piece_color(request.color);

    const std::string object_name = "ludo_piece_" + std::to_string(request.id);
    const bool updating = pieces_.count(request.id) != 0;

    geometry_msgs::msg::Pose pose;
    pose.position = point;
    pose.position.z += PIECE_CENTER_HEIGHT;
    pose.orientation.w = 1.0;
    auto object = piece_object(request.id, pose);
    object.header = request.base.header;
    if (!interface_.applyCollisionObject(object, color))
        throw std::runtime_error("MoveIt rejected the piece.");
    pieces_[request.id] = object;
    detected_pieces_.erase(request.id);
    publish_labels();

    srv::AddPiece::Response response;
    response.success = true;
    response.message = std::string(updating ? "Updated piece " : "Added piece ") +
                       std::to_string(request.id) + " in the scene.";
    response.id = object_name;
    response.center = object.pose;
    return response;
}

void Scene::replace(const std::vector<msg::DetectedPiece>& detections,
                    const std::vector<geometry_msgs::msg::Pose>& corrected_centers)
{
    if (held_piece())
        throw std::invalid_argument("Place the held piece before updating the detected pieces.");
    if (saved_collision_matrix_)
        throw std::runtime_error("Restore collision permissions before updating the detected pieces.");
    if (detections.size() != corrected_centers.size())
        throw std::invalid_argument("Every detected piece needs a corrected scene pose.");

    std::map<std::int32_t, moveit_msgs::msg::CollisionObject> pieces;
    std::map<std::int32_t, msg::DetectedPiece> measured;
    moveit_msgs::msg::PlanningScene update;
    update.is_diff = true;
    update.robot_state.is_diff = true;
    for (std::size_t index = 0; index < detections.size(); ++index)
    {
        const auto& detection = detections[index];
        const auto& base = detection.base.point;
        if (detection.id < 0 || detection.base.header.frame_id != "world" ||
            !std::isfinite(base.x) || !std::isfinite(base.y) || !std::isfinite(base.z))
            throw std::invalid_argument("Detected pieces need nonnegative IDs and finite world base positions.");
        validate_piece_pose(corrected_centers[index]);
        auto object = piece_object(detection.id, corrected_centers[index]);
        if (!pieces.emplace(detection.id, object).second)
            throw std::invalid_argument("Detected piece IDs must be unique.");
        measured.emplace(detection.id, detection);
        moveit_msgs::msg::ObjectColor color;
        color.id = object.id;
        color.color = piece_color(detection.color);
        update.object_colors.push_back(color);
    }

    auto removed_ids = ids();
    const std::string prefix = "ludo_piece_";
    for (const auto& [name, object] : interface_.getObjects())
    {
        if (name.compare(0, prefix.size(), prefix) != 0)
            continue;
        auto removal = object;
        removal.operation = removal.REMOVE;
        update.world.collision_objects.push_back(removal);
        const auto suffix = name.substr(prefix.size());
        std::int32_t id;
        const auto parsed = std::from_chars(suffix.data(), suffix.data() + suffix.size(), id);
        if (parsed.ec == std::errc{} && parsed.ptr == suffix.data() + suffix.size() && id >= 0)
            removed_ids.push_back(id);
    }
    for (const auto& [id, object] : pieces)
        update.world.collision_objects.push_back(object);
    if (!interface_.applyPlanningScene(update))
        throw std::runtime_error("MoveIt rejected the detected-piece update; the previous snapshot is retained.");
    pieces_ = std::move(pieces);
    detected_pieces_ = std::move(measured);
    publish_labels(removed_ids);
}

std::optional<msg::DetectedPiece> Scene::detected_piece(std::int32_t id) const
{
    const auto found = detected_pieces_.find(id);
    if (found == detected_pieces_.end())
        return std::nullopt;
    return found->second;
}

void Scene::set_piece_pose(std::int32_t id, const geometry_msgs::msg::Pose& pose)
{
    if (attached_.count(id))
        throw std::invalid_argument("That piece is currently held by the robot. Place it first.");
    validate_piece_pose(pose);
    auto object = piece(id);
    object.pose = pose;
    if (!interface_.applyCollisionObject(object))
        throw std::runtime_error("MoveIt rejected the corrected piece pose.");
    pieces_[id] = object;
    publish_labels();
}

std::vector<std::int32_t> Scene::ids() const
{
    std::vector<std::int32_t> result;
    for (const auto& [id, object] : pieces_)
        result.push_back(id);
    return result;
}

moveit_msgs::msg::CollisionObject Scene::piece(std::int32_t id) const
{
    const auto found = pieces_.find(id);
    if (found == pieces_.end())
        throw std::invalid_argument("Piece " + std::to_string(id) + " is not in the scene. Send it first.");
    return found->second;
}

std::optional<std::int32_t> Scene::held_piece() const
{
    if (attached_.empty())
        return std::nullopt;
    return attached_.begin()->first;
}

void Scene::allow_contact(std::int32_t id, const std::vector<std::string>& object_names)
{
    allow_contact(std::vector<std::int32_t>{id}, object_names);
}

void Scene::allow_contact(const std::vector<std::int32_t>& ids, const std::vector<std::string>& object_names)
{
    if (saved_collision_matrix_)
        throw std::runtime_error("Contact permissions have not been restored.");
    if (ids.empty())
        return;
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
    for (const auto id : ids)
        editable_matrix.setEntry(piece(id).id, object_names, true);
    moveit_msgs::msg::PlanningScene scene_update;
    scene_update.is_diff = true;
    editable_matrix.getMessage(scene_update.allowed_collision_matrix);
    if (!interface_.applyPlanningScene(scene_update))
        throw std::runtime_error("Could not allow grasp contact.");
    saved_collision_matrix_ = original_matrix;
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

void Scene::attach(std::int32_t id, const geometry_msgs::msg::Pose& grasp_pose,
                        const std::vector<std::string>& touch_link_names)
{
    moveit_msgs::msg::AttachedCollisionObject attachment;
    attachment.link_name = "piece_grasp_frame";
    attachment.touch_links = touch_link_names;
    attachment.object = piece(id);
    attachment.object.header.frame_id = attachment.link_name;
    attachment.object.pose = pose_message(transform(grasp_pose).inverse() * transform(piece(id).pose));
    if (!interface_.applyAttachedCollisionObject(attachment))
        throw std::runtime_error("Could not attach the piece to the gripper.");
    attached_[id] = attachment;
    publish_labels();
}

geometry_msgs::msg::Pose Scene::place(std::int32_t id, const geometry_msgs::msg::Pose& grasp_pose)
{
    auto object = piece(id);
    object.pose = pose_message(transform(grasp_pose) * transform(attached_.at(id).object.pose));
    moveit_msgs::msg::AttachedCollisionObject removal;
    removal.link_name = "piece_grasp_frame";
    removal.object.id = object.id;
    removal.object.operation = removal.object.REMOVE;
    moveit_msgs::msg::PlanningScene update;
    update.is_diff = true;
    update.robot_state.is_diff = true;
    update.robot_state.attached_collision_objects.push_back(removal);
    update.world.collision_objects.push_back(object);
    if (!interface_.applyPlanningScene(update))
        throw std::runtime_error("Could not detach the placed piece.");
    pieces_[id] = object;
    attached_.erase(id);
    publish_labels();
    return object.pose;
}

void Scene::publish_labels(const std::vector<std::int32_t>& removed_ids)
{
    visualization_msgs::msg::MarkerArray labels;
    for (const auto id : removed_ids)
    {
        visualization_msgs::msg::Marker removal;
        removal.header.frame_id = "world";
        removal.header.stamp = node_->now();
        removal.ns = "piece_ids";
        removal.id = id;
        removal.action = removal.DELETE;
        labels.markers.push_back(removal);
    }
    // The measured rim stays at its saved position, between the expanded wall faces.
    visualization_msgs::msg::Marker rim;
    rim.header.frame_id = "world";
    rim.header.stamp = node_->now();
    rim.ns = "box_tip";
    rim.id = 0;
    rim.type = rim.LINE_STRIP;
    rim.action = box_tip_outline_.empty() ? rim.DELETE : rim.ADD;
    rim.pose.orientation.w = 1.0;
    rim.scale.x = 0.002;
    rim.color.r = rim.color.g = rim.color.a = 1.0;
    rim.points = box_tip_outline_;
    labels.markers.push_back(rim);
    // Show the same finite ceiling used by collision checking.
    visualization_msgs::msg::Marker ceiling;
    ceiling.header.frame_id = "world";
    ceiling.header.stamp = node_->now();
    ceiling.ns = "ceiling";
    ceiling.id = 0;
    ceiling.type = ceiling.CUBE;
    ceiling.action = ceiling.ADD;
    ceiling.pose.position.x = 0.02325 + 1.0 / 2;
    ceiling.pose.position.z = CEILING_HEIGHT + 0.1;
    ceiling.pose.orientation.w = 1.0;
    ceiling.scale.x = 1.0;
    ceiling.scale.y = 1.0;
    ceiling.scale.z = 0.2;
    ceiling.color.r = 0.3;
    ceiling.color.g = 0.6;
    ceiling.color.b = 1.0;
    ceiling.color.a = 0.2;
    labels.markers.push_back(ceiling);
    for (const auto& [id, object] : pieces_)
    {
        visualization_msgs::msg::Marker label;
        label.header.frame_id = "world";
        label.header.stamp = node_->now();
        label.ns = "piece_ids";
        label.id = id;
        label.type = label.TEXT_VIEW_FACING;
        label.action = label.ADD;
        label.pose = object.pose;
        if (attached_.count(id))
        {
            label.header.frame_id = "piece_grasp_frame";
            label.pose = attached_.at(id).object.pose;
        }
        const Eigen::Vector3d offset = transform(label.pose).rotation() *
                                       Eigen::Vector3d(0, 0, PIECE_HEIGHT / 2 + 0.006);
        label.pose.position.x += offset.x();
        label.pose.position.y += offset.y();
        label.pose.position.z += offset.z();
        label.scale.z = 0.008;
        label.color.r = label.color.a = 1.0;
        label.color.g = 0.85;
        label.color.b = 0.2;
        label.text = std::to_string(id);
        labels.markers.push_back(label);
    }
    label_publisher_->publish(labels);
}
}  // namespace ludo_player
