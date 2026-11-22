#include <ludo_player/scene.hpp>
#include <ludo_player/box_collision.hpp>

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
    marker_publisher_ = node_->create_publisher<visualization_msgs::msg::MarkerArray>(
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
    publish_environment();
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
        publish_environment();
        RCLCPP_INFO(node_->get_logger(), "Loaded box walls from %s: %.1f mm outward, %.1f mm inward.",
                    box_yaml_.c_str(), BOX_OUTWARD_THICKNESS * 1000, BOX_INWARD_THICKNESS * 1000);
    }
    catch (const YAML::Exception& error)
    {
        throw std::runtime_error("Cannot load box collisions from " + box_yaml_ + ": " + error.what());
    }
}

moveit_msgs::msg::PlanningScene Scene::snapshot()
{
    auto request = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
    using Components = moveit_msgs::msg::PlanningSceneComponents;
    request->components.components = Components::SCENE_SETTINGS | Components::ROBOT_STATE | Components::ROBOT_STATE_ATTACHED_OBJECTS |
        Components::WORLD_OBJECT_GEOMETRY | Components::OCTOMAP | Components::TRANSFORMS |
        Components::ALLOWED_COLLISION_MATRIX | Components::LINK_PADDING_AND_SCALING;
    auto future = scene_client_->async_send_request(request);
    if (future.wait_for(std::chrono::seconds(5)) != std::future_status::ready)
    {
        scene_client_->remove_pending_request(future);
        throw std::runtime_error("Could not read the collision scene for the direct movement.");
    }
    return future.get()->scene;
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
        if (name.compare(0, prefix.size(), prefix) == 0)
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
        throw std::runtime_error("MoveIt rejected clearing the ROS pieces.");
    pieces_.clear();
    attached_.reset();
    saved_collision_matrix_.reset();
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

    std::vector<moveit_msgs::msg::CollisionObject> pieces;
    pieces.reserve(detections.size());
    moveit_msgs::msg::PlanningScene update;
    update.is_diff = true;
    update.robot_state.is_diff = true;
    for (std::size_t index = 0; index < detections.size(); ++index)
    {
        const auto& detection = detections[index];
        const auto& base = detection.base.point;
        if (detection.base.header.frame_id != "world" ||
            !std::isfinite(base.x) || !std::isfinite(base.y) || !std::isfinite(base.z))
            throw std::invalid_argument("Detected pieces need finite world base positions.");
        validate_piece_pose(corrected_centers[index]);
        auto object = piece_object(index, corrected_centers[index]);
        pieces.push_back(object);
        moveit_msgs::msg::ObjectColor color;
        color.id = object.id;
        color.color = piece_color(detection.color);
        update.object_colors.push_back(color);
    }

    const std::string prefix = "ludo_piece_";
    for (const auto& [name, object] : interface_.getObjects())
    {
        if (name.compare(0, prefix.size(), prefix) != 0)
            continue;
        auto removal = object;
        removal.operation = removal.REMOVE;
        update.world.collision_objects.push_back(removal);
    }
    for (const auto& object : pieces)
        update.world.collision_objects.push_back(object);
    if (!interface_.applyPlanningScene(update))
        throw std::runtime_error("MoveIt rejected the detected-piece update; the previous snapshot is retained.");
    pieces_ = std::move(pieces);
}

const moveit_msgs::msg::CollisionObject& Scene::first_piece() const
{
    if (pieces_.empty())
        throw std::invalid_argument("The pickup snapshot must contain a piece.");
    return pieces_.front();
}

void Scene::allow_contact(const std::vector<std::string>& link_names, bool all_pieces)
{
    if (saved_collision_matrix_)
        throw std::runtime_error("Contact permissions have not been restored.");
    if (pieces_.empty())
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
    for (const auto& object : pieces_)
    {
        editable_matrix.setEntry(object.id, link_names, true);
        if (!all_pieces)
            break;
    }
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

void Scene::attach(const geometry_msgs::msg::Pose& grasp_pose,
                   const std::vector<std::string>& touch_link_names)
{
    if (held_piece())
        throw std::invalid_argument("A piece is already attached to the gripper.");
    moveit_msgs::msg::AttachedCollisionObject attachment;
    attachment.link_name = "piece_grasp_frame";
    attachment.touch_links = touch_link_names;
    attachment.object = first_piece();
    attachment.object.header.frame_id = attachment.link_name;
    attachment.object.pose = pose_message(transform(grasp_pose).inverse() * transform(first_piece().pose));
    if (!interface_.applyAttachedCollisionObject(attachment))
        throw std::runtime_error("Could not attach the piece to the gripper.");
    attached_ = std::move(attachment);
}

void Scene::place(const geometry_msgs::msg::Pose& grasp_pose)
{
    if (!held_piece())
        throw std::invalid_argument("There is no attached piece to place.");
    auto object = first_piece();
    object.pose = pose_message(transform(grasp_pose) * transform(attached_->object.pose));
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
    pieces_.front() = std::move(object);
    attached_.reset();
}

void Scene::publish_environment()
{
    visualization_msgs::msg::MarkerArray markers;
    // Clear text left by older versions on this topic, then republish the environment.
    visualization_msgs::msg::Marker clear;
    clear.header.frame_id = "world";
    clear.header.stamp = node_->now();
    clear.action = clear.DELETEALL;
    markers.markers.push_back(clear);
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
    markers.markers.push_back(rim);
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
    markers.markers.push_back(ceiling);
    marker_publisher_->publish(markers);
}
}  // namespace ludo_player
