#include <ludo_player/scene.hpp>
#include <ludo_player/box_collision.hpp>
#include <ludo_player/transfer_floor.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <future>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <Eigen/Geometry>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <moveit/collision_detection/collision_matrix.hpp>
#include <moveit/kinematic_constraints/kinematic_constraint.hpp>
#include <moveit/planning_scene/planning_scene.hpp>
#include <yaml-cpp/yaml.h>

namespace ludo_player
{
namespace
{
constexpr bool DISABLE_CEILING_COLLISIONS = false;
constexpr double CEILING_HEIGHT = 0.38;
constexpr double CEILING_SIZE = 1.0;
constexpr double CEILING_THICKNESS = 0.2;
constexpr double CEILING_MIN_Y = 0.01425;
constexpr double PIECE_COLLISION_EXTRA_HEIGHT = 0.005;
// Separate the colored overlay from the collision surface to prevent flickering.
constexpr double BOX_EXTENSION_VISUAL_OFFSET = 0.0001;

std::vector<geometry_msgs::msg::Point> box_extension_triangles(
    const moveit_msgs::msg::CollisionObject& box, double rim_height)
{
    std::vector<geometry_msgs::msg::Point> result;
    for (const auto& mesh : box.meshes)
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
            const Eigen::Vector3d offset = normal.normalized() * BOX_EXTENSION_VISUAL_OFFSET;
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
    object.primitives[0].dimensions = {PIECE_HEIGHT + PIECE_COLLISION_EXTRA_HEIGHT, PIECE_RADIUS};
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
    ceiling.pose.position.y = CEILING_MIN_Y + CEILING_SIZE / 2;
    ceiling.pose.position.z = CEILING_HEIGHT + CEILING_THICKNESS / 2;
    ceiling.pose.orientation.w = 1.0;
    ceiling.primitives.resize(1);
    ceiling.primitives[0].type = shape_msgs::msg::SolidPrimitive::BOX;
    ceiling.primitives[0].dimensions = {CEILING_SIZE, CEILING_SIZE, CEILING_THICKNESS};
    std::vector<moveit_msgs::msg::CollisionObject> objects;
    if (!DISABLE_CEILING_COLLISIONS || !interface_.getObjects({ceiling.id}).empty())
        objects.push_back(ceiling);
    for (const auto& [name, object] : interface_.getObjects({TRANSFER_FLOOR_ID}))
    {
        auto removal = object;
        removal.operation = removal.REMOVE;
        objects.push_back(removal);
    }
    if (!objects.empty() && !interface_.applyCollisionObjects(objects))
        throw std::runtime_error("Could not initialize the collision ceiling.");
    if (!objects.empty())
        ++revision_;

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
    // The whole bowl, including its extension, checks only the final arm sections.
    collisions.setDefaultEntry("ludo_box", false);
    collisions.setEntry("ludo_box", std::vector<std::string>{"link1", "link2", "link3"}, true);
    collisions.setEntry("ludo_box", std::vector<std::string>{
        "link4", "link5", "gripper_left_link", "gripper_right_link",
        "gripper_left_pad", "gripper_right_pad"}, false);
    // The separate tall arc is enabled only for the pads during transfer.
    collisions.setEntry(BOX_EXTENSION_ID, true);
    collisions.setDefaultEntry(BOX_EXTENSION_ID, true);
    moveit_msgs::msg::PlanningScene update;
    update.is_diff = true;
    collisions.getMessage(update.allowed_collision_matrix);
    if (!interface_.applyPlanningScene(update))
        throw std::runtime_error("Could not configure robot collision permissions.");
    ++revision_;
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
    // Retry any interrupted contact scope before another request can plan or move.
    restore_collisions();
    try
    {
        const auto rectangles = YAML::LoadFile(box_yaml_)["rectangles"];
        const auto base = box_corners(rectangles["box_base"], "box_base");
        const auto tip = box_corners(rectangles["box_tip"], "box_tip");
        auto mid = base;
        if (rectangles["box_mid"])
            mid = box_corners(rectangles["box_mid"], "box_mid");
        else
            for (std::size_t index = 0; index < mid.size(); ++index)
            {
                mid[index].x = (base[index].x + tip[index].x) / 2;
                mid[index].y = (base[index].y + tip[index].y) / 2;
                mid[index].z = (base[index].z + tip[index].z) / 2;
            }
        const auto geometry = YAML::Dump(rectangles);
        if (geometry == box_geometry_)
            return;
        const auto box = make_box_collision(base, mid, tip);
        const auto extension = make_box_extension_collision(tip, DICE_RELEASE_CORNERS);
        auto short_extension = box_extension_triangles(box, tip.front().z);
        moveit_msgs::msg::ObjectColor extension_color;
        extension_color.id = BOX_EXTENSION_ID;
        extension_color.color.r = 1.0;
        extension_color.color.g = 0.45;
        extension_color.color.b = 0.05;
        extension_color.color.a = 0.5;
        moveit_msgs::msg::Constraints containment;
        containment.name = "dice_above_bowl";
        containment.position_constraints.resize(1);
        auto& position = containment.position_constraints.front();
        position.header.frame_id = "world";
        position.link_name = "piece_grasp_frame";
        position.weight = 1.0;
        position.constraint_region.meshes.push_back(make_box_containment_mesh(tip, base.front().z, CEILING_HEIGHT));
        position.constraint_region.mesh_poses.resize(1);
        position.constraint_region.mesh_poses.front().orientation.w = 1.0;
        if (!interface_.applyCollisionObjects({box, extension}, {extension_color}))
            throw std::runtime_error("MoveIt rejected the box walls.");
        box_extension_triangles_ = std::move(short_extension);
        dice_transfer_constraints_ = std::move(containment);
        ++revision_;
        box_geometry_ = geometry;
        const auto& first = mid[DICE_RELEASE_CORNERS[0]];
        const auto& second = mid[DICE_RELEASE_CORNERS[1]];
        auto release = first;
        // Every edge midpoint is a tangent point on the inscribed curve.
        release.x = (first.x + second.x) / 2;
        release.y = (first.y + second.y) / 2;
        dice_release_position_ = release;
        box_tip_outline_ = sample_box_circle(tip);
        for (auto& point : box_tip_outline_)
            point.z += BOX_TOP_CLEARANCE;
        box_tip_outline_.push_back(box_tip_outline_.front());
        publish_environment();
        RCLCPP_INFO(node_->get_logger(), "Loaded lofted box walls from %s: %.1f mm outward, %.1f mm inward.",
                    box_yaml_.c_str(), BOX_OUTWARD_THICKNESS * 1000, BOX_INWARD_THICKNESS * 1000);
    }
    catch (const YAML::Exception& error)
    {
        throw std::runtime_error("Cannot load box collisions from " + box_yaml_ + ": " + error.what());
    }
}

geometry_msgs::msg::Point Scene::dice_release_position(double release_height) const
{
    if (!dice_release_position_)
        throw std::runtime_error("Load the box_mid geometry before rolling dice.");
    auto result = *dice_release_position_;
    result.z = release_height;
    return result;
}

const moveit_msgs::msg::Constraints& Scene::dice_transfer_constraints() const
{
    if (dice_transfer_constraints_.position_constraints.empty())
        throw std::runtime_error("Load the bowl geometry before planning a dice transfer.");
    return dice_transfer_constraints_;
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
    pieces_.clear();
    attached_.reset();
    saved_collision_matrix_.reset();
    ++revision_;
}

planning_scene::PlanningScenePtr Scene::snapshot(const moveit::core::RobotModelConstPtr& model) const
{
    auto request = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
    request->components.components = moveit_msgs::msg::PlanningSceneComponents::SCENE_SETTINGS |
        moveit_msgs::msg::PlanningSceneComponents::ROBOT_STATE |
        moveit_msgs::msg::PlanningSceneComponents::ROBOT_STATE_ATTACHED_OBJECTS |
        moveit_msgs::msg::PlanningSceneComponents::WORLD_OBJECT_GEOMETRY |
        moveit_msgs::msg::PlanningSceneComponents::OCTOMAP |
        moveit_msgs::msg::PlanningSceneComponents::TRANSFORMS |
        moveit_msgs::msg::PlanningSceneComponents::ALLOWED_COLLISION_MATRIX |
        moveit_msgs::msg::PlanningSceneComponents::LINK_PADDING_AND_SCALING |
        moveit_msgs::msg::PlanningSceneComponents::OBJECT_COLORS;
    auto future = scene_client_->async_send_request(request);
    if (future.wait_for(std::chrono::seconds(5)) != std::future_status::ready)
    {
        scene_client_->remove_pending_request(future);
        throw std::runtime_error("Could not read the planning scene.");
    }
    auto result = std::make_shared<planning_scene::PlanningScene>(model);
    if (!result->setPlanningSceneMsg(future.get()->scene))
        throw std::runtime_error("Could not construct the planning scene snapshot.");
    return result;
}

planning_scene::PlanningScenePtr Scene::piece_scene(
    const moveit::core::RobotModelConstPtr& model,
    const std::vector<msg::DetectedPiece>& detections,
    const std::vector<geometry_msgs::msg::Pose>& corrected_centers,
    const std::optional<Eigen::Isometry3d>& piece_transfer) const
{
    if (held_piece())
        throw std::invalid_argument("Place the held piece before updating the detected pieces.");
    if (saved_collision_matrix_)
        throw std::runtime_error("Restore collision permissions before updating the detected pieces.");
    auto result = snapshot(model)->diff();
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
    return result;
}

void Scene::apply_task_scene(const moveit_msgs::msg::PlanningScene& update)
{
    auto changes = update;
    changes.robot_state.joint_state = sensor_msgs::msg::JointState();
    changes.robot_state.multi_dof_joint_state = sensor_msgs::msg::MultiDOFJointState();
    changes.robot_state.is_diff = true;
    if (!interface_.applyPlanningScene(changes))
        throw std::runtime_error("MoveIt rejected a task planning-scene update.");
    ++revision_;

    std::map<std::string, moveit_msgs::msg::CollisionObject> pieces;
    if (update.is_diff)
        for (const auto& object : pieces_)
            pieces[object.id] = object;
    else
        attached_.reset();
    for (const auto& attachment : changes.robot_state.attached_collision_objects)
    {
        const auto& name = attachment.object.id;
        if (!is_piece(name))
            continue;
        if (attachment.object.operation == attachment.object.REMOVE)
        {
            if (attached_ && attached_->object.id == name)
                attached_.reset();
        }
        else
        {
            attached_ = attachment;
            // Keep the last world pose; the attachment pose is expressed in the grasp frame.
            if (pieces.count(name) == 0)
                pieces[name] = attachment.object;
        }
    }
    for (const auto& object : changes.world.collision_objects)
    {
        if (!is_piece(object.id))
            continue;
        if (object.operation == object.REMOVE)
        {
            if (!attached_ || attached_->object.id != object.id)
                pieces.erase(object.id);
        }
        else
            pieces[object.id] = object;
    }
    pieces_.clear();
    for (const auto& [name, object] : pieces)
        pieces_.push_back(object);
}

void Scene::allow_contact(const std::vector<std::string>& link_names, bool all_pieces)
{
    std::vector<std::string> objects;
    for (const auto& object : pieces_)
    {
        objects.push_back(object.id);
        if (!all_pieces)
            break;
    }
    set_collision_permissions(objects, link_names, true);
}

void Scene::set_collision_permissions(const std::vector<std::string>& object_ids,
                                      const std::vector<std::string>& link_names, bool allowed)
{
    if (saved_collision_matrix_)
        throw std::runtime_error("Contact permissions have not been restored.");
    if (object_ids.empty())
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
    for (const auto& object : object_ids)
        editable_matrix.setEntry(object, link_names, allowed);
    moveit_msgs::msg::PlanningScene scene_update;
    scene_update.is_diff = true;
    editable_matrix.getMessage(scene_update.allowed_collision_matrix);
    // Keep the backup even if applying the change fails after reaching MoveIt.
    saved_collision_matrix_ = original_matrix;
    if (!interface_.applyPlanningScene(scene_update))
        throw std::runtime_error("Could not update collision permissions.");
    ++revision_;
}

void Scene::with_bowl_collisions_disabled(const std::vector<std::string>& robot_links,
                                         const std::function<void()>& operation)
{
    if (saved_collision_matrix_)
        throw std::runtime_error("Contact permissions have not been restored.");
    try
    {
        set_collision_permissions({"ludo_box", BOX_EXTENSION_ID}, robot_links, true);
        operation();
    }
    catch (...)
    {
        restore_collisions();
        throw;
    }
    restore_collisions();
}

void Scene::with_long_bowl_extension(const std::function<void()>& operation)
{
    if (saved_collision_matrix_)
        throw std::runtime_error("Contact permissions have not been restored.");
    try
    {
        set_collision_permissions({BOX_EXTENSION_ID}, {"gripper_left_pad", "gripper_right_pad"}, false);
        operation();
    }
    catch (...)
    {
        restore_collisions();
        throw;
    }
    restore_collisions();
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
    ++revision_;
}

bool Scene::trajectory_is_collision_free(const robot_trajectory::RobotTrajectory& trajectory,
                                        const planning_scene::PlanningSceneConstPtr& scene,
                                        const moveit_msgs::msg::Constraints* constraints) const
{
    if (trajectory.empty() || !scene)
        throw std::invalid_argument("Trajectory collision checking needs a scene and nonempty trajectory.");
    moveit_msgs::msg::RobotTrajectory message;
    trajectory.getRobotTrajectoryMsg(message);
    const auto& names = message.joint_trajectory.joint_names;
    const auto& points = message.joint_trajectory.points;
    if (names.empty() || points.empty())
        throw std::invalid_argument("Trajectory collision checking needs joint waypoints.");
    moveit::core::RobotState sample(trajectory.getFirstWayPoint());
    kinematic_constraints::KinematicConstraintSet containment(scene->getRobotModel());
    if (constraints && !containment.add(*constraints, scene->getTransforms()))
        throw std::invalid_argument("Could not configure trajectory path constraints.");
    std::vector<const moveit::core::AttachedBody*> attachments;
    scene->getCurrentState().getAttachedBodies(attachments);
    for (const auto* attachment : attachments)
        if (!sample.hasAttachedBody(attachment->getName()))
            throw std::runtime_error("A carried object is missing from the trajectory collision check.");
    const auto collision_free = [&](const std::vector<double>& positions, double time) {
        if (positions.size() != names.size())
            throw std::invalid_argument("Trajectory waypoint dimensions do not match its joints.");
        sample.setVariablePositions(names, positions);
        sample.update();
        if (constraints && !containment.decide(sample).satisfied)
        {
            RCLCPP_WARN(node_->get_logger(), "Held dice would leave the bowl at %.3f seconds.", time);
            return false;
        }
        if (!scene->isStateColliding(sample, trajectory.getGroupName()))
            return true;
        RCLCPP_WARN(node_->get_logger(), "Planned trajectory collides at %.3f seconds.", time);
        return false;
    };
    if (!collision_free(points.front().positions, rclcpp::Duration(points.front().time_from_start).seconds()))
        return false;
    for (std::size_t index = 1; index < points.size(); ++index)
    {
        const auto& first = points[index - 1];
        const auto& last = points[index];
        const double start = rclcpp::Duration(first.time_from_start).seconds();
        const double duration = rclcpp::Duration(last.time_from_start).seconds() - start;
        if (duration <= 0.0 || first.positions.size() != names.size() || last.positions.size() != names.size())
            throw std::invalid_argument("Trajectory waypoints need matching joints and increasing times.");
        const bool velocities = first.velocities.size() == names.size() && last.velocities.size() == names.size();
        const bool accelerations = velocities && first.accelerations.size() == names.size() &&
                                   last.accelerations.size() == names.size();
        const int steps = std::max(1, static_cast<int>(std::ceil(duration / 0.005)));
        std::vector<double> positions(names.size());
        for (int step = 1; step <= steps; ++step)
        {
            const double u = static_cast<double>(step) / steps;
            for (std::size_t joint = 0; joint < names.size(); ++joint)
            {
                const double c0 = first.positions[joint];
                const double delta = last.positions[joint] - c0;
                if (!velocities)
                {
                    positions[joint] = c0 + delta * u;
                    continue;
                }
                const double c1 = first.velocities[joint] * duration;
                const double end_velocity = last.velocities[joint] * duration;
                if (!accelerations)
                {
                    const double c2 = 3 * delta - 2 * c1 - end_velocity;
                    const double c3 = -2 * delta + c1 + end_velocity;
                    positions[joint] = c0 + u * (c1 + u * (c2 + u * c3));
                    continue;
                }
                const double c2 = first.accelerations[joint] * duration * duration / 2;
                const double d0 = delta - c1 - c2;
                const double d1 = end_velocity - c1 - 2 * c2;
                const double d2 = last.accelerations[joint] * duration * duration - 2 * c2;
                const double c3 = 10 * d0 - 4 * d1 + d2 / 2;
                const double c4 = -15 * d0 + 7 * d1 - d2;
                const double c5 = 6 * d0 - 3 * d1 + d2 / 2;
                positions[joint] = c0 + u * (c1 + u * (c2 + u * (c3 + u * (c4 + u * c5))));
            }
            if (!collision_free(positions, start + duration * u))
                return false;
        }
    }
    return true;
}

void Scene::publish_environment()
{
    visualization_msgs::msg::MarkerArray markers;
    // Mark the saved rim's XY curve at the top of the first extension.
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
    visualization_msgs::msg::Marker extension;
    // Highlight the short extension; the tall arc has its own object color.
    const auto& extension_points = box_extension_triangles_;
    extension.header = rim.header;
    extension.ns = "box_extension";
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
    ceiling.pose.position.y = CEILING_MIN_Y + CEILING_SIZE / 2;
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
