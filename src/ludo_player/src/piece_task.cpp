#include <ludo_player/piece_mover.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <moveit/robot_state/conversions.hpp>
#include <moveit/task_constructor/container.h>
#include <moveit/task_constructor/solvers/joint_interpolation.h>
#include <moveit/task_constructor/solvers/pipeline_planner.h>
#include <moveit/task_constructor/stages/fixed_state.h>
#include <moveit/task_constructor/stages/modify_planning_scene.h>
#include <moveit/task_constructor/stages/move_to.h>
#include <moveit/task_constructor/stages/predicate_filter.h>
#include <moveit/task_constructor/task.h>

namespace ludo_player
{
namespace mtc = moveit::task_constructor;

struct PieceMover::PreparedPiece
{
    mtc::Task task{"piece_move", false};
    planning_scene::PlanningScenePtr initial_scene;
    std::size_t scene_revision = 0;
    std::map<const mtc::Stage*, double> gripper_scalings;
    bool just_move_to = false;
    bool has_destination = false;
};

namespace
{
srv::MovePiece::Request move_request(const srv::PlanPiece::Request& request)
{
    srv::MovePiece::Request result;
    result.pickup_position = request.pickup_position;
    result.lifted_position = request.lifted_position;
    result.pickup_bend = request.pickup_bend;
    result.lifted_bend = request.lifted_bend;
    result.joint_offsets = request.joint_offsets;
    result.just_move_to = request.just_move_to;
    result.has_destination = request.has_destination;
    result.destination_position = request.destination_position;
    result.lifted_destination_position = request.lifted_destination_position;
    result.destination_bend = request.destination_bend;
    result.lifted_destination_bend = request.lifted_destination_bend;
    result.destination_joint_offsets = request.destination_joint_offsets;
    result.pieces = request.pieces;
    return result;
}

// Container and filter solutions wrap the actual, ordered motion/scene steps.
void visit_steps(const mtc::SolutionBase& solution,
                 const std::function<void(const mtc::SubTrajectory&)>& visit)
{
    if (const auto* sequence = dynamic_cast<const mtc::SolutionSequence*>(&solution))
        for (const auto* child : sequence->solutions())
            visit_steps(*child, visit);
    else if (const auto* wrapped = dynamic_cast<const mtc::WrappedSolution*>(&solution))
        visit_steps(*wrapped->wrapped(), visit);
    else if (const auto* step = dynamic_cast<const mtc::SubTrajectory*>(&solution))
        visit(*step);
    else
        throw std::runtime_error("Unsupported task solution type.");
}

bool same_environment(const planning_scene::PlanningScene& first,
                       const planning_scene::PlanningScene& second)
{
    moveit_msgs::msg::PlanningScene a, b;
    first.getPlanningSceneMsg(a);
    second.getPlanningSceneMsg(b);
    return a.world == b.world && a.allowed_collision_matrix == b.allowed_collision_matrix &&
           a.fixed_frame_transforms == b.fixed_frame_transforms &&
           a.link_padding == b.link_padding && a.link_scale == b.link_scale &&
           a.robot_state.attached_collision_objects == b.robot_state.attached_collision_objects;
}

void require_start_state(const moveit::core::RobotState& actual,
                         const moveit::core::RobotState& expected, double angular_tolerance)
{
    for (const auto* group_name : {"arm", "gripper"})
        for (const auto* joint : expected.getRobotModel()->getJointModelGroup(group_name)->getActiveJointModels())
        {
            const double tolerance = joint->getType() == moveit::core::JointModel::PRISMATIC ?
                0.001 : angular_tolerance;
            if (joint->distance(actual.getJointPositions(joint), expected.getJointPositions(joint)) > tolerance)
                throw std::runtime_error("Robot moved since planning; prepare the piece move again.");
        }
}
}  // namespace

std::string PieceMover::prepare_piece(const srv::MovePiece::Request& request)
{
    if (scene_.held_piece())
        throw std::invalid_argument("Place the held piece before starting another movement.");
    if (!request.just_move_to && request.pieces.empty())
        throw std::invalid_argument("Pickup requires a camera snapshot with the selected piece first.");
    if (!request.just_move_to && default_joints_.empty())
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    const auto& pickup = request.pickup_position;
    const auto& lifted = request.lifted_position;
    const auto& release = request.has_destination ? request.destination_position : pickup;
    const auto& lifted_destination = request.has_destination ? request.lifted_destination_position : lifted;
    for (const auto& point : {pickup, lifted, release, lifted_destination})
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
            throw std::invalid_argument("Pickup and destination positions must contain finite world coordinates.");
    if (std::hypot(pickup.x - lifted.x, pickup.y - lifted.y) > 1e-9 || lifted.z <= pickup.z)
        throw std::invalid_argument("The lifted position must be vertically above the pickup position.");
    if (std::hypot(release.x - lifted_destination.x, release.y - lifted_destination.y) > 1e-9 ||
        lifted_destination.z <= release.z)
        throw std::invalid_argument("The lifted destination must be vertically above the release position.");
    const auto current = arm_interface_.getCurrentState(2.0);
    if (!current)
        throw std::runtime_error("Current robot state is unavailable.");

    const auto pickup_joint_radians = arm_target(pickup, request.joint_offsets, request.pickup_bend);
    const auto lifted_joint_radians = arm_target(lifted, request.joint_offsets, request.lifted_bend);
    auto transfer_lift_joint_radians = pickup_joint_radians;
    for (auto& [name, position] : transfer_lift_joint_radians)
        position += TRANSFER_LIFT_FRACTION * (lifted_joint_radians.at(name) - position);
    const auto release_joint_radians = request.has_destination ?
        arm_target(release, request.destination_joint_offsets, request.destination_bend) : pickup_joint_radians;
    const auto destination_lift_joint_radians = request.has_destination ?
        arm_target(lifted_destination, request.destination_joint_offsets, request.lifted_destination_bend) : lifted_joint_radians;

    auto prepared = std::make_shared<PreparedPiece>();
    const auto model = arm_interface_.getRobotModel();
    prepared->task.setRobotModel(model);
    prepared->scene_revision = scene_.revision();
    prepared->just_move_to = request.just_move_to;
    prepared->has_destination = request.has_destination;
    if (request.pieces.empty())
        prepared->initial_scene = scene_.snapshot(model)->diff();
    else
    {
        auto pieces = request.pieces;
        auto& first = pieces.front();
        if (std::hypot(pickup.x - first.base.point.x, pickup.y - first.base.point.y) > 1e-9)
            throw std::invalid_argument("The first snapshot piece must match the pickup position.");
        first.grasp_height = pickup.z - first.base.point.z;
        first.bend = request.pickup_bend;
        first.joint_offsets = request.joint_offsets;
        std::vector<geometry_msgs::msg::Pose> poses;
        for (const auto& piece : pieces)
            poses.push_back(corrected_piece_pose(piece));
        std::optional<Eigen::Isometry3d> transfer;
        if (request.has_destination)
        {
            moveit::core::RobotState state(model);
            state.setToDefaultValues();
            state.setVariablePositions(pickup_joint_radians);
            state.update();
            const Eigen::Isometry3d pickup_grasp = state.getGlobalLinkTransform("piece_grasp_frame");
            state.setVariablePositions(release_joint_radians);
            state.update();
            transfer = state.getGlobalLinkTransform("piece_grasp_frame") * pickup_grasp.inverse();
        }
        prepared->initial_scene = scene_.piece_scene(model, pieces, poses, transfer);
    }
    // Snapshot and all MTC scene changes remain private until execute_piece().
    auto& start_state = prepared->initial_scene->getCurrentStateNonConst();
    start_state.setVariablePositions(current->getVariablePositions());
    start_state.update();
    auto starting_scene_generator = std::make_unique<mtc::stages::FixedState>("Starting scene");
    starting_scene_generator->setState(prepared->initial_scene);
    prepared->task.add(std::move(starting_scene_generator));

    const auto add_arm_propagator = [&](mtc::ContainerBase& container, const std::string& name,
                                        const std::map<std::string, double>& joint_radians, double velocity_scaling,
                                        std::optional<double> acceleration_scaling = std::nullopt) {
        auto planner = std::make_shared<mtc::solvers::PipelinePlanner>(node_);
        planner->setMaxVelocityScalingFactor(velocity_scaling);
        planner->setMaxAccelerationScalingFactor(acceleration_scaling.value_or(velocity_scaling));
        planner->setProperty("num_planning_attempts", 10u);
        auto arm_move_propagator = std::make_unique<mtc::stages::MoveTo>(name, planner);
        arm_move_propagator->setGroup("arm");
        arm_move_propagator->setGoal(joint_radians);
        arm_move_propagator->setTimeout(10.0);
        arm_move_propagator->restrictDirection(mtc::stages::MoveTo::FORWARD);
        auto collision_check_wrapper = std::make_unique<mtc::stages::PredicateFilter>(name, std::move(arm_move_propagator));
        collision_check_wrapper->setPredicate([this](const mtc::SolutionBase& solution, std::string& comment) {
            const auto& step = dynamic_cast<const mtc::SubTrajectory&>(solution);
            if (!step.trajectory() || step.trajectory()->empty())
            {
                comment = "Planned segment has no waypoints.";
                return false;
            }
            if (!scene_.trajectory_is_collision_free(*step.trajectory(), step.start()->scene()))
            {
                comment = "Controller interpolation collides.";
                return false;
            }
            return true;
        });
        container.insert(std::move(collision_check_wrapper));
    };
    const auto add_gripper_propagator = [&](const std::string& name, const std::string& posture, double scaling) {
        auto planner = std::make_shared<mtc::solvers::JointInterpolationPlanner>();
        planner->setMaxVelocityScalingFactor(scaling);
        planner->setMaxAccelerationScalingFactor(scaling);
        auto gripper_move_propagator = std::make_unique<mtc::stages::MoveTo>(name, planner);
        gripper_move_propagator->setGroup("gripper");
        gripper_move_propagator->setGoal(posture);
        gripper_move_propagator->setTimeout(5.0);
        gripper_move_propagator->restrictDirection(mtc::stages::MoveTo::FORWARD);
        prepared->gripper_scalings[gripper_move_propagator.get()] = scaling;
        prepared->task.add(std::move(gripper_move_propagator));
    };
    auto& task_container = *prepared->task.stages();
    const auto collision_matrix = prepared->initial_scene->getAllowedCollisionMatrix();
    if (!request.pieces.empty())
    {
        auto contact_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Allow gripper contact");
        contact_propagator->allowCollisions("ludo_piece_0", gripper_interface_.getLinkNames(), true);
        prepared->task.add(std::move(contact_propagator));
    }
    add_gripper_propagator("Open gripper", "piece_open", 0.3);
    add_arm_propagator(task_container, "Approach pickup", lifted_joint_radians, 0.3);
    add_arm_propagator(task_container, "Lower to pickup", pickup_joint_radians, 0.01);
    if (!request.just_move_to)
    {
        add_gripper_propagator("Close gripper", "close", 0.3);
        auto attach_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Attach piece");
        attach_propagator->setCallback([links = gripper_interface_.getLinkNames()](const auto& scene, const auto&) {
            moveit_msgs::msg::AttachedCollisionObject object;
            object.link_name = "piece_grasp_frame";
            object.touch_links = links;
            object.object.id = "ludo_piece_0";
            object.object.operation = object.object.ADD;
            if (!scene->processAttachedCollisionObjectMsg(object))
                throw std::runtime_error("Could not attach the planned piece.");
        });
        prepared->task.add(std::move(attach_propagator));
        auto transfer = std::make_unique<mtc::Fallbacks>("Transfer piece");
        if (request.has_destination)
        {
            auto short_path = std::make_unique<mtc::SerialContainer>("Short transfer");
            add_arm_propagator(*short_path, "Lift 30%", transfer_lift_joint_radians, SLOW_ARM_SCALING);
            add_arm_propagator(*short_path, "Move to destination", release_joint_radians,
                               TRANSFER_VELOCITY_SCALING, TRANSFER_VELOCITY_SCALING);
            transfer->insert(std::move(short_path));
        }
        auto high_path = std::make_unique<mtc::SerialContainer>("High transfer");
        add_arm_propagator(*high_path, "Lift from pickup", lifted_joint_radians, FAST_ARM_SCALING);
        if (request.has_destination)
            add_arm_propagator(*high_path, "Move above destination", destination_lift_joint_radians, FAST_ARM_SCALING);
        add_arm_propagator(*high_path, request.has_destination ? "Lower to destination" : "Return to pickup",
                           release_joint_radians, SLOW_ARM_SCALING);
        transfer->insert(std::move(high_path));
        prepared->task.add(std::move(transfer));
        add_gripper_propagator("Release piece slowly", "piece_open_half", 0.05);
        auto detach_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Place piece");
        detach_propagator->detachObject("ludo_piece_0", "piece_grasp_frame");
        prepared->task.add(std::move(detach_propagator));
        add_gripper_propagator("Open gripper after placement", "piece_open", 0.3);
        add_arm_propagator(task_container, "Lift after release", destination_lift_joint_radians, FAST_ARM_SCALING);
        add_arm_propagator(task_container, "Default pose", default_joints_, 1.0);
    }
    auto restore_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Restore piece collisions");
    restore_propagator->setCallback([collision_matrix](const auto& scene, const auto&) {
        scene->getAllowedCollisionMatrixNonConst() = collision_matrix;
    });
    prepared->task.add(std::move(restore_propagator));
    RCLCPP_INFO(node_->get_logger(), "Planning complete piece task before execution.");
    if (prepared->task.plan(1) != moveit::core::MoveItErrorCode::SUCCESS || prepared->task.solutions().empty())
    {
        std::ostringstream explanation;
        prepared->task.explainFailure(explanation);
        throw std::runtime_error("No complete pick-and-place plan. " + explanation.str());
    }
    const auto id = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                    "-" + std::to_string(++next_plan_id_);
    // Retain ownership of the task: its solution points into its stage graph.
    prepared_pieces_[id] = std::move(prepared);
    return id;
}

srv::PlanPiece::Response PieceMover::plan_piece(const srv::PlanPiece::Request& request)
{
    srv::PlanPiece::Response response;
    response.plan_id = prepare_piece(move_request(request));
    response.success = true;
    response.message = "Complete piece task planned; robot has not moved.";
    return response;
}

srv::ExecutePiece::Response PieceMover::execute_piece(const srv::ExecutePiece::Request& request)
{
    const auto found = prepared_pieces_.find(request.plan_id);
    if (found == prepared_pieces_.end())
        throw std::invalid_argument("Unknown or expired piece plan. Plan the move again.");
    auto prepared = found->second;
    prepared_pieces_.erase(found); // A prepared task can only be executed once.
    if (scene_.revision() != prepared->scene_revision)
        throw std::runtime_error("Scene changed since planning; prepare the piece move again.");
    const auto live = scene_.snapshot(arm_interface_.getRobotModel());
    if (!same_environment(*live, *prepared->initial_scene->getParent()))
        throw std::runtime_error("Environment changed since planning; prepare the piece move again.");
    const auto current = arm_interface_.getCurrentState(2.0);
    if (!current)
        throw std::runtime_error("Current robot state is unavailable.");
    require_start_state(*current, prepared->initial_scene->getCurrentState(),
        node_->get_parameter_or<double>("trajectory_execution.allowed_start_tolerance", std::acos(-1.0) / 180));
    prepared_pieces_.clear();
    moveit_msgs::msg::PlanningScene initial;
    prepared->initial_scene->getPlanningSceneDiffMsg(initial);
    scene_.apply_task_scene(initial);
    try
    {
        visit_steps(*prepared->task.solutions().front(), [&](const mtc::SubTrajectory& step) {
            if (dynamic_cast<const mtc::stages::FixedState*>(step.creator()))
                return;
            RCLCPP_INFO(node_->get_logger(), "Execute: %s", step.creator()->name().c_str());
            const auto trajectory = step.trajectory();
            if (trajectory && !trajectory->empty())
            {
                const auto gripper = prepared->gripper_scalings.find(step.creator());
                if (gripper != prepared->gripper_scalings.end() && gripper->second < 0.3)
                    move_gripper_gradually(
                        trajectory->getFirstWayPoint().getVariablePosition("gripper_left_joint"),
                        trajectory->getLastWayPoint().getVariablePosition("gripper_left_joint"), gripper->second);
                else
                {
                    moveit::planning_interface::MoveGroupInterface::Plan plan;
                    moveit::core::robotStateToRobotStateMsg(trajectory->getFirstWayPoint(), plan.start_state);
                    trajectory->getRobotTrajectoryMsg(plan.trajectory);
                    auto& interface = gripper != prepared->gripper_scalings.end() ? gripper_interface_ : arm_interface_;
                    if (interface.execute(plan) != moveit::core::MoveItErrorCode::SUCCESS)
                        throw std::runtime_error(step.creator()->name() + ": execution failed.");
                }
            }
            else
            {
                moveit_msgs::msg::PlanningScene update;
                step.end()->scene()->getPlanningSceneDiffMsg(update);
                scene_.apply_task_scene(update);
            }
        });
    }
    catch (...)
    {
        try
        {
            moveit_msgs::msg::PlanningScene cleanup;
            cleanup.is_diff = true;
            cleanup.robot_state.is_diff = true;
            prepared->initial_scene->getAllowedCollisionMatrix().getMessage(cleanup.allowed_collision_matrix);
            scene_.apply_task_scene(cleanup);
        }
        catch (const std::exception& error)
        {
            RCLCPP_ERROR(node_->get_logger(), "Could not restore task collision permissions: %s", error.what());
        }
        throw;
    }
    srv::ExecutePiece::Response response;
    response.success = true;
    response.message = prepared->just_move_to ? "Robot moved to pickup position." :
        prepared->has_destination ? "Piece moved to destination." : "Pickup-and-return motion sequence completed.";
    return response;
}

srv::MovePiece::Response PieceMover::move_piece(const srv::MovePiece::Request& request)
{
    srv::ExecutePiece::Request execution;
    execution.plan_id = prepare_piece(request);
    const auto executed = execute_piece(execution);
    srv::MovePiece::Response response;
    response.success = executed.success;
    response.message = executed.message;
    return response;
}
}  // namespace ludo_player
