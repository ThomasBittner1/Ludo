#include <ludo_player/piece_mover.hpp>
#include <ludo_player/box_collision.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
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
#include <moveit/task_constructor/task.h>

namespace ludo_player
{
namespace mtc = moveit::task_constructor;

struct PieceMover::MotionTask
{
    MotionTask(const rclcpp::Node::SharedPtr& node, const std::string& name)
        : task(name, false), node(node)
    {
    }

    mtc::Task task;
    rclcpp::Node::SharedPtr node;
    planning_scene::PlanningScenePtr initial_scene;
    std::size_t scene_revision = 0;
    std::map<const mtc::Stage*, double> gripper_velocity_scalings;
    bool move_to_pickup_only = false;

    mtc::stages::MoveTo* add_arm_propagator(mtc::ContainerBase& container, const std::string& name,
                                         const std::map<std::string, double>& joint_radians, double velocity_scaling,
                                         std::optional<double> acceleration_scaling = std::nullopt)
    {
        auto planner = std::make_shared<mtc::solvers::PipelinePlanner>(node);
        planner->setMaxVelocityScalingFactor(velocity_scaling);
        planner->setMaxAccelerationScalingFactor(acceleration_scaling.value_or(velocity_scaling));
        planner->setProperty("num_planning_attempts", 10u);
        auto arm_move_propagator = std::make_unique<mtc::stages::MoveTo>(name, planner);
        arm_move_propagator->setGroup("arm");
        arm_move_propagator->setGoal(joint_radians);
        arm_move_propagator->setTimeout(10.0);
        arm_move_propagator->restrictDirection(mtc::stages::MoveTo::FORWARD);
        auto* stage = arm_move_propagator.get();
        container.insert(std::move(arm_move_propagator));
        return stage;
    }

    void add_gripper_propagator(const std::string& name, const std::string& pose_name,
                                double velocity_scaling,
                                std::optional<double> acceleration_scaling = std::nullopt)
    {
        auto planner = std::make_shared<mtc::solvers::JointInterpolationPlanner>();
        planner->setMaxVelocityScalingFactor(velocity_scaling);
        planner->setMaxAccelerationScalingFactor(acceleration_scaling.value_or(velocity_scaling));
        auto gripper_move_propagator = std::make_unique<mtc::stages::MoveTo>(name, planner);
        gripper_move_propagator->setGroup("gripper");
        gripper_move_propagator->setGoal(pose_name);
        gripper_move_propagator->setTimeout(5.0);
        gripper_move_propagator->restrictDirection(mtc::stages::MoveTo::FORWARD);
        gripper_velocity_scalings[gripper_move_propagator.get()] = velocity_scaling;
        task.add(std::move(gripper_move_propagator));
    }
};

namespace
{
double dice_transfer_rotation(const mtc::SolutionBase& solution,
                              const mtc::Stage* lift, const mtc::Stage* transfer)
{
    double travel = 0.0;
    if (const auto* sequence = dynamic_cast<const mtc::SolutionSequence*>(&solution))
        for (const auto* child : sequence->solutions())
            travel += dice_transfer_rotation(*child, lift, transfer);
    else if (const auto* wrapped = dynamic_cast<const mtc::WrappedSolution*>(&solution))
        travel = dice_transfer_rotation(*wrapped->wrapped(), lift, transfer);
    else if (const auto* step = dynamic_cast<const mtc::SubTrajectory*>(&solution))
    {
        if (step->creator() != lift && step->creator() != transfer)
            return 0.0;
        const auto trajectory = step->trajectory();
        if (!trajectory || trajectory->empty())
            throw std::runtime_error("Dice transfer has no trajectory; refusing to start.");
        double previous = trajectory->getFirstWayPoint().getVariablePosition("joint1");
        for (std::size_t index = 0; index < trajectory->getWayPointCount(); ++index)
        {
            const double position = trajectory->getWayPoint(index).getVariablePosition("joint1");
            if (!std::isfinite(position))
                throw std::runtime_error("Dice transfer has an invalid joint1 trajectory; refusing to start.");
            // joint1 is bounded: do not wrap differences across +/- pi.
            travel += std::abs(position - previous);
            previous = position;
        }
    }
    else
        throw std::runtime_error("Unsupported task solution type.");
    return travel;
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

std::string PieceMover::prepare_piece(const srv::MovePiecePlan::Request& request)
{
    if (scene_.held_piece())
        throw std::invalid_argument("Place the held piece before starting another movement.");
    if (!request.move_to_pickup_only && request.pieces.empty())
        throw std::invalid_argument("Pickup requires a camera snapshot with the selected piece first.");
    if (!request.move_to_pickup_only && default_joints_.empty())
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    const auto& pickup = request.pickup_position;
    const auto& lifted = request.lifted_position;
    const auto& release = request.destination_position;
    const auto& lifted_destination = request.lifted_destination_position;
    for (const auto& point : {pickup, lifted})
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
            throw std::invalid_argument("Pickup and lifted positions must contain finite world coordinates.");
    if (std::hypot(pickup.x - lifted.x, pickup.y - lifted.y) > 1e-9 || lifted.z <= pickup.z)
        throw std::invalid_argument("The lifted position must be vertically above the pickup position.");
    if (!request.move_to_pickup_only)
    {
        for (const auto& point : {release, lifted_destination})
            if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
                throw std::invalid_argument("Destination and lifted destination must contain finite world coordinates.");
        if (std::hypot(release.x - lifted_destination.x, release.y - lifted_destination.y) > 1e-9 ||
            lifted_destination.z <= release.z)
            throw std::invalid_argument("The lifted destination must be vertically above the destination.");
    }
    const auto current = arm_interface_.getCurrentState(2.0);
    if (!current)
        throw std::runtime_error("Current robot state is unavailable.");

    const auto pickup_joint_radians = arm_target(pickup, request.joint_offsets, request.pickup_tilt_radians);
    const auto lifted_joint_radians = arm_target(lifted, request.joint_offsets, request.lifted_tilt_radians);
    auto transfer_lift_joint_radians = pickup_joint_radians;
    for (auto& [name, position] : transfer_lift_joint_radians)
        position += TRANSFER_LIFT_FRACTION * (lifted_joint_radians.at(name) - position);
    std::map<std::string, double> release_joint_radians;
    std::map<std::string, double> destination_lift_joint_radians;
    if (!request.move_to_pickup_only)
    {
        release_joint_radians = arm_target(release, request.destination_joint_offsets, request.destination_tilt_radians);
        destination_lift_joint_radians = arm_target(
            lifted_destination, request.destination_joint_offsets, request.lifted_destination_tilt_radians);
    }

    auto prepared = std::make_shared<MotionTask>(node_, "piece_move");
    const auto model = arm_interface_.getRobotModel();
    prepared->task.setRobotModel(model);
    prepared->scene_revision = scene_.revision();
    prepared->move_to_pickup_only = request.move_to_pickup_only;
    if (request.pieces.empty())
        prepared->initial_scene = scene_.snapshot(model)->diff();
    else
    {
        auto pieces = request.pieces;
        auto& first = pieces.front();
        if (std::hypot(pickup.x - first.base.point.x, pickup.y - first.base.point.y) > 1e-9)
            throw std::invalid_argument("The first snapshot piece must match the pickup position.");
        first.grasp_height = pickup.z - first.base.point.z;
        first.gripper_tilt_radians = request.pickup_tilt_radians;
        first.joint_offsets = request.joint_offsets;
        std::vector<geometry_msgs::msg::Pose> poses;
        for (const auto& piece : pieces)
            poses.push_back(corrected_piece_pose(piece));
        std::optional<Eigen::Isometry3d> transfer;
        if (!request.move_to_pickup_only)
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
    // Snapshot and all MTC scene changes remain private until move_piece_execute().
    auto& start_state = prepared->initial_scene->getCurrentStateNonConst();
    start_state.setVariablePositions(current->getVariablePositions());
    start_state.update();
    auto starting_scene_generator = std::make_unique<mtc::stages::FixedState>("Starting scene");
    starting_scene_generator->setState(prepared->initial_scene);
    prepared->task.add(std::move(starting_scene_generator));

    auto& main_container = *prepared->task.stages();
    if (!request.pieces.empty())
    {
        auto contact_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Allow gripper contact");
        contact_propagator->allowCollisions("ludo_piece_0", gripper_interface_.getLinkNames(), true);
        prepared->task.add(std::move(contact_propagator));
    }
    prepared->add_gripper_propagator("Open gripper", "piece_open", 0.3);
    prepared->add_arm_propagator(main_container, "Approach pickup", lifted_joint_radians, 0.3);
    prepared->add_arm_propagator(main_container, "Lower to pickup", pickup_joint_radians, 0.01);
    if (!request.move_to_pickup_only)
    {
        prepared->add_gripper_propagator("Close gripper", "close", 0.3);
        auto attach_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Attach piece");
        attach_propagator->attachObject("ludo_piece_0", "piece_grasp_frame");
        prepared->task.add(std::move(attach_propagator));
        auto transfer_fallbacks = std::make_unique<mtc::Fallbacks>("Transfer piece");
        auto short_path_container = std::make_unique<mtc::SerialContainer>("Short transfer");
        prepared->add_arm_propagator(*short_path_container, "Lift 30%", transfer_lift_joint_radians, 0.025);
        prepared->add_arm_propagator(*short_path_container, "Move to destination", release_joint_radians,
                                     0.1, 0.1);
        transfer_fallbacks->insert(std::move(short_path_container));
        auto high_path_container = std::make_unique<mtc::SerialContainer>("High transfer");
        prepared->add_arm_propagator(*high_path_container, "Lift from pickup", lifted_joint_radians, 0.10);
        prepared->add_arm_propagator(*high_path_container, "Move above destination", destination_lift_joint_radians, 0.10);
        prepared->add_arm_propagator(*high_path_container, "Lower to destination", release_joint_radians, 0.025);
        transfer_fallbacks->insert(std::move(high_path_container));
        prepared->task.add(std::move(transfer_fallbacks));
        prepared->add_gripper_propagator("Release piece slowly", "piece_open_half", 0.05);
        auto detach_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Place piece");
        detach_propagator->detachObject("ludo_piece_0", "piece_grasp_frame");
        prepared->task.add(std::move(detach_propagator));
        prepared->add_gripper_propagator("Open gripper after placement", "piece_open", 0.3);
        prepared->add_arm_propagator(main_container, "Lift after release", destination_lift_joint_radians, 0.10);
        prepared->add_arm_propagator(main_container, "Default pose", default_joints_, 1.0);
    }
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

srv::MovePiecePlan::Response PieceMover::move_piece_plan(const srv::MovePiecePlan::Request& request)
{
    srv::MovePiecePlan::Response response;
    response.plan_id = prepare_piece(request);
    response.success = true;
    response.message = "Complete piece task planned; robot has not moved.";
    return response;
}

void PieceMover::execute_steps(const mtc::SolutionBase& solution, const MotionTask& prepared)
{
    if (const auto* sequence = dynamic_cast<const mtc::SolutionSequence*>(&solution))
        for (const auto* child : sequence->solutions())
            execute_steps(*child, prepared);
    else if (const auto* wrapped = dynamic_cast<const mtc::WrappedSolution*>(&solution))
        execute_steps(*wrapped->wrapped(), prepared);
    else if (const auto* step = dynamic_cast<const mtc::SubTrajectory*>(&solution))
    {
        if (dynamic_cast<const mtc::stages::FixedState*>(step->creator()))
            return;
        RCLCPP_INFO(node_->get_logger(), "Execute: %s", step->creator()->name().c_str());
        const auto trajectory = step->trajectory();
        if (trajectory && !trajectory->empty())
        {
            const auto gripper = prepared.gripper_velocity_scalings.find(step->creator());
            if (gripper != prepared.gripper_velocity_scalings.end() && gripper->second < 0.3)
                move_gripper_gradually(
                    trajectory->getFirstWayPoint().getVariablePosition("gripper_left_joint"),
                    trajectory->getLastWayPoint().getVariablePosition("gripper_left_joint"), gripper->second);
            else
            {
                moveit::planning_interface::MoveGroupInterface::Plan plan;
                moveit::core::robotStateToRobotStateMsg(trajectory->getFirstWayPoint(), plan.start_state);
                trajectory->getRobotTrajectoryMsg(plan.trajectory);
                auto& interface = gripper != prepared.gripper_velocity_scalings.end() ? gripper_interface_ : arm_interface_;
                if (interface.execute(plan) != moveit::core::MoveItErrorCode::SUCCESS)
                    throw std::runtime_error(step->creator()->name() + ": execution failed.");
            }
        }
        else
        {
            moveit_msgs::msg::PlanningScene update;
            step->end()->scene()->getPlanningSceneDiffMsg(update);
            scene_.apply_task_scene(update);
        }
    }
    else
        throw std::runtime_error("Unsupported task solution type.");
}

srv::MovePieceExecute::Response PieceMover::move_piece_execute(const srv::MovePieceExecute::Request& request)
{
    const auto found = prepared_pieces_.find(request.plan_id);
    if (found == prepared_pieces_.end())
        throw std::invalid_argument("Unknown or expired piece plan. Plan the move again.");
    auto prepared = found->second;
    prepared_pieces_.erase(found); // A prepared task can only be executed once.
    if (scene_.revision() != prepared->scene_revision)
        throw std::runtime_error("Scene changed since planning; prepare the piece move again.");
    const auto current = arm_interface_.getCurrentState(2.0);
    if (!current)
        throw std::runtime_error("Current robot state is unavailable.");
    require_start_state(*current, prepared->initial_scene->getCurrentState(),
        node_->get_parameter_or<double>("trajectory_execution.allowed_start_tolerance", std::acos(-1.0) / 180));
    prepared_pieces_.clear();
    moveit_msgs::msg::PlanningScene initial;
    prepared->initial_scene->getPlanningSceneDiffMsg(initial);
    scene_.apply_task_scene(initial);
    execute_steps(*prepared->task.solutions().front(), *prepared);
    srv::MovePieceExecute::Response response;
    response.success = true;
    response.message = prepared->move_to_pickup_only ? "Robot moved to pickup position." :
        "Piece moved to destination.";
    return response;
}

srv::RollDice::Response PieceMover::roll_dice(const srv::RollDice::Request& request)
{
    const auto& pickup = request.pickup_position;
    if (!std::isfinite(pickup.x) || !std::isfinite(pickup.y) || !std::isfinite(pickup.z))
        throw std::invalid_argument("Dice pickup must contain finite world coordinates in metres.");
    if (scene_.held_piece())
        throw std::invalid_argument("Cannot roll dice while holding a piece.");
    if (default_joints_.empty())
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    const auto current = arm_interface_.getCurrentState(2.0);
    if (!current)
        throw std::runtime_error("Current robot state is unavailable.");

    auto approach = pickup;
    approach.z += 0.03;
    const double release_tilt_radians = -std::acos(-1.0) / 4;  // Tilt 45 degrees outward from vertically down.
    // Validate the requested poses before the first gripper or arm motion.
    const auto target = [&](const geometry_msgs::msg::Point& point, double gripper_tilt_radians, const std::string& stage) {
        try
        {
            return arm_target(point, request.joint_offsets, gripper_tilt_radians);
        }
        catch (const std::invalid_argument& error)
        {
            throw std::invalid_argument(stage + ": " + error.what());
        }
    };
    const auto pickup_joint_radians = target(pickup, 0.0, "Dice pickup");
    double min_tilt_radians = -std::acos(-1.0) / 2;
    double max_tilt_radians = min_tilt_radians;
    for (const auto* name : {"joint2", "joint3", "joint4"})
    {
        const auto& bounds = arm_interface_.getRobotModel()->getVariableBounds(name);
        min_tilt_radians += bounds.min_position_;
        max_tilt_radians += bounds.max_position_;
    }
    auto reference = *current;
    const auto intervals = tilt_intervals(approach, min_tilt_radians, max_tilt_radians, reference, &request.joint_offsets);
    std::optional<double> approach_tilt_radians;
    for (std::size_t index = 0; index < intervals.min_tilts_radians.size(); ++index)
    {
        const double low_tilt_radians = intervals.min_tilts_radians[index];
        const double high_tilt_radians = intervals.max_tilts_radians[index];
        const double margin_radians = std::min(std::acos(-1.0) / 1800, (high_tilt_radians - low_tilt_radians) / 2);  // 0.1 degrees.
        const double candidate_tilt_radians = std::clamp(0.0, low_tilt_radians + margin_radians, high_tilt_radians - margin_radians);
        if (!approach_tilt_radians || std::abs(candidate_tilt_radians) < std::abs(*approach_tilt_radians))
            approach_tilt_radians = candidate_tilt_radians;
    }
    if (!approach_tilt_radians)
        throw std::runtime_error("Dice approach: no reachable tilt at 3 cm above pickup.");
    const auto approach_joint_radians = target(approach, *approach_tilt_radians, "Dice approach");
    RCLCPP_INFO(node_->get_logger(), "Dice approach tilt: %.1f degrees.", *approach_tilt_radians * 180 / std::acos(-1.0));
    MotionTask motion(node_, "dice_roll");
    motion.task.setRobotModel(arm_interface_.getRobotModel());
    motion.initial_scene = scene_.snapshot(arm_interface_.getRobotModel())->diff();
    auto& start_state = motion.initial_scene->getCurrentStateNonConst();
    start_state.setVariablePositions(current->getVariablePositions());
    start_state.update();
    auto starting_scene_generator = std::make_unique<mtc::stages::FixedState>("Starting scene");
    starting_scene_generator->setState(motion.initial_scene);
    motion.task.add(std::move(starting_scene_generator));
    auto& main_container = *motion.task.stages();
    const auto collision_matrix = motion.initial_scene->getAllowedCollisionMatrix();
    const auto restore_bowl_collisions = [&] {
        auto restore_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Restore bowl collisions");
        restore_propagator->setCallback([collision_matrix](const auto& scene, const auto&) {
            scene->getAllowedCollisionMatrixNonConst() = collision_matrix;
        });
        motion.task.add(std::move(restore_propagator));
    };

    motion.add_gripper_propagator("Open gripper", "dice_open", 0.3);
    motion.add_arm_propagator(main_container, "Approach dice", approach_joint_radians, 1.0);
    auto contact_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Allow bowl contact");
    contact_propagator->allowCollisions(
        std::vector<std::string>{"ludo_box", BOX_EXTENSION_ID},
        arm_interface_.getRobotModel()->getLinkModelNames(), true);
    motion.task.add(std::move(contact_propagator));
    motion.add_arm_propagator(main_container, "Lower to dice", pickup_joint_radians, 0.01);
    mtc::stages::MoveTo* lift_propagator = nullptr;
    mtc::stages::MoveTo* transfer_propagator = nullptr;
    if (!request.move_to_pickup_only)
    {
        const auto release = scene_.dice_release_position(pickup.z + 0.1125);
        const auto release_joint_radians = target(release, release_tilt_radians, "Dice release above box_mid");
        if (std::abs(release_joint_radians.at("joint1") - pickup_joint_radians.at("joint1")) > std::acos(-1.0))
            throw std::runtime_error("Dice release would cross joint1's angle limit; refusing to start.");
        motion.add_gripper_propagator("Close gripper", "dice_close", 0.3);
        lift_propagator = motion.add_arm_propagator(main_container, "Lift dice 3 cm", approach_joint_radians, 0.025);
        lift_propagator->setPathConstraints(scene_.dice_transfer_constraints());
        restore_bowl_collisions();
        auto extension_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Check tall extension against pads");
        extension_propagator->allowCollisions(
            BOX_EXTENSION_ID, std::vector<std::string>{"gripper_left_pad", "gripper_right_pad"}, false);
        motion.task.add(std::move(extension_propagator));
        transfer_propagator = motion.add_arm_propagator(
            main_container, "Dice transfer above box_mid", release_joint_radians, 0.10);
        transfer_propagator->setPathConstraints(scene_.dice_transfer_constraints());
        motion.add_gripper_propagator("Release dice", "dice_open", 0.3);
    }
    if (!request.move_to_pickup_only)
    {
        restore_bowl_collisions();
        motion.add_arm_propagator(main_container, "Default pose", default_joints_, 1.0);
    }

    RCLCPP_INFO(node_->get_logger(), "Planning complete dice task before execution.");
    if (motion.task.plan(1) != moveit::core::MoveItErrorCode::SUCCESS || motion.task.solutions().empty())
    {
        std::ostringstream explanation;
        motion.task.explainFailure(explanation);
        throw std::runtime_error("No complete dice plan. " + explanation.str());
    }
    const auto& solution = *motion.task.solutions().front();
    if (!request.move_to_pickup_only && dice_transfer_rotation(solution, lift_propagator, transfer_propagator) > std::acos(-1.0))
        throw std::runtime_error("Dice transfer would rotate joint1 more than 180 degrees; refusing to start.");
    prepared_pieces_.clear();
    moveit_msgs::msg::PlanningScene collision_restore;
    collision_restore.is_diff = true;
    collision_restore.robot_state.is_diff = true;
    collision_matrix.getMessage(collision_restore.allowed_collision_matrix);
    try
    {
        execute_steps(solution, motion);
        // Pickup-only stops in allowed bowl contact; restore live permissions without
        // a planning stage, which would reject that stationary contact as a collision.
        if (request.move_to_pickup_only)
            scene_.apply_task_scene(collision_restore);
    }
    catch (...)
    {
        // The bowl persists between rolls; restore its permissions after interrupted execution.
        try
        {
            scene_.apply_task_scene(collision_restore);
        }
        catch (const std::exception& error)
        {
            RCLCPP_ERROR(node_->get_logger(), "Could not restore bowl collision permissions: %s", error.what());
        }
        throw;
    }
    srv::RollDice::Response response;
    response.success = true;
    response.message = request.move_to_pickup_only ? "Robot moved to dice position." :
        "Dice released at the midpoint of box_mid points " +
        std::to_string(DICE_RELEASE_CORNERS[0]) + " and " + std::to_string(DICE_RELEASE_CORNERS[1]) +
        ", 11.25 cm higher than pickup with a 45-degree outward tilt; robot returned to its initial position.";
    return response;
}

}  // namespace ludo_player
