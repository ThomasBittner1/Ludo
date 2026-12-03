#include <ludo_player/robot_motion.hpp>
#include <ludo_player/bowl_collision.hpp>
#include <ludo_player/transfer_floor.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <future>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <angles/angles.h>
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

namespace
{
// Clear distance between the inner pad faces, in millimetres. Edit each pose independently.
constexpr std::array<std::pair<const char*, double>, 5> GRIPPER_POSE_GAPS_MM{{
    {"open_piece", 14.0}, // used to be 20, but in crowded areas it's too much
    {"open_dice", 30.0},
    {"close_piece", 8.0},
    {"close_dice", 15.0},
    {"release_piece", 14.0},
}};

constexpr double DICE_RELEASE_HEIGHT_OFFSET_M = 0.15;
}  // namespace

struct RobotMotion::MotionTask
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
    std::optional<collision_detection::AllowedCollisionMatrix> post_release_collision_matrix;
    bool move_to_pickup_only = false;
    bool ignore_board_collisions = false;

    mtc::stages::MoveTo* add_arm_propagator(mtc::ContainerBase& container, const std::string& name,
                                         const std::map<std::string, double>& joint_radians, double velocity_scaling,
                                         double acceleration_scaling)
    {
        auto planner = std::make_shared<mtc::solvers::PipelinePlanner>(node);
        planner->setMaxVelocityScalingFactor(velocity_scaling);
        planner->setMaxAccelerationScalingFactor(acceleration_scaling);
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

    void add_gripper_propagator(const std::string& name, double joint_position,
                                double velocity_scaling, double acceleration_scaling)
    {
        auto planner = std::make_shared<mtc::solvers::JointInterpolationPlanner>();
        planner->setMaxVelocityScalingFactor(velocity_scaling);
        planner->setMaxAccelerationScalingFactor(acceleration_scaling);
        auto gripper_move_propagator = std::make_unique<mtc::stages::MoveTo>(name, planner);
        gripper_move_propagator->setGroup("gripper");
        gripper_move_propagator->setGoal(std::map<std::string, double>{{"gripper_left_joint", joint_position}});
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

void RobotMotion::initialize_gripper_poses()
{
    // Calibration: 23 mm pad gap at joint zero; each finger moves half the gap change.
    constexpr double GRIPPER_ZERO_GAP_MM = 23.0;
    constexpr double GRIPPER_JOINT_METRES_PER_GAP_MM = 0.0005;

    const auto& bounds = gripper_interface_.getRobotModel()->getVariableBounds("gripper_left_joint");
    for (const auto& [pose_name, gap_mm] : GRIPPER_POSE_GAPS_MM)
    {
        if (!std::isfinite(gap_mm) || gap_mm < 0.0)
            throw std::invalid_argument(std::string(pose_name) + ": gripper gap must be finite and nonnegative.");
        const double joint_position = (gap_mm - GRIPPER_ZERO_GAP_MM) * GRIPPER_JOINT_METRES_PER_GAP_MM;
        if (!std::isfinite(joint_position) || joint_position < bounds.min_position_ ||
            joint_position > bounds.max_position_)
            throw std::invalid_argument(std::string(pose_name) + ": " + std::to_string(gap_mm) +
                                        " mm gap exceeds gripper travel limits.");
        gripper_joint_positions_[pose_name] = joint_position;
        RCLCPP_INFO(node_->get_logger(), "Gripper pose %s: %.3f mm gap, joint position %.6f m.",
                    pose_name, gap_mm, joint_position);
    }
}

double RobotMotion::gripper_joint_target(const std::string& pose) const
{
    const auto found = gripper_joint_positions_.find(pose);
    if (found == gripper_joint_positions_.end())
        throw std::invalid_argument("Unknown gripper pose: " + pose);
    return found->second;
}

srv::MoveGripper::Response RobotMotion::move_gripper(const srv::MoveGripper::Request& request)
{
    control_msgs::action::GripperCommand::Goal goal;
    goal.command.position = gripper_joint_target(request.pose);
    if (!gripper_controller_->action_server_is_ready())
        throw std::runtime_error("Gripper controller is unavailable.");

    const auto handle = gripper_controller_->async_send_goal(goal).get();
    if (!handle)
        throw std::runtime_error("Gripper command was rejected.");
    auto completed = gripper_controller_->async_get_result(handle);
    if (completed.wait_for(std::chrono::seconds(20)) != std::future_status::ready)
    {
        gripper_controller_->async_cancel_goal(handle);
        throw std::runtime_error("Gripper motion timed out.");
    }
    const auto result = completed.get();
    if (result.code != rclcpp_action::ResultCode::SUCCEEDED || !result.result || !result.result->reached_goal)
        throw std::runtime_error("Gripper did not reach the requested pose: " + request.pose);

    srv::MoveGripper::Response response;
    response.success = true;
    response.message = "Gripper reached pose: " + request.pose;
    return response;
}

srv::MovePiecePlan::Response RobotMotion::move_piece_plan(const srv::MovePiecePlan::Request& request)
{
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

    const auto pickup_joint_radians = get_arm_target_radians(pickup, request.joint_offsets, request.pickup_tilt_radians);
    const auto lifted_joint_radians = get_arm_target_radians(lifted, request.joint_offsets, request.lifted_tilt_radians);
    auto transfer_lift_joint_radians = pickup_joint_radians;
    for (auto& [name, position] : transfer_lift_joint_radians)
        position += TRANSFER_LIFT_FRACTION * (lifted_joint_radians.at(name) - position);
    std::map<std::string, double> release_joint_radians;
    std::map<std::string, double> destination_lift_joint_radians;
    if (!request.move_to_pickup_only)
    {
        release_joint_radians = get_arm_target_radians(release, request.destination_joint_offsets, request.destination_tilt_radians);
        destination_lift_joint_radians = get_arm_target_radians(
            lifted_destination, request.destination_joint_offsets, request.lifted_destination_tilt_radians);
    }

    auto motion = std::make_shared<MotionTask>(node_, "piece_move");
    const auto model = arm_interface_.getRobotModel();
    motion->task.setRobotModel(model);
    motion->scene_revision = scene_.revision();
    motion->move_to_pickup_only = request.move_to_pickup_only;
    // Only pickup-only calibration may bypass board collisions; transfers always check them.
    motion->ignore_board_collisions = request.move_to_pickup_only && request.ignore_board_collisions;
    if (request.pieces.empty())
        motion->initial_scene = scene_.snapshot(model)->diff();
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
        motion->initial_scene = scene_.piece_scene(model, pieces, poses, transfer);
    }
    if (motion->ignore_board_collisions)
    {
        auto& collisions = motion->initial_scene->getAllowedCollisionMatrixNonConst();
        auto object_ids = motion->initial_scene->getWorld()->getObjectIds();
        std::vector<const moveit::core::AttachedBody*> attached;
        motion->initial_scene->getCurrentState().getAttachedBodies(attached);
        for (const auto* body : attached)
            object_ids.push_back(body->getName());
        for (const auto& id : object_ids)
            if (id == TRANSFER_FLOOR_ID || id.rfind("ludo_piece_", 0) == 0)
            {
                collisions.setEntry(id, true);
                collisions.setDefaultEntry(id, true);
            }
    }
    // Snapshot and all MTC scene changes remain private until move_piece_execute().
    auto& start_state = motion->initial_scene->getCurrentStateNonConst();
    start_state.setVariablePositions(current->getVariablePositions());
    start_state.update();
    auto starting_scene_generator = std::make_unique<mtc::stages::FixedState>("Starting scene");
    starting_scene_generator->setState(motion->initial_scene);
    motion->task.add(std::move(starting_scene_generator));

    auto& main_container = *motion->task.stages();
    if (!request.pieces.empty())
    {
        auto allow_contact_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Allow gripper contact");
        allow_contact_propagator->allowCollisions("ludo_piece_0", gripper_interface_.getLinkNames(), true);
        motion->task.add(std::move(allow_contact_propagator));
    }
    motion->add_gripper_propagator("Open gripper", gripper_joint_target("open_piece"), 0.3, 0.3);
    motion->add_arm_propagator(main_container, "Approach pickup", lifted_joint_radians, 0.5, 0.1);
    motion->add_arm_propagator(main_container, "Lower to pickup", pickup_joint_radians, 0.01, 0.01);
    if (!request.move_to_pickup_only)
    {
        motion->add_gripper_propagator("Close gripper", gripper_joint_target("close_piece"), 0.3, 0.3);
        auto attach_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Attach piece");
        attach_propagator->attachObject("ludo_piece_0", "piece_grasp_frame");
        motion->task.add(std::move(attach_propagator));
        auto transfer_fallbacks = std::make_unique<mtc::Fallbacks>("Transfer piece");
        auto short_path_container = std::make_unique<mtc::SerialContainer>("Short transfer");
        motion->add_arm_propagator(*short_path_container, "Lift 30%", transfer_lift_joint_radians, 0.025, 0.025);
        motion->add_arm_propagator(*short_path_container, "Move to destination", release_joint_radians,
                                     0.1, 0.1);
        transfer_fallbacks->insert(std::move(short_path_container));
        auto high_path_container = std::make_unique<mtc::SerialContainer>("High transfer");
        motion->add_arm_propagator(*high_path_container, "Lift from pickup", lifted_joint_radians, 0.10, 0.10);
        motion->add_arm_propagator(*high_path_container, "Move above destination", destination_lift_joint_radians, 0.10, 0.10);
        motion->add_arm_propagator(*high_path_container, "Lower to destination", release_joint_radians, 0.025, 0.025);
        transfer_fallbacks->insert(std::move(high_path_container));
        motion->task.add(std::move(transfer_fallbacks));
        motion->add_gripper_propagator("Release piece slowly", gripper_joint_target("release_piece"), 0.05, 0.05);
        auto detach_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Place piece");
        detach_propagator->detachObject("ludo_piece_0", "piece_grasp_frame");
        motion->task.add(std::move(detach_propagator));
        // motion->add_gripper_propagator("Open gripper after placement", gripper_joint_target("open_piece"), 0.3, 0.3);

        auto ignore_lift_collisions = std::make_unique<mtc::stages::ModifyPlanningScene>("Ignore collisions for release lift");
        ignore_lift_collisions->restrictDirection(mtc::stages::ModifyPlanningScene::FORWARD);
        ignore_lift_collisions->setCallback([motion_ptr = motion.get()](const auto& scene, const auto&) {
            motion_ptr->post_release_collision_matrix = scene->getAllowedCollisionMatrix();
            auto names = scene->getRobotModel()->getLinkModelNames();
            const auto objects = scene->getWorld()->getObjectIds();
            names.insert(names.end(), objects.begin(), objects.end());
            std::vector<const moveit::core::AttachedBody*> attached;
            scene->getCurrentState().getAttachedBodies(attached);
            for (const auto* body : attached)
                names.push_back(body->getName());
            scene->getAllowedCollisionMatrixNonConst() = collision_detection::AllowedCollisionMatrix(names, true);
        });
        motion->task.add(std::move(ignore_lift_collisions));
        motion->add_arm_propagator(main_container, "Lift after release", destination_lift_joint_radians, 0.10, 0.10);

        auto restore_lift_collisions = std::make_unique<mtc::stages::ModifyPlanningScene>("Restore collisions after release lift");
        restore_lift_collisions->restrictDirection(mtc::stages::ModifyPlanningScene::FORWARD);
        restore_lift_collisions->setCallback([motion_ptr = motion.get()](const auto& scene, const auto&) {
            scene->getAllowedCollisionMatrixNonConst() = *motion_ptr->post_release_collision_matrix;
        });
        motion->task.add(std::move(restore_lift_collisions));
        motion->add_arm_propagator(main_container, "Home pose", default_joints_, 1.0, 1.0);
    }
    RCLCPP_INFO(node_->get_logger(), "Planning complete piece task before execution.");
    if (motion->task.plan(1) != moveit::core::MoveItErrorCode::SUCCESS || motion->task.solutions().empty())
    {
        std::ostringstream explanation;
        motion->task.explainFailure(explanation);
        throw std::runtime_error("No complete pick-and-place plan. " + explanation.str());
    }
    const auto id = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                    "-" + std::to_string(++next_plan_id_);
    // Retain ownership of the task: its solution points into its stage graph.
    prepared_pieces_[id] = std::move(motion);
    srv::MovePiecePlan::Response response;
    response.plan_id = id;
    response.success = true;
    response.message = "Complete piece task planned; robot has not moved.";
    return response;
}

void RobotMotion::execute_steps(const mtc::SolutionBase& solution, const MotionTask& motion)
{
    if (const auto* sequence = dynamic_cast<const mtc::SolutionSequence*>(&solution))
        for (const auto* child : sequence->solutions())
            execute_steps(*child, motion);
    else if (const auto* wrapped = dynamic_cast<const mtc::WrappedSolution*>(&solution))
        execute_steps(*wrapped->wrapped(), motion);
    else if (const auto* step = dynamic_cast<const mtc::SubTrajectory*>(&solution))
    {
        if (dynamic_cast<const mtc::stages::FixedState*>(step->creator()))
            return;
        RCLCPP_INFO(node_->get_logger(), "Execute: %s", step->creator()->name().c_str());
        const auto trajectory = step->trajectory();
        if (trajectory && !trajectory->empty())
        {
            const auto gripper = motion.gripper_velocity_scalings.find(step->creator());
            if (gripper != motion.gripper_velocity_scalings.end() && gripper->second < 0.3)
                move_gripper_gradually(
                    trajectory->getFirstWayPoint().getVariablePosition("gripper_left_joint"),
                    trajectory->getLastWayPoint().getVariablePosition("gripper_left_joint"), gripper->second);
            else
            {
                moveit::planning_interface::MoveGroupInterface::Plan plan;
                moveit::core::robotStateToRobotStateMsg(trajectory->getFirstWayPoint(), plan.start_state);
                trajectory->getRobotTrajectoryMsg(plan.trajectory);
                auto& interface = gripper != motion.gripper_velocity_scalings.end() ? gripper_interface_ : arm_interface_;
                const auto executed = interface.execute(plan);
                if (executed != moveit::core::MoveItErrorCode::SUCCESS)
                {
                    auto message = step->creator()->name() + ": execution failed (MoveIt code " +
                                   std::to_string(executed.val) + ")";
                    if (!executed.source.empty())
                        message += " [" + executed.source + "]";
                    if (!executed.message.empty())
                        message += ": " + executed.message;
                    throw std::runtime_error(message);
                }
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

srv::MovePieceExecute::Response RobotMotion::move_piece_execute(const srv::MovePieceExecute::Request& request)
{
    const auto found = prepared_pieces_.find(request.plan_id);
    if (found == prepared_pieces_.end())
        throw std::invalid_argument("Unknown or expired piece plan. Plan the move again.");
    auto motion = found->second;
    prepared_pieces_.erase(found); // A prepared task can only be executed once.
    if (scene_.revision() != motion->scene_revision)
        throw std::runtime_error("Scene changed since planning; prepare the piece move again.");
    const auto current = arm_interface_.getCurrentState(2.0);
    if (!current)
        throw std::runtime_error("Current robot state is unavailable.");
    require_start_state(*current, motion->initial_scene->getCurrentState(),
        node_->get_parameter_or<double>("trajectory_execution.allowed_start_tolerance", angles::from_degrees(2.0)));
    prepared_pieces_.clear();
    moveit_msgs::msg::PlanningScene initial;
    motion->initial_scene->getPlanningSceneDiffMsg(initial);
    if (motion->ignore_board_collisions)
        scene_.allow_calibration_contact(false);
    try
    {
        scene_.apply_task_scene(initial);
        execute_steps(*motion->task.solutions().front(), *motion);
    }
    catch (...)
    {
        if (motion->post_release_collision_matrix)
            try
            {
                moveit_msgs::msg::PlanningScene restore;
                restore.is_diff = true;
                motion->post_release_collision_matrix->getMessage(restore.allowed_collision_matrix);
                scene_.apply_task_scene(restore);
            }
            catch (const std::exception& error)
            {
                RCLCPP_ERROR(node_->get_logger(), "Could not restore release-lift collision permissions: %s", error.what());
            }
        if (motion->ignore_board_collisions)
            try
            {
                scene_.restore_collisions();
            }
            catch (const std::exception& error)
            {
                RCLCPP_ERROR(node_->get_logger(), "Could not restore board collision permissions: %s", error.what());
            }
        throw;
    }
    if (motion->ignore_board_collisions)
        scene_.restore_collisions();
    srv::MovePieceExecute::Response response;
    response.success = true;
    response.message = motion->move_to_pickup_only ? "Robot moved to pickup position." :
        "Piece moved to destination.";
    return response;
}

srv::RollDice::Response RobotMotion::roll_dice(const srv::RollDice::Request& request)
{
    const auto& pickup_position = request.pickup_position;
    if (!std::isfinite(pickup_position.x) || !std::isfinite(pickup_position.y) || !std::isfinite(pickup_position.z))
        throw std::invalid_argument("Dice pickup must contain finite world coordinates in metres.");
    if (default_joints_.empty())
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    const auto current = arm_interface_.getCurrentState(2.0);
    if (!current)
        throw std::runtime_error("Current robot state is unavailable.");

    auto approach_position = pickup_position;
    approach_position.z += 0.03;
    const double release_tilt_radians = angles::from_degrees(-45.0);  // Outward from vertically down.
    // Validate the requested poses before the first gripper or arm motion.
    const auto pickup_joint_radians = get_arm_target_radians(pickup_position, request.joint_offsets, 0.0);
    auto reference = *current;
    const auto tilt_intervals = get_tilt_intervals(
        approach_position, angles::from_degrees(-45.0), 0.0, reference, &request.joint_offsets);
    if (tilt_intervals.max_tilts_radians.empty())
        throw std::runtime_error("Dice approach: no reachable tilt between -45 and 0 degrees at 3 cm above pickup.");
    // Intervals are ordered from -45 to 0 degrees, so the last endpoint is closest to vertical.
    const double approach_tilt_radians = tilt_intervals.max_tilts_radians.back();
    const auto approach_joint_radians = get_arm_target_radians(approach_position, request.joint_offsets, approach_tilt_radians);
    RCLCPP_INFO(node_->get_logger(), "Dice approach tilt: %.1f degrees.", angles::to_degrees(approach_tilt_radians));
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
    const auto initial_collision_matrix = motion.initial_scene->getAllowedCollisionMatrix();
    const auto restore_bowl_collisions = [&] {
        auto restore_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Restore bowl collisions");
        restore_propagator->setCallback([initial_collision_matrix](const auto& scene, const auto&) {
            scene->getAllowedCollisionMatrixNonConst() = initial_collision_matrix;
        });
        motion.task.add(std::move(restore_propagator));
    };

    motion.add_gripper_propagator("Open gripper", gripper_joint_target("open_dice"), 0.3, 0.3);
    motion.add_arm_propagator(main_container, "Approach dice", approach_joint_radians, 0.5, 0.5);

    // ** COLLISIONS ** ignore bowl and both extensions against all robot links during lower, close, and lift.
    auto allow_contact_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Allow bowl contact");
    allow_contact_propagator->allowCollisions(
        std::vector<std::string>{"ludo_bowl", TALL_BOWL_EXTENSION_ID},
        arm_interface_.getRobotModel()->getLinkModelNames(), true);
    motion.task.add(std::move(allow_contact_propagator));

    motion.add_arm_propagator(main_container, "Lower to dice", pickup_joint_radians, 0.01, 0.01);
    mtc::stages::MoveTo* lift_propagator = nullptr;
    mtc::stages::MoveTo* transfer_propagator = nullptr;
    if (!request.move_to_pickup_only)
    {
        const auto release_position = scene_.dice_release_position(pickup_position.z + DICE_RELEASE_HEIGHT_OFFSET_M);
        const auto release_joint_radians = get_arm_target_radians(release_position, request.joint_offsets, release_tilt_radians);
        if (std::abs(release_joint_radians.at("joint1") - pickup_joint_radians.at("joint1")) > std::acos(-1.0))
            throw std::runtime_error("Dice release would cross joint1's angle limit; refusing to start.");
        motion.add_gripper_propagator("Close gripper", gripper_joint_target("close_dice"), 0.3, 0.3);
        lift_propagator = motion.add_arm_propagator(main_container, "Lift dice 3 cm", approach_joint_radians, 0.025, 0.025);

        // ** COLLISIONS ** Restore normal bowl checks before transfer (tall extension is initially ignored)
        restore_bowl_collisions();

        auto extension_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Check tall extension against pads");

        // ** COLLISIONS ** Turn on the the tall extension check for the two pads
        extension_propagator->allowCollisions(
            TALL_BOWL_EXTENSION_ID, std::vector<std::string>{"gripper_left_pad", "gripper_right_pad"}, false);
        motion.task.add(std::move(extension_propagator));

        transfer_propagator = motion.add_arm_propagator(
            main_container, "Dice transfer above release point", release_joint_radians, 0.10, 0.10);
        motion.add_gripper_propagator("Release dice", gripper_joint_target("open_dice"), 0.3, 0.3);
    }
    if (!request.move_to_pickup_only)
    {
        // ** COLLISIONS ** Going back needs normal collisions with all on except the tall extension
        restore_bowl_collisions();
        motion.add_arm_propagator(main_container, "Home pose", default_joints_, 1.0, 1.0);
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

    // ** COLLISIONS ** restoring collisions for early finish, like move_to_pickup_only or any errors
    moveit_msgs::msg::PlanningScene collision_restore;
    collision_restore.is_diff = true;
    collision_restore.robot_state.is_diff = true;
    initial_collision_matrix.getMessage(collision_restore.allowed_collision_matrix);
    try
    {
        execute_steps(solution, motion);
        if (request.move_to_pickup_only)
            scene_.apply_task_scene(collision_restore);
    }
    catch (...)
    {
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
        "Dice released above the inner release curve between corners " +
        std::to_string(DICE_RELEASE_CORNERS[0]) + " and " + std::to_string(DICE_RELEASE_CORNERS[1]) +
        ", " + std::to_string(DICE_RELEASE_HEIGHT_OFFSET_M * 100.0) +
        " cm higher than pickup with a 45-degree outward tilt; robot returned to its initial position.";
    return response;
}

srv::MoveArmSimple::Response RobotMotion::move_arm_simple(const srv::MoveArmSimple::Request& request)
{
    const auto& target = request.target;
    if (!std::isfinite(target.x) || !std::isfinite(target.y) || !std::isfinite(target.z))
        throw std::invalid_argument("Grasp target must contain finite world coordinates.");
    if (!arm_interface_.getCurrentState(2.0))
        throw std::runtime_error("Current robot state is unavailable.");
    const auto joints = get_arm_target_radians(target, request.joint_offsets, request.gripper_tilt_radians);
    scene_.allow_calibration_contact(true);
    try
    {
        move_arm(joints, "Move arm to position", 0.025);
    }
    catch (...)
    {
        scene_.restore_collisions();
        throw;
    }
    scene_.restore_collisions();
    srv::MoveArmSimple::Response response;
    response.success = true;
    response.message = "Grasp position adjusted.";
    return response;
}

srv::MoveArmHome::Response RobotMotion::move_arm_home()
{
    if (default_joints_.empty())
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    if (!arm_interface_.getCurrentState(2.0))
        throw std::runtime_error("Current robot state is unavailable.");
    move_arm(default_joints_, "Home pose", 1.0);
    srv::MoveArmHome::Response response;
    response.success = true;
    response.message = "Robot returned to its initial position.";
    return response;
}

srv::GetTiltRangeTables::Response RobotMotion::get_tilt_range_tables(const srv::GetTiltRangeTables::Request& request) const
{
    if (!std::isfinite(request.pickup_height) || !std::isfinite(request.lifted_height))
        throw std::invalid_argument("Tilt table heights must be finite world Z coordinates in metres.");
    auto model = arm_interface_.getRobotModel();
    double min_tilt_radians = -std::acos(-1.0) / 2;
    double max_tilt_radians = min_tilt_radians;
    for (const auto* name : {"joint2", "joint3", "joint4"})
    {
        const auto& bounds = model->getVariableBounds(name);
        min_tilt_radians += bounds.min_position_;
        max_tilt_radians += bounds.max_position_;
    }
    moveit::core::RobotState state(model);
    state.setToDefaultValues();
    srv::GetTiltRangeTables::Response response;
    response.shoulder.x = geometry_.shoulder.x();
    response.shoulder.y = geometry_.shoulder.y();
    response.shoulder.z = geometry_.shoulder.z();
    response.ranges.reserve(2 * 381);
    for (const double height : {request.pickup_height, request.lifted_height})
        for (int millimetres = 20; millimetres <= 400; ++millimetres)
        {
            auto point = response.shoulder;
            point.x += millimetres / 1000.0;
            point.z = height;
            response.ranges.push_back(get_tilt_intervals(point, min_tilt_radians, max_tilt_radians, state));
        }
    response.success = true;
    return response;
}

}  // namespace ludo_player
