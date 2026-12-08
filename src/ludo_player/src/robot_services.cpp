#include <ludo_player/robot_motion.hpp>
#include <ludo_player/bowl_collision.hpp>
#include <ludo_player/transfer_floor.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <future>
#include <iomanip>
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

std::string describe_piece_pose(const std::string& stage, const geometry_msgs::msg::Point& position, double tilt)
{
    std::ostringstream description;
    description << stage << " at world (x=" << std::fixed << std::setprecision(4)
                << position.x << ", y=" << position.y << ", z=" << position.z
                << ") m, tilt=" << std::setprecision(1) << angles::to_degrees(tilt) << " deg";
    return description.str();
}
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
    moveit_msgs::msg::AllowedCollisionMatrix collision_restore;
    bool move_to_pickup_only = false;
    std::string piece_step_description;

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

    void add_collision_propagator(const std::string& name,
                                  const collision_detection::AllowedCollisionMatrix& matrix)
    {
        auto stage = std::make_unique<mtc::stages::ModifyPlanningScene>(name);
        stage->restrictDirection(mtc::stages::ModifyPlanningScene::FORWARD);
        stage->setCallback([matrix](const auto& scene, const auto&) {
            scene->getAllowedCollisionMatrixNonConst() = matrix;
        });
        task.add(std::move(stage));
    }
};


struct RobotMotion::DicePlanningContext
{
    std::string id;
    planning_scene::PlanningSceneConstPtr scene;
    std::shared_ptr<const moveit::core::RobotState> final_state;
    geometry_msgs::msg::Point release_position;
    bool completed = false;
    bool success = false;
    bool consumed = false;
    // Closing speculative planning does not consume the selected executable plan.
    std::string selected_plan_id;
    std::weak_ptr<MotionTask> active_piece_task;
    std::size_t final_revision = 0;
};

struct RobotMotion::PreparedPiecePlan
{
    std::vector<std::shared_ptr<MotionTask>> moves;
    std::shared_ptr<DicePlanningContext> dice;
    std::size_t scene_revision = 0;
    std::string id;
    planning_scene::PlanningSceneConstPtr final_scene;
    std::optional<geometry_msgs::msg::Point> dice_release_position;
    bool completed = false;
    bool success = false;
    std::size_t final_revision = 0;
};

struct RobotMotion::PreparedDicePlan
{
    std::shared_ptr<MotionTask> motion;
    std::shared_ptr<PreparedPiecePlan> piece;
    srv::RollDice::Request request;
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
                throw std::runtime_error("Robot moved since planning; prepare the motion again.");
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
    auto prepared = std::make_shared<PreparedPiecePlan>();
    planning_scene::PlanningSceneConstPtr baseline;
    std::shared_ptr<const moveit::core::RobotState> starting_state;
    if (!request.dice_roll_id.empty())
    {
        std::unique_lock<std::mutex> lock(prepared_mutex_);
        if (!dice_plan_ready_.wait_for(lock, std::chrono::seconds(120), [&] {
                return expired_dice_roll_ids_.count(request.dice_roll_id) ||
                    (dice_planning_ && dice_planning_->id == request.dice_roll_id &&
                     (dice_planning_->scene || dice_planning_->completed));
            }))
            throw std::runtime_error("The dice roll did not provide a planning context.");
        if (expired_dice_roll_ids_.count(request.dice_roll_id))
            throw std::runtime_error("This dice roll has been superseded by another roll.");
        prepared->dice = dice_planning_;
        if (prepared->dice->consumed || (prepared->dice->completed && !prepared->dice->success))
            throw std::runtime_error("The dice roll failed or its plans have already been consumed.");
        if (!prepared->dice->selected_plan_id.empty())
            throw std::runtime_error("Speculative piece planning cancelled: a plan was already selected for this roll.");
        baseline = prepared->dice->scene;
        starting_state = prepared->dice->final_state;
        prepared->dice_release_position = prepared->dice->release_position;
    }
    else
    {
        // Standalone piece planning holds the motion mutex; capture this once so
        // next-roll planning never reads mutable Scene data during execution.
        try
        {
            prepared->dice_release_position = scene_.dice_release_position(0.0);
        }
        catch (const std::exception&)
        {
            // Piece moves can still be planned before bowl calibration is ready.
        }
    }
    auto move = request;
    move.following_moves.clear();
    for (std::size_t index = 0; index <= request.following_moves.size(); ++index)
    {
        if (prepared->dice)
        {
            std::lock_guard<std::mutex> lock(prepared_mutex_);
            if (prepared->dice != dice_planning_ || prepared->dice->consumed ||
                    !prepared->dice->selected_plan_id.empty() ||
                    (prepared->dice->completed && !prepared->dice->success))
                throw std::runtime_error("Speculative piece planning cancelled or its dice context expired.");
        }
        if (index)
        {
            const auto& following = request.following_moves[index - 1];
            move.pickup_position = following.pickup_position;
            move.lifted_position = following.lifted_position;
            move.pickup_tilt_radians = following.pickup_tilt_radians;
            move.lifted_tilt_radians = following.lifted_tilt_radians;
            move.joint_offsets = following.joint_offsets;
            move.move_to_pickup_only = following.move_to_pickup_only;
            move.destination_position = following.destination_position;
            move.lifted_destination_position = following.lifted_destination_position;
            move.destination_tilt_radians = following.destination_tilt_radians;
            move.lifted_destination_tilt_radians = following.lifted_destination_tilt_radians;
            move.destination_joint_offsets = following.destination_joint_offsets;
            move.pieces = following.pieces;
        }
        const auto step = "move " + std::to_string(index + 1) + " of " +
            std::to_string(request.following_moves.size() + 1) +
            (move.pieces.empty() ? std::string() : " (" + move.pieces.front().color + " piece)");
        std::shared_ptr<MotionTask> task;
        try
        {
            task = prepare_piece_task(move, baseline, starting_state.get(), prepared->dice,
                                      index == request.following_moves.size());
        }
        catch (const std::exception& error)
        {
            throw std::runtime_error("Planning " + step + " failed: " + error.what());
        }
        task->piece_step_description = step;
        if (prepared->moves.empty() && !prepared->dice)
            prepared->scene_revision = task->scene_revision;
        auto end_scene = task->task.solutions().front()->end()->scene()->diff();
        end_scene->getAllowedCollisionMatrixNonConst() =
            collision_detection::AllowedCollisionMatrix(task->collision_restore);
        starting_state = std::make_shared<moveit::core::RobotState>(end_scene->getCurrentState());
        baseline = std::move(end_scene);
        prepared->moves.push_back(std::move(task));
    }
    // Break the ancestry between turns when cached rolls feed the next piece plans.
    prepared->final_scene = planning_scene::PlanningScene::clone(baseline);
    std::lock_guard<std::mutex> lock(prepared_mutex_);
    if (prepared->dice && (prepared->dice != dice_planning_ || prepared->dice->consumed ||
            !prepared->dice->selected_plan_id.empty() ||
            (prepared->dice->completed && !prepared->dice->success)))
        throw std::runtime_error("Speculative piece planning cancelled or its dice context expired while planning.");
    const auto id = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                    "-" + std::to_string(++next_plan_id_);
    prepared->id = id;
    prepared_pieces_[id] = std::move(prepared);
    srv::MovePiecePlan::Response response;
    response.plan_id = id;
    response.success = true;
    response.message = "Complete piece task planned; robot has not moved.";
    return response;
}

srv::SelectPiecePlan::Response RobotMotion::select_piece_plan(const srv::SelectPiecePlan::Request& request)
{
    std::lock_guard<std::mutex> lock(prepared_mutex_);
    const auto context = dice_planning_;
    if (request.dice_roll_id.empty() || !context || context->id != request.dice_roll_id ||
            expired_dice_roll_ids_.count(request.dice_roll_id))
        throw std::invalid_argument("The dice planning context is unknown or expired.");
    if (context->consumed || (context->completed && !context->success))
        throw std::runtime_error("The dice roll failed or its piece plan was already consumed.");
    if (!context->selected_plan_id.empty() && context->selected_plan_id != request.plan_id)
        throw std::runtime_error("A different piece plan was already selected for this roll.");
    const auto found = prepared_pieces_.find(request.plan_id);
    if (found == prepared_pieces_.end() || found->second->dice != context)
        throw std::invalid_argument("The selected piece plan is not ready or does not belong to this roll.");

    context->selected_plan_id = request.plan_id;
    // Task::preempt only interrupts planning at a stage boundary. It never stops
    // the separately executing dice trajectory or next-roll planning task.
    if (const auto task = context->active_piece_task.lock())
        task->task.preempt();
    for (auto entry = prepared_pieces_.begin(); entry != prepared_pieces_.end();)
        if (entry->second->dice == context && entry->first != request.plan_id)
            entry = prepared_pieces_.erase(entry);
        else
            ++entry;
    dice_plan_ready_.notify_all();
    RCLCPP_INFO(node_->get_logger(), "Selected piece plan %s for dice roll %s; cancelling unused planning.",
                request.plan_id.c_str(), request.dice_roll_id.c_str());
    srv::SelectPiecePlan::Response response;
    response.success = true;
    response.message = "Selected piece plan; unused planning cancellation requested.";
    return response;
}

std::shared_ptr<RobotMotion::MotionTask> RobotMotion::prepare_piece_task(
    const srv::MovePiecePlan::Request& request,
    const planning_scene::PlanningSceneConstPtr& baseline,
    const moveit::core::RobotState* starting_state,
    const std::shared_ptr<DicePlanningContext>& dice, bool return_home)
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
    const auto current = starting_state ? std::make_shared<moveit::core::RobotState>(*starting_state) :
        arm_interface_.getCurrentState(2.0);
    if (!current)
        throw std::runtime_error("Current robot state is unavailable.");

    const auto piece_arm_target = [&](const char* stage, const geometry_msgs::msg::Point& position,
                                      const std::array<double, 4>& offsets, double tilt) {
        try
        {
            return get_arm_target_radians(position, offsets, tilt);
        }
        catch (const std::exception& error)
        {
            throw std::runtime_error(describe_piece_pose(stage, position, tilt) + ": " + error.what());
        }
    };
    const auto pickup_joint_radians = piece_arm_target("Piece pickup", pickup, request.joint_offsets, request.pickup_tilt_radians);
    const auto lifted_joint_radians = piece_arm_target("Piece above pickup", lifted, request.joint_offsets, request.lifted_tilt_radians);
    auto transfer_lift_joint_radians = pickup_joint_radians;
    for (auto& [name, position] : transfer_lift_joint_radians)
        position += TRANSFER_LIFT_FRACTION * (lifted_joint_radians.at(name) - position);
    std::map<std::string, double> release_joint_radians;
    std::map<std::string, double> destination_lift_joint_radians;
    if (!request.move_to_pickup_only)
    {
        release_joint_radians = piece_arm_target("Piece placement", release, request.destination_joint_offsets, request.destination_tilt_radians);
        destination_lift_joint_radians = piece_arm_target("Piece above placement",
            lifted_destination, request.destination_joint_offsets, request.lifted_destination_tilt_radians);
    }

    auto motion = std::make_shared<MotionTask>(node_, "piece_move");
    const auto model = arm_interface_.getRobotModel();
    motion->task.setRobotModel(model);
    motion->scene_revision = baseline ? 0 : scene_.revision();
    motion->move_to_pickup_only = request.move_to_pickup_only;
    if (request.pieces.empty())
        motion->initial_scene = baseline ? baseline->diff() : scene_.snapshot(model)->diff();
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
        for (std::size_t index = 0; index < pieces.size(); ++index)
        {
            const auto& piece = pieces[index];
            try
            {
                poses.push_back(corrected_piece_pose(piece));
            }
            catch (const std::exception& error)
            {
                auto grasp = piece.base.point;
                grasp.z += piece.grasp_height;
                throw std::runtime_error(describe_piece_pose("Scene geometry for snapshot piece " +
                    std::to_string(index + 1) + " (" + piece.color + ")", grasp, piece.gripper_tilt_radians) +
                    ": " + error.what());
            }
        }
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
        motion->initial_scene = scene_.piece_scene(model, pieces, poses, transfer, baseline);
    }

    const auto restore_collisions = motion->initial_scene->getAllowedCollisionMatrix();
    auto piece_move_collisions = restore_collisions;
    auto object_names = motion->initial_scene->getWorld()->getObjectIds();
    std::vector<const moveit::core::AttachedBody*> attached;
    motion->initial_scene->getCurrentState().getAttachedBodies(attached);
    for (const auto* body : attached)
        object_names.push_back(body->getName());
    // Piece and transfer-floor checks are enabled only for this task.
    for (const auto& name : object_names)
    {
        if (name != TRANSFER_FLOOR_ID && name.compare(0, 11, "ludo_piece_") != 0)
            continue;
        piece_move_collisions.setEntry(name, false);
        piece_move_collisions.setDefaultEntry(name, false);
        // Preserve the fixed-base exemption configured by Scene::initialize().
        piece_move_collisions.setEntry(name, "link1", true);
    }
    // Ignore the bowl walls, floor, and both extensions throughout piece moves.
    for (const auto* id : {"ludo_bowl", TALL_BOWL_EXTENSION_ID})
    {
        piece_move_collisions.setEntry(id, true);
        piece_move_collisions.setDefaultEntry(id, true);
    }
    // Gripper contact is enabled separately by the stage below.
    motion->initial_scene->getAllowedCollisionMatrixNonConst() = piece_move_collisions;
    if (!request.pieces.empty())
    {
        const auto gripper_links = gripper_interface_.getLinkNames();
        piece_move_collisions.setEntry("ludo_piece_0", gripper_links, true);
    }
    restore_collisions.getMessage(motion->collision_restore);

    // Attaching and detaching the piece changes its location, but not its name.
    auto collision_names = model->getLinkModelNames();
    collision_names.insert(collision_names.end(), object_names.begin(), object_names.end());
    const collision_detection::AllowedCollisionMatrix release_lift_collisions(collision_names, true);

    // Snapshot and all MTC scene changes remain private until move_piece_execute().
    auto& start_state = motion->initial_scene->getCurrentStateNonConst();
    start_state.setVariablePositions(current->getVariablePositions());
    start_state.update();
    auto starting_scene_generator = std::make_unique<mtc::stages::FixedState>("Starting scene");
    starting_scene_generator->setState(motion->initial_scene);
    motion->task.add(std::move(starting_scene_generator));

    auto& main_container = *motion->task.stages();
    if (!request.pieces.empty())
        motion->add_collision_propagator("Allow gripper contact", piece_move_collisions);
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

        motion->add_collision_propagator("Ignore collisions for release lift", release_lift_collisions);
        motion->add_arm_propagator(main_container, "Lift after release", destination_lift_joint_radians, 0.10, 0.10);

        motion->add_collision_propagator("Restore collisions after release lift", piece_move_collisions);
        // Intermediate tasks end lifted clear of the placed piece. Their end
        // scene/state becomes the starting point for the next pickup.
        if (return_home)
            motion->add_arm_propagator(main_container, "Home pose", default_joints_, 1.0, 1.0);
    }
    RCLCPP_INFO(node_->get_logger(), "Planning complete piece task before execution.");
    if (dice)
    {
        std::lock_guard<std::mutex> lock(prepared_mutex_);
        if (dice != dice_planning_ || dice->consumed || !dice->selected_plan_id.empty() ||
                (dice->completed && !dice->success))
            throw std::runtime_error("Speculative piece planning cancelled before planning started.");
        dice->active_piece_task = motion;
    }
    moveit::core::MoveItErrorCode planned;
    try
    {
        planned = motion->task.plan(1);
    }
    catch (...)
    {
        if (dice)
        {
            std::lock_guard<std::mutex> lock(prepared_mutex_);
            if (dice->active_piece_task.lock() == motion)
                dice->active_piece_task.reset();
        }
        throw;
    }
    if (dice)
    {
        std::lock_guard<std::mutex> lock(prepared_mutex_);
        if (dice->active_piece_task.lock() == motion)
            dice->active_piece_task.reset();
        // MTC can return SUCCESS despite preemption if it found a solution first.
        if (dice != dice_planning_ || dice->consumed || !dice->selected_plan_id.empty() ||
                (dice->completed && !dice->success))
            throw std::runtime_error("Speculative piece planning cancelled after selecting the needed plan.");
    }
    if (planned != moveit::core::MoveItErrorCode::SUCCESS || motion->task.solutions().empty())
    {
        std::ostringstream explanation;
        motion->task.explainFailure(explanation);
        throw std::runtime_error("No complete pick-and-place plan. " + explanation.str());
    }
    return motion;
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
    std::shared_ptr<PreparedPiecePlan> prepared;
    srv::MovePieceExecute::Response response;
    try
    {
        std::size_t expected_revision;
        {
            std::lock_guard<std::mutex> lock(prepared_mutex_);
            const auto found = prepared_pieces_.find(request.plan_id);
            if (found == prepared_pieces_.end())
                throw std::invalid_argument("Unknown or expired piece plan. Plan the move again.");
            prepared = found->second;
            if (prepared->dice && !prepared->dice->selected_plan_id.empty() &&
                    prepared->dice->selected_plan_id != request.plan_id)
                throw std::runtime_error("Only the selected piece plan can execute for this roll.");
            prepared_pieces_.erase(found); // A prepared outcome can only be executed once.
            // Retain the selected plan for next-roll requests arriving during or
            // just after execution, without racing the one-use cache removal.
            active_piece_ = prepared;
            expected_revision = prepared->scene_revision;
            if (prepared->dice)
            {
                if (prepared->dice != dice_planning_ || !prepared->dice->completed ||
                        !prepared->dice->success || prepared->dice->consumed)
                    throw std::runtime_error("The matching dice roll has not completed successfully.");
                expected_revision = prepared->dice->final_revision;
                prepared->dice->consumed = true;
                if (const auto task = prepared->dice->active_piece_task.lock())
                    task->task.preempt();
            }
            prepared_pieces_.clear();
        }
        if (scene_.revision() != expected_revision)
            throw std::runtime_error("Scene changed since planning; prepare the piece move again.");
        for (const auto& motion : prepared->moves)
        {
            try
            {
                const auto current = arm_interface_.getCurrentState(2.0);
                if (!current)
                    throw std::runtime_error("Current robot state is unavailable.");
                require_start_state(*current, motion->initial_scene->getCurrentState(),
                    node_->get_parameter_or<double>("trajectory_execution.allowed_start_tolerance", angles::from_degrees(2.0)));
                moveit_msgs::msg::PlanningScene initial;
                motion->initial_scene->getPlanningSceneDiffMsg(initial);
                scene_.apply_task_scene(initial, motion->collision_restore);
                execute_steps(*motion->task.solutions().front(), *motion);
                ++response.completed_moves;
                scene_.restore_collisions();
            }
            catch (const std::exception& error)
            {
                throw std::runtime_error("Executing " + motion->piece_step_description + " failed: " + error.what());
            }
        }
        response.success = true;
        response.message = prepared->moves.front()->move_to_pickup_only ? "Robot moved to pickup position." :
            "Piece move sequence completed.";
    }
    catch (const std::exception& failure)
    {
        try
        {
            scene_.restore_collisions();
        }
        catch (const std::exception& error)
        {
            RCLCPP_ERROR(node_->get_logger(), "Could not restore piece-move collision permissions: %s", error.what());
        }
        response.success = false;
        response.message = failure.what();
    }
    if (prepared)
    {
        std::lock_guard<std::mutex> lock(prepared_mutex_);
        prepared->completed = true;
        prepared->success = response.success;
        prepared->final_revision = scene_.revision();
    }
    return response;
}

std::shared_ptr<RobotMotion::MotionTask> RobotMotion::prepare_dice_task(
    const srv::RollDice::Request& request,
    const planning_scene::PlanningSceneConstPtr& baseline,
    const moveit::core::RobotState& starting_state,
    const geometry_msgs::msg::Point& release_position)
{
    const auto& pickup_position = request.pickup_position;
    if (!std::isfinite(pickup_position.x) || !std::isfinite(pickup_position.y) || !std::isfinite(pickup_position.z))
        throw std::invalid_argument("Dice pickup must contain finite world coordinates in metres.");
    if (default_joints_.empty())
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    if (!std::all_of(request.joint_offsets.begin(), request.joint_offsets.end(),
                     [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("Dice joint offsets must contain four finite angles.");

    const auto describe_target = [](const char* stage, const geometry_msgs::msg::Point& position) {
        std::ostringstream description;
        description << "Dice " << stage << " at world (x=" << std::fixed << std::setprecision(4)
                    << position.x << ", y=" << position.y << ", z=" << position.z << ") m";
        return description.str();
    };
    const auto dice_arm_target = [&](const char* stage, const geometry_msgs::msg::Point& position, double tilt) {
        try
        {
            return get_arm_target_radians(position, request.joint_offsets, tilt);
        }
        catch (const std::exception& error)
        {
            std::ostringstream message;
            message << describe_target(stage, position) << ", tilt=" << std::fixed << std::setprecision(1)
                    << angles::to_degrees(tilt) << " deg: " << error.what();
            throw std::runtime_error(message.str());
        }
    };
    const auto reachable_dice_tilt = [&](const char* stage, const geometry_msgs::msg::Point& position) {
        auto reference = starting_state;
        const auto intervals = get_tilt_intervals(
            position, angles::from_degrees(-45.0), 0.0, reference, &request.joint_offsets);
        if (intervals.max_tilts_radians.empty())
            throw std::runtime_error(describe_target(stage, position) +
                ", searched tilt=-45.0..0.0 deg: no reachable gripper tilt.");
        // Prefer vertical. Otherwise stay slightly inside the closest feasible
        // interval rather than commanding its joint-limit boundary.
        double tilt = intervals.max_tilts_radians.back();
        if (tilt < 0.0)
            tilt -= std::min(angles::from_degrees(0.1),
                             (tilt - intervals.min_tilts_radians.back()) / 2.0);
        RCLCPP_INFO(node_->get_logger(), "Dice %s tilt: %.1f degrees.", stage, angles::to_degrees(tilt));
        return tilt;
    };

    auto approach_position = pickup_position;
    approach_position.z += 0.03;
    const double release_tilt_radians = angles::from_degrees(-45.0);  // Outward from vertically down.
    // Validate the requested poses before the first gripper or arm motion.
    const double pickup_tilt_radians = reachable_dice_tilt("pickup", pickup_position);
    const auto pickup_joint_radians = dice_arm_target("pickup", pickup_position, pickup_tilt_radians);
    const double approach_tilt_radians = reachable_dice_tilt("approach", approach_position);
    const auto approach_joint_radians = dice_arm_target("approach", approach_position, approach_tilt_radians);
    auto result = std::make_shared<MotionTask>(node_, "dice_roll");
    auto& motion = *result;
    const auto model = arm_interface_.getRobotModel();
    motion.task.setRobotModel(model);
    motion.initial_scene = baseline->diff();

    const auto restore_collisions = motion.initial_scene->getAllowedCollisionMatrix();
    auto pickup_collisions = restore_collisions;
    // Ignore the bowl and both extensions against robot links during lower, close, and lift.
    pickup_collisions.setEntry(
        std::vector<std::string>{"ludo_bowl", TALL_BOWL_EXTENSION_ID}, model->getLinkModelNames(), true);
    auto dice_carry_collisions = restore_collisions;
    // Check the tall extension against the pads during transfer and release.
    dice_carry_collisions.setEntry(
        TALL_BOWL_EXTENSION_ID, std::vector<std::string>{"gripper_left_pad", "gripper_right_pad"}, false);

    restore_collisions.getMessage(motion.collision_restore);

    auto& start_state = motion.initial_scene->getCurrentStateNonConst();
    start_state.setVariablePositions(starting_state.getVariablePositions());
    start_state.update();
    auto starting_scene_generator = std::make_unique<mtc::stages::FixedState>("Starting scene");
    starting_scene_generator->setState(motion.initial_scene);
    motion.task.add(std::move(starting_scene_generator));
    auto& main_container = *motion.task.stages();

    motion.add_gripper_propagator("Open gripper", gripper_joint_target("open_dice"), 0.3, 0.3);
    motion.add_arm_propagator(main_container, "Approach dice", approach_joint_radians, 0.25, 0.5);
    motion.add_collision_propagator("Allow bowl contact", pickup_collisions);

    motion.add_arm_propagator(main_container, "Lower to dice", pickup_joint_radians, 0.01, 0.01);
    mtc::stages::MoveTo* lift_propagator = nullptr;
    mtc::stages::MoveTo* transfer_propagator = nullptr;
    if (!request.move_to_pickup_only)
    {
        auto release = release_position;
        release.z = pickup_position.z + DICE_RELEASE_HEIGHT_OFFSET_M;
        const auto release_joint_radians = dice_arm_target("release", release, release_tilt_radians);
        if (std::abs(release_joint_radians.at("joint1") - pickup_joint_radians.at("joint1")) > std::acos(-1.0))
            throw std::runtime_error("Dice release would cross joint1's angle limit; refusing to start.");
        motion.add_gripper_propagator("Close gripper", gripper_joint_target("close_dice"), 0.3, 0.3);
        lift_propagator = motion.add_arm_propagator(main_container, "Lift dice 3 cm", approach_joint_radians, 0.025, 0.025);
        motion.add_collision_propagator("Check tall extension against pads", dice_carry_collisions);

        transfer_propagator = motion.add_arm_propagator(
            main_container, "Dice transfer above release point", release_joint_radians, 0.10, 0.10);
        motion.add_gripper_propagator("Release dice", gripper_joint_target("open_dice"), 0.3, 0.3);
        motion.add_collision_propagator("Restore bowl collisions", restore_collisions);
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
    return result;
}

srv::RollDicePlan::Response RobotMotion::roll_dice_plan(const srv::RollDicePlan::Request& request)
{
    std::shared_ptr<PreparedPiecePlan> piece;
    {
        std::lock_guard<std::mutex> lock(prepared_mutex_);
        const auto found = prepared_pieces_.find(request.piece_plan_id);
        if (found != prepared_pieces_.end())
            piece = found->second;
        else if (active_piece_ && active_piece_->id == request.piece_plan_id)
            piece = active_piece_;
        if (!piece)
            throw std::invalid_argument("The preceding piece plan is unknown or expired.");
        if (piece->completed && !piece->success)
            throw std::runtime_error("The preceding piece move failed; no next roll can be prepared.");
    }
    if (!piece->final_scene || !piece->dice_release_position)
        throw std::runtime_error("The piece plan has no complete predicted end scene or bowl release position.");

    auto prepared = std::make_shared<PreparedDicePlan>();
    prepared->piece = piece;
    prepared->request.pickup_position = request.pickup_position;
    prepared->request.joint_offsets = request.joint_offsets;
    prepared->motion = prepare_dice_task(prepared->request, piece->final_scene,
                                        piece->final_scene->getCurrentState(), *piece->dice_release_position);
    std::lock_guard<std::mutex> lock(prepared_mutex_);
    const auto found = prepared_pieces_.find(request.piece_plan_id);
    if ((active_piece_ != piece && (found == prepared_pieces_.end() || found->second != piece)) ||
            (piece->completed && !piece->success))
        throw std::runtime_error("The preceding piece move expired or failed while planning the next roll.");
    prepared_dice_id_ = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                        "-dice-" + std::to_string(++next_plan_id_);
    prepared_dice_ = std::move(prepared); // Keep only the most recently prepared roll.
    srv::RollDicePlan::Response response;
    response.success = true;
    response.plan_id = prepared_dice_id_;
    response.message = "Complete dice task planned; robot has not moved.";
    RCLCPP_INFO(node_->get_logger(), "Prepared next dice roll %s from piece plan %s.",
                response.plan_id.c_str(), request.piece_plan_id.c_str());
    return response;
}

srv::RollDice::Response RobotMotion::roll_dice(const srv::RollDice::Request& request)
{
    std::shared_ptr<DicePlanningContext> context;
    std::shared_ptr<PreparedDicePlan> cached;
    if (!request.dice_roll_id.empty())
    {
        context = std::make_shared<DicePlanningContext>();
        context->id = request.dice_roll_id;
    }
    {
        std::lock_guard<std::mutex> lock(prepared_mutex_);
        if (context && (expired_dice_roll_ids_.count(context->id) ||
                        (dice_planning_ && dice_planning_->id == context->id)))
            throw std::invalid_argument("A dice roll ID cannot be reused.");
        if (!request.plan_id.empty())
        {
            if (request.plan_id == prepared_dice_id_)
                cached = prepared_dice_;
            if ((cached && (!cached->piece->completed || !cached->piece->success)) ||
                    (active_piece_ && (!active_piece_->completed || !active_piece_->success)))
            {
                // Reject this roll without invalidating the piece plan it needs.
                // Wake any speculative piece requests submitted for the rejected ID.
                if (context)
                    expired_dice_roll_ids_.insert(context->id);
                dice_plan_ready_.notify_all();
                throw std::runtime_error("The preceding piece move has not completed successfully; refusing to roll.");
            }
        }
        if (dice_planning_)
        {
            if (const auto task = dice_planning_->active_piece_task.lock())
                task->task.preempt();
            expired_dice_roll_ids_.insert(dice_planning_->id);
        }
        prepared_dice_.reset();
        prepared_dice_id_.clear();
        active_piece_.reset();
        prepared_pieces_.clear();
        dice_planning_ = context;
        dice_plan_ready_.notify_all();
    }
    try
    {
        if (context && request.move_to_pickup_only)
            throw std::invalid_argument("Dice outcome planning requires a complete dice roll.");
        const auto& pickup = request.pickup_position;
        if (!std::isfinite(pickup.x) || !std::isfinite(pickup.y) || !std::isfinite(pickup.z) ||
                !std::all_of(request.joint_offsets.begin(), request.joint_offsets.end(),
                             [](double value) { return std::isfinite(value); }))
            throw std::invalid_argument("Dice pickup and joint offsets must contain finite values.");
        scene_.update_bowl();
        const auto current = arm_interface_.getCurrentState(2.0);
        if (!current)
            throw std::runtime_error("Current robot state is unavailable.");
        std::shared_ptr<MotionTask> motion;
        if (cached)
        {
            try
            {
                if (request.move_to_pickup_only)
                    throw std::runtime_error("The cached dice plan is a complete roll, not a pickup-only move.");
                if (scene_.revision() != cached->piece->final_revision)
                    throw std::runtime_error("The planning scene changed after the preceding piece move.");
                const auto& planned_pickup = cached->request.pickup_position;
                if (std::hypot(pickup.x - planned_pickup.x, pickup.y - planned_pickup.y,
                               pickup.z - planned_pickup.z) > 0.003)
                    throw std::runtime_error("The observed dice position moved more than 3 mm since planning.");
                for (std::size_t index = 0; index < request.joint_offsets.size(); ++index)
                    if (std::abs(request.joint_offsets[index] - cached->request.joint_offsets[index]) >
                            angles::from_degrees(0.1))
                        throw std::runtime_error("The dice joint offsets changed since planning.");
                require_start_state(*current, cached->motion->initial_scene->getCurrentState(),
                    node_->get_parameter_or<double>("trajectory_execution.allowed_start_tolerance", angles::from_degrees(2.0)));
                motion = cached->motion;
                RCLCPP_INFO(node_->get_logger(), "Executing cached dice plan %s without replanning.", request.plan_id.c_str());
            }
            catch (const std::exception& error)
            {
                RCLCPP_WARN(node_->get_logger(), "Discarding cached dice plan %s: %s Replanning before motion.",
                            request.plan_id.c_str(), error.what());
            }
        }
        else if (!request.plan_id.empty())
            RCLCPP_WARN(node_->get_logger(), "Dice plan %s is unknown or expired; replanning before motion.",
                        request.plan_id.c_str());
        const auto release_position = scene_.dice_release_position(0.0);
        if (!motion)
            motion = prepare_dice_task(request, scene_.snapshot(arm_interface_.getRobotModel()), *current, release_position);
        const auto& solution = *motion->task.solutions().front();
        if (context)
        {
            std::lock_guard<std::mutex> lock(prepared_mutex_);
            context->scene = motion->initial_scene;
            context->final_state = std::make_shared<moveit::core::RobotState>(solution.end()->scene()->getCurrentState());
            context->release_position = release_position;
            dice_plan_ready_.notify_all();
        }
        moveit_msgs::msg::PlanningScene collision_restore;
        collision_restore.is_diff = true;
        collision_restore.robot_state.is_diff = true;
        collision_restore.allowed_collision_matrix = motion->collision_restore;
        try
        {
            execute_steps(solution, *motion);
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
        if (context)
        {
            std::lock_guard<std::mutex> lock(prepared_mutex_);
            context->success = true;
            context->completed = true;
            context->final_revision = scene_.revision();
            dice_plan_ready_.notify_all();
        }
        return response;
    }
    catch (...)
    {
        if (context)
        {
            std::lock_guard<std::mutex> lock(prepared_mutex_);
            context->completed = true;
            context->success = false;
            dice_plan_ready_.notify_all();
        }
        throw;
    }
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
