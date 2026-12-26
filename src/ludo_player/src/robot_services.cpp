#include <ludo_player/robot_motion.hpp>
#include <ludo_player/bowl_collision.hpp>
#include <ludo_player/transfer_floor.hpp>
#include <ludo_player/joint_coordinate_converter.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <future>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <angles/angles.h>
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
    {"open_piece", 16.0}, // 14: used to be 20, but in crowded areas it's too much
    {"open_dice", 30.0},
    {"close_piece", 8.0},
    {"close_dice", 15.0},
    {"release_piece", 14.0},
}};

constexpr double DICE_RELEASE_HEIGHT_OFFSET = 0.15;
constexpr double TRANSFER_LIFT_FRACTION = 0.45;
constexpr int PICKUP_RADIUS_REDUCTION_STEPS = 10;
constexpr int DIRECT_TRANSFER_RADIUS_REDUCTION_STEPS = 10;
// Field 45 is 74.262 mm from the shoulder; include its rounded-up 1 mm table row.
constexpr int TILT_SELF_COLLISION_CHECK_MAX_DISTANCE_MM = 75;
}  // namespace

struct RobotMotion::MotionTask
{
    MotionTask(const rclcpp::Node::SharedPtr& node, const std::string& name, std::uint64_t motion_safety_generation)
        : task(name, false), node(node), motion_safety_generation(motion_safety_generation)
    {
    }

    mtc::Task task;
    rclcpp::Node::SharedPtr node;
    std::uint64_t motion_safety_generation;
    planning_scene::PlanningScenePtr initial_planning_scene;
    std::map<double, std::shared_ptr<mtc::solvers::PipelinePlanner>> arm_planners_by_speed_scaling;
    std::map<const mtc::Stage*, double> gripper_speed_scaling_by_stage;
    std::map<const mtc::Stage*, double> arm_speed_scaling_by_stage;
    const mtc::Stage* approach_stage = nullptr;
    std::map<const mtc::Stage*, ArmStagePrecision> arm_stage_precision_by_stage;
    std::set<const mtc::Stage*> transfer_workspace_stages;
    moveit_msgs::msg::AllowedCollisionMatrix collision_matrix_to_restore;
    bool move_to_pickup_only = false;
    std::optional<geometry_msgs::msg::Point> calibration_target_position;
    std::string piece_move_description;
    std::vector<const mtc::ContainerBase*> attempted_piece_routes;

    mtc::stages::MoveTo* add_arm_propagator(mtc::ContainerBase& container, const std::string& stage_name,
                                            const ArmJointRadians& target_joint_radians,
                                            double speed_scaling,
                                            const ArmStagePrecision& arm_stage_precision = {})
    {
        if (arm_stage_precision.require_precise_completion &&
            (!std::isfinite(arm_stage_precision.completion_tolerance_degrees) ||
             arm_stage_precision.completion_tolerance_degrees <= 0.0))
            throw std::invalid_argument("Arm completion tolerance must be positive and finite.");
        if (arm_stage_precision.require_precise_start &&
            (!std::isfinite(arm_stage_precision.start_tolerance_degrees) || arm_stage_precision.start_tolerance_degrees <= 0.0))
            throw std::invalid_argument("Arm start tolerance must be positive and finite.");
        auto& planner = arm_planners_by_speed_scaling[speed_scaling];
        if (!planner)
        {
            planner = std::make_shared<mtc::solvers::PipelinePlanner>(node);
            planner->setMaxVelocityScalingFactor(speed_scaling);
            planner->setMaxAccelerationScalingFactor(speed_scaling);
            planner->setProperty("num_planning_attempts", 10u);
        }
        auto arm_move_propagator = std::make_unique<mtc::stages::MoveTo>(stage_name, planner);
        arm_move_propagator->setGroup("arm");
        arm_move_propagator->setGoal(to_named_arm_joint_radians(target_joint_radians));
        arm_move_propagator->setTimeout(10.0);
        arm_move_propagator->restrictDirection(mtc::stages::MoveTo::FORWARD);
        auto* arm_move_stage = arm_move_propagator.get();
        container.insert(std::move(arm_move_propagator));
        arm_speed_scaling_by_stage[arm_move_stage] = speed_scaling;
        if (!approach_stage)
            approach_stage = arm_move_stage;
        arm_stage_precision_by_stage[arm_move_stage] = arm_stage_precision;
        return arm_move_stage;
    }

    void add_gripper_propagator(mtc::ContainerBase& container, const std::string& stage_name,
                                double gripper_joint_position, double speed_scaling)
    {
        auto planner = std::make_shared<mtc::solvers::JointInterpolationPlanner>();
        planner->setMaxVelocityScalingFactor(speed_scaling);
        planner->setMaxAccelerationScalingFactor(speed_scaling);
        auto gripper_move_propagator = std::make_unique<mtc::stages::MoveTo>(stage_name, planner);
        gripper_move_propagator->setGroup("gripper");
        gripper_move_propagator->setGoal(
            std::map<std::string, double>{{"gripper_left_joint", gripper_joint_position}});
        gripper_move_propagator->setTimeout(5.0);
        gripper_move_propagator->restrictDirection(mtc::stages::MoveTo::FORWARD);
        gripper_speed_scaling_by_stage[gripper_move_propagator.get()] = speed_scaling;
        container.insert(std::move(gripper_move_propagator));
    }

    void add_home(const ArmJointRadians& home_arm_joint_radians)
    {
        add_arm_propagator(*task.stages(), "Home pose", home_arm_joint_radians, 1.0);
    }

    void add_collision_propagator(const std::string& stage_name,
                                  const collision_detection::AllowedCollisionMatrix& collision_matrix)
    {
        auto collision_update_stage = std::make_unique<mtc::stages::ModifyPlanningScene>(stage_name);
        collision_update_stage->restrictDirection(mtc::stages::ModifyPlanningScene::FORWARD);
        collision_update_stage->setCallback([collision_matrix](const auto& scene, const auto&)
                                            { scene->getAllowedCollisionMatrixNonConst() = collision_matrix; });
        task.add(std::move(collision_update_stage));
    }

    void add_piece_radius_propagator(mtc::ContainerBase& container, const std::string& stage_name, double radius,
                                     bool report_planning_attempt = false)
    {
        auto radius_update_stage = std::make_unique<mtc::stages::ModifyPlanningScene>(stage_name);
        radius_update_stage->restrictDirection(mtc::stages::ModifyPlanningScene::FORWARD);
        const auto* route = &container;
        radius_update_stage->setCallback([this, radius, report_planning_attempt, route](const auto& scene, const auto&)
        {
            if (report_planning_attempt)
            {
                attempted_piece_routes.push_back(route);
                RCLCPP_INFO(node->get_logger(), "Planning alternative: %s", route->name().c_str());
            }
            set_piece_collision_radius(*scene, radius);
        });
        container.insert(std::move(radius_update_stage));
    }

    void append_piece_route_failures(std::ostream& failure_description) const
    {
        for (const auto* route : attempted_piece_routes)
        {
            failure_description << "\n" << route->name() << ": ";
            if (!route->solutions().empty())
                failure_description << "planned successfully";
            else
            {
                bool failure_reported = false;
                route->traverseRecursively([&failure_description, &failure_reported](const mtc::Stage& stage, unsigned int)
                {
                    if (!dynamic_cast<const mtc::ContainerBase*>(&stage) && stage.numFailures() > 0)
                    {
                        if (failure_reported)
                            failure_description << "; ";
                        failure_description << stage.name() << " failed";
                        for (const auto& failure : stage.failures())
                            if (!failure->comment().empty())
                                failure_description << " (" << failure->comment() << ")";
                        failure_reported = true;
                    }
                    return true;
                });
                if (!failure_reported)
                    failure_description << "no complete route solution";
            }
        }
    }
};


namespace
{
double dice_transfer_rotation(const mtc::SolutionBase& solution, const mtc::Stage* lift_stage,
                              const mtc::Stage* transfer_stage)
{
    double total_joint1_travel_radians = 0.0;
    if (const auto* solution_sequence = dynamic_cast<const mtc::SolutionSequence*>(&solution))
        for (const auto* child_solution : solution_sequence->solutions())
            total_joint1_travel_radians += dice_transfer_rotation(*child_solution, lift_stage, transfer_stage);
    else if (const auto* wrapped_solution = dynamic_cast<const mtc::WrappedSolution*>(&solution))
        total_joint1_travel_radians = dice_transfer_rotation(*wrapped_solution->wrapped(), lift_stage, transfer_stage);
    else if (const auto* subtrajectory_solution = dynamic_cast<const mtc::SubTrajectory*>(&solution))
    {
        if (subtrajectory_solution->creator() != lift_stage && subtrajectory_solution->creator() != transfer_stage)
            return 0.0;
        const auto trajectory = subtrajectory_solution->trajectory();
        if (!trajectory || trajectory->empty())
            throw std::runtime_error("Dice transfer has no trajectory; refusing to start.");
        double previous_joint1_radians = trajectory->getFirstWayPoint().getVariablePosition("joint1");
        for (std::size_t waypoint_index = 0; waypoint_index < trajectory->getWayPointCount(); ++waypoint_index)
        {
            const double joint1_radians =
                trajectory->getWayPoint(waypoint_index).getVariablePosition("joint1");
            if (!std::isfinite(joint1_radians))
                throw std::runtime_error("Dice transfer has an invalid joint1 trajectory; refusing to start.");
            // joint1 is bounded: do not wrap differences across +/- pi.
            total_joint1_travel_radians += std::abs(joint1_radians - previous_joint1_radians);
            previous_joint1_radians = joint1_radians;
        }
    }
    else
        throw std::runtime_error("Unsupported task solution type.");
    return total_joint1_travel_radians;
}

}  // namespace

void RobotMotion::require_planned_motor_start_state(const moveit::core::RobotState& planned_start_state) const
{
    const auto actual_motor_joint_radians = motion_safety_.arm_motor_joint_radians();
    if (!actual_motor_joint_radians)
        throw std::runtime_error("Fresh arm motor feedback is unavailable.");
    const auto planned_motor_joint_radians = joint_coordinate_converter_->apply_calibration_offsets(
        {planned_start_state.getVariablePosition("joint1"), planned_start_state.getVariablePosition("joint2"),
         planned_start_state.getVariablePosition("joint3"), planned_start_state.getVariablePosition("joint4")});
    const double start_tolerance_radians = node_->get_parameter_or<double>(
        "trajectory_execution.allowed_start_tolerance", angles::from_degrees(5.0));
    for (std::size_t joint_index = 0; joint_index < planned_motor_joint_radians.size(); ++joint_index)
        if (std::abs((*actual_motor_joint_radians)[joint_index] - planned_motor_joint_radians[joint_index]) >
            start_tolerance_radians)
            throw std::runtime_error("Robot moved since planning; prepare the motion again.");
}

void RobotMotion::initialize_gripper_poses()
{
    // Calibration: 23 mm pad gap at joint zero; each finger moves half the gap change.
    constexpr double GRIPPER_ZERO_GAP_MM = 23.0;
    constexpr double GRIPPER_JOINT_METRES_PER_GAP_MM = 0.0005;

    const auto& gripper_joint_bounds = gripper_interface_.getRobotModel()->getVariableBounds("gripper_left_joint");
    for (const auto& [pose_name, gap_mm] : GRIPPER_POSE_GAPS_MM)
    {
        if (!std::isfinite(gap_mm) || gap_mm < 0.0)
            throw std::invalid_argument(std::string(pose_name) + ": gripper gap must be finite and nonnegative.");
        const double gripper_joint_position = (gap_mm - GRIPPER_ZERO_GAP_MM) * GRIPPER_JOINT_METRES_PER_GAP_MM;
        if (!std::isfinite(gripper_joint_position) || gripper_joint_position < gripper_joint_bounds.min_position_ ||
            gripper_joint_position > gripper_joint_bounds.max_position_)
            throw std::invalid_argument(std::string(pose_name) + ": " + std::to_string(gap_mm) +
                                        " mm gap exceeds gripper travel limits.");
        gripper_joint_position_by_pose_name_[pose_name] = gripper_joint_position;
        RCLCPP_INFO(node_->get_logger(), "Gripper pose %s: %.3f mm gap, joint position %.6f m.", pose_name, gap_mm,
                    gripper_joint_position);
    }
}

double RobotMotion::gripper_joint_target(const std::string& pose_name) const
{
    const auto gripper_pose_entry = gripper_joint_position_by_pose_name_.find(pose_name);
    if (gripper_pose_entry == gripper_joint_position_by_pose_name_.end())
        throw std::invalid_argument("Unknown gripper pose: " + pose_name);
    return gripper_pose_entry->second;
}

srv::MoveGripper::Response RobotMotion::move_gripper(const srv::MoveGripper::Request& request)
{
    MotionSafety::MotionScope monitored_motion(motion_safety_, request.motion_safety_generation);
    move_gripper_to_joint_position(gripper_joint_target(request.gripper_pose_name));
    srv::MoveGripper::Response response;
    response.success = true;
    response.message = "Gripper reached pose: " + request.gripper_pose_name;
    return response;
}

void RobotMotion::move_gripper_to_joint_position(double gripper_joint_position, bool require_reached_goal)
{
    motion_safety_.require_motion_allowed();
    control_msgs::action::GripperCommand::Goal gripper_goal;
    gripper_goal.command.position = gripper_joint_position;
    if (!gripper_controller_->action_server_is_ready())
        throw std::runtime_error("Gripper controller is unavailable.");

    const auto gripper_goal_handle = motion_safety_.send_goal_and_wait_for_acceptance(
        gripper_controller_, gripper_goal, "Gripper controller did not acknowledge the goal within 2 seconds.");
    motion_safety_.require_motion_allowed();
    if (!gripper_goal_handle)
        throw std::runtime_error("Gripper command was rejected.");
    auto gripper_result_future = gripper_controller_->async_get_result(gripper_goal_handle);
    const auto gripper_deadline_timestamp = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (gripper_result_future.wait_for(std::chrono::milliseconds(10)) != std::future_status::ready)
    {
        motion_safety_.require_motion_allowed();
        if (std::chrono::steady_clock::now() >= gripper_deadline_timestamp)
        {
            gripper_controller_->async_cancel_goal(gripper_goal_handle);
            throw std::runtime_error("Gripper motion timed out.");
        }
    }
    motion_safety_.require_motion_allowed();
    const auto gripper_action_result = gripper_result_future.get();
    if (gripper_action_result.code != rclcpp_action::ResultCode::SUCCEEDED || !gripper_action_result.result ||
        (require_reached_goal && !gripper_action_result.result->reached_goal))
    {
        throw std::runtime_error("Gripper did not complete the requested movement.");
    }
}

void RobotMotion::set_planning_start(planning_scene::PlanningScene& planning_scene, bool use_home_start_state,
                                     const std::string& expected_gripper_pose)
{
    auto& planning_start_state = planning_scene.getCurrentStateNonConst();
    if (use_home_start_state)
    {
        if (!motor_home_joint_radians_)
            throw std::runtime_error("The home joint positions are not configured.");
        planning_start_state.setToDefaultValues();
        planning_start_state.setVariablePositions(to_named_arm_joint_radians(nominal_home_joint_radians()));
        // Lookahead starts with the opening left by the preceding task.
        planning_start_state.setVariablePosition("gripper_left_joint", gripper_joint_target(expected_gripper_pose));
    }
    else
    {
        const auto current_robot_state = arm_interface_.getCurrentState(2.0);
        if (!current_robot_state)
            throw std::runtime_error("Current robot state is unavailable.");
        planning_start_state.setVariablePositions(current_robot_state->getVariablePositions());
    }
    planning_start_state.update();
}

void RobotMotion::require_plan_active(const std::string& plan_id) const
{
    motion_safety_.require_motion_allowed();
    if (plan_discard_timestamp_by_id_.count(plan_id))
        throw std::runtime_error("Motion planning cancelled.");
}

void RobotMotion::plan_task(const std::shared_ptr<MotionTask>& motion_task, const std::string& plan_id)
{
    {
        std::lock_guard<std::mutex> lock(plan_state_mutex_);
        require_plan_active(plan_id);
        active_plan_id_ = plan_id;
        active_planning_task_ = motion_task;
    }
    moveit::core::MoveItErrorCode planning_result;
    try
    {
        planning_result = motion_task->task.plan(1);
    }
    catch (...)
    {
        std::lock_guard<std::mutex> lock(plan_state_mutex_);
        active_planning_task_.reset();
        active_plan_id_.clear();
        throw;
    }
    {
        std::lock_guard<std::mutex> lock(plan_state_mutex_);
        active_planning_task_.reset();
        active_plan_id_.clear();
        // MTC may return SUCCESS after preemption if it found a solution first.
        require_plan_active(plan_id);
    }
    if (planning_result != moveit::core::MoveItErrorCode::SUCCESS || motion_task->task.solutions().empty())
    {
        std::ostringstream failure_description;
        motion_task->task.explainFailure(failure_description);
        motion_task->append_piece_route_failures(failure_description);
        throw std::runtime_error("No complete motion plan. " + failure_description.str());
    }
}

srv::DiscardPlans::Response RobotMotion::discard_plans(const srv::DiscardPlans::Request& request)
{
    std::lock_guard<std::mutex> lock(plan_state_mutex_);
    const auto current_timestamp = std::chrono::steady_clock::now();
    // Cancellation can arrive before the queued planning request. Retain its
    // marker briefly; unknown/already failed IDs must not accumulate forever.
    for (auto discarded_plan_entry = plan_discard_timestamp_by_id_.begin();
         discarded_plan_entry != plan_discard_timestamp_by_id_.end();)
        if (current_timestamp - discarded_plan_entry->second > std::chrono::minutes(30))
            discarded_plan_entry = plan_discard_timestamp_by_id_.erase(discarded_plan_entry);
        else
            ++discarded_plan_entry;
    for (const auto& plan_id : request.plan_ids)
    {
        if (plan_id.empty())
            continue;
        const auto removed_plan_count =
            piece_motion_tasks_by_plan_id_.erase(plan_id) + dice_motion_tasks_by_plan_id_.erase(plan_id);
        if (!removed_plan_count)
            plan_discard_timestamp_by_id_[plan_id] = std::chrono::steady_clock::now();
        if (active_plan_id_ == plan_id)
            if (const auto active_motion_task = active_planning_task_.lock())
                active_motion_task->task.preempt();
    }
    srv::DiscardPlans::Response response;
    response.success = true;
    response.message = "Plans discarded; cancellation requested for affected planning.";
    return response;
}

srv::MovePiecePlan::Response RobotMotion::move_piece_plan(const srv::MovePiecePlan::Request& request)
{
    if (request.piece_moves.empty() || request.piece_moves.size() > 4)
        throw std::invalid_argument("A piece plan must contain one to four moves.");
    if (request.piece_moves.size() > 1 && std::any_of(request.piece_moves.begin(), request.piece_moves.end(),
            [](const auto& move) { return move.move_to_pickup_only; }))
        throw std::invalid_argument("A pickup-only calibration move must be requested on its own.");
    if (!std::isfinite(request.initial_pickup_piece_radius_multiplier) ||
        request.initial_pickup_piece_radius_multiplier < 0.0 || request.initial_pickup_piece_radius_multiplier > 1.0)
        throw std::invalid_argument("The piece collision radius multiplier must be finite and between 0 and 1.");
    const auto& plan_id = request.plan_id;
    if (plan_id.empty())
        throw std::invalid_argument("A caller-generated plan ID is required.");
    {
        std::lock_guard<std::mutex> lock(plan_state_mutex_);
        require_plan_active(plan_id);
    }
    std::vector<std::shared_ptr<MotionTask>> motion_tasks;
    auto initial_planning_scene = scene_.environment_scene(arm_interface_.getRobotModel());
    set_planning_start(*initial_planning_scene, request.use_home_start_state, "open_dice");
    planning_scene::PlanningSceneConstPtr planning_scene_before_move = initial_planning_scene;
    for (const auto& move : request.piece_moves)
    {
        const auto move_label = "move " + std::to_string(motion_tasks.size() + 1) + " of " +
                                std::to_string(request.piece_moves.size()) +
                                (move.observed_pieces.empty() ? std::string() : " (" + move.observed_pieces.front().color + " piece)");
        std::shared_ptr<MotionTask> piece_motion_task;
        try
        {
            piece_motion_task = prepare_piece_task(move, planning_scene_before_move,
                                                   request.initial_pickup_piece_radius_multiplier);
            if (motion_tasks.size() + 1 == request.piece_moves.size() && !move.move_to_pickup_only)
                piece_motion_task->add_home(nominal_home_joint_radians());
            RCLCPP_INFO(node_->get_logger(), "Planning %s before execution.", move_label.c_str());
            plan_task(piece_motion_task, plan_id);
        }
        catch (const std::exception& error)
        {
            srv::MovePiecePlan::Response response;
            response.success = false;
            response.message = "Planning " + move_label + " failed: " + error.what();
            response.failed_move_index = static_cast<std::int32_t>(motion_tasks.size());
            return response;
        }
        piece_motion_task->piece_move_description = move_label;
        auto scene_after_move = piece_motion_task->task.solutions().front()->end()->scene()->diff();
        scene_after_move->getAllowedCollisionMatrixNonConst() =
            collision_detection::AllowedCollisionMatrix(piece_motion_task->collision_matrix_to_restore);
        planning_scene_before_move = std::move(scene_after_move);
        motion_tasks.push_back(std::move(piece_motion_task));
    }
    std::lock_guard<std::mutex> lock(plan_state_mutex_);
    require_plan_active(plan_id);
    srv::MovePiecePlan::Response response;
    response.plan_id = plan_id;
    piece_motion_tasks_by_plan_id_[response.plan_id] = std::move(motion_tasks);
    response.success = true;
    response.message = "Complete piece task planned; robot has not moved.";
    return response;
}

std::shared_ptr<RobotMotion::MotionTask>
RobotMotion::prepare_piece_task(const msg::PieceMove& request,
                                const planning_scene::PlanningSceneConstPtr& planning_scene_before_move,
                                double initial_pickup_piece_radius_multiplier)
{
    if (!request.move_to_pickup_only && request.observed_pieces.empty())
        throw std::invalid_argument("Pickup requires a camera snapshot with the selected piece first.");
    if (!request.move_to_pickup_only && !motor_home_joint_radians_)
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    const auto& pickup_position = request.pickup_position;
    const auto& lifted_pickup_position = request.lifted_pickup_position;
    const auto& destination_position = request.destination_position;
    const auto& lifted_destination_position = request.lifted_destination_position;
    for (const auto& point : {pickup_position, lifted_pickup_position})
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
            throw std::invalid_argument("Pickup and lifted positions must contain finite world coordinates.");
    if (std::hypot(pickup_position.x - lifted_pickup_position.x, pickup_position.y - lifted_pickup_position.y) >
            1e-9 ||
        lifted_pickup_position.z <= pickup_position.z)
        throw std::invalid_argument("The lifted position must be vertically above the pickup position.");
    if (!request.move_to_pickup_only)
    {
        for (const auto& point : {destination_position, lifted_destination_position})
            if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
                throw std::invalid_argument(
                    "Destination and lifted destination must contain finite world coordinates.");
        if (std::hypot(destination_position.x - lifted_destination_position.x,
                       destination_position.y - lifted_destination_position.y) > 1e-9 ||
            lifted_destination_position.z <= destination_position.z)
            throw std::invalid_argument("The lifted destination must be vertically above the destination.");
    }
    const auto& planned_start_state = planning_scene_before_move->getCurrentState();

    const auto pickup_joint_radians =
        get_arm_target_radians("Piece pickup", pickup_position, request.pickup_tilt_radians);
    const auto lifted_joint_radians = get_arm_target_radians("Piece above pickup", lifted_pickup_position,
                                                            request.lifted_pickup_tilt_radians);
    auto pickup_transfer_lift_joint_radians = pickup_joint_radians;
    for (std::size_t joint_index = 0; joint_index < ARM_JOINT_COUNT; ++joint_index)
        pickup_transfer_lift_joint_radians[joint_index] +=
            TRANSFER_LIFT_FRACTION * (lifted_joint_radians[joint_index] - pickup_transfer_lift_joint_radians[joint_index]);
    ArmJointRadians release_joint_radians{};
    ArmJointRadians destination_lift_joint_radians{};
    ArmJointRadians destination_transfer_lift_joint_radians{};
    if (!request.move_to_pickup_only)
    {
        release_joint_radians = get_arm_target_radians("Piece placement", destination_position,
                                                      request.destination_tilt_radians);
        destination_lift_joint_radians =
            get_arm_target_radians("Piece above placement", lifted_destination_position,
                                   request.lifted_destination_tilt_radians);
        destination_transfer_lift_joint_radians = release_joint_radians;
        for (std::size_t joint_index = 0; joint_index < ARM_JOINT_COUNT; ++joint_index)
            destination_transfer_lift_joint_radians[joint_index] +=
                TRANSFER_LIFT_FRACTION *
                (destination_lift_joint_radians[joint_index] - destination_transfer_lift_joint_radians[joint_index]);
    }

    auto motion = std::make_shared<MotionTask>(node_, "piece_move", motion_safety_.stop_generation());
    moveit_msgs::msg::Constraints piece_transfer_constraints;
    moveit_msgs::msg::Constraints direct_piece_transfer_constraints;
    Eigen::Isometry3d lifted_destination_piece_transform = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d release_piece_transform = Eigen::Isometry3d::Identity();
    const auto robot_model = arm_interface_.getRobotModel();
    motion->task.setRobotModel(robot_model);
    motion->move_to_pickup_only = request.move_to_pickup_only;
    if (request.move_to_pickup_only)
        motion->calibration_target_position = pickup_position;
    if (request.observed_pieces.empty())
        motion->initial_planning_scene = planning_scene_before_move->diff();
    else
    {
        auto piece_snapshots = request.observed_pieces;
        auto& selected_piece_snapshot = piece_snapshots.front();
        if (std::hypot(pickup_position.x - selected_piece_snapshot.board_contact_position.point.x,
                       pickup_position.y - selected_piece_snapshot.board_contact_position.point.y) > 1e-9)
            throw std::invalid_argument("The first snapshot piece must match the pickup position.");
        std::vector<geometry_msgs::msg::Pose> observed_piece_poses;
        for (const auto& piece_snapshot : piece_snapshots)
            observed_piece_poses.push_back(observed_piece_pose(piece_snapshot));
        motion->initial_planning_scene = scene_.piece_scene(piece_snapshots, observed_piece_poses,
                                                            planning_scene_before_move);
        if (!request.move_to_pickup_only)
        {
            moveit::core::RobotState transfer_robot_state(robot_model);
            transfer_robot_state.setToDefaultValues();
            transfer_robot_state.setVariablePositions(to_named_arm_joint_radians(pickup_joint_radians));
            transfer_robot_state.update();
            const Eigen::Isometry3d pickup_grasp_transform =
                transfer_robot_state.getGlobalLinkTransform("piece_grasp_frame");
            transfer_robot_state.setVariablePositions(to_named_arm_joint_radians(destination_transfer_lift_joint_radians));
            transfer_robot_state.update();
            const Eigen::Isometry3d destination_grasp_transform =
                transfer_robot_state.getGlobalLinkTransform("piece_grasp_frame");
            const auto& pickup_piece_transform = motion->initial_planning_scene->getFrameTransform("ludo_piece_0");
            const Eigen::Isometry3d grasp_to_piece_transform = pickup_grasp_transform.inverse() * pickup_piece_transform;
            lifted_destination_piece_transform = destination_grasp_transform * grasp_to_piece_transform;
            piece_transfer_constraints = make_piece_transfer_constraints(
                pickup_grasp_transform.translation(), destination_grasp_transform.translation());
            transfer_robot_state.setVariablePositions(to_named_arm_joint_radians(release_joint_radians));
            transfer_robot_state.update();
            const Eigen::Isometry3d release_grasp_transform =
                transfer_robot_state.getGlobalLinkTransform("piece_grasp_frame");
            release_piece_transform = release_grasp_transform * grasp_to_piece_transform;
            direct_piece_transfer_constraints = make_piece_transfer_constraints(
                pickup_grasp_transform.translation(), release_grasp_transform.translation());
        }
    }

    const auto collision_matrix_before_motion = motion->initial_planning_scene->getAllowedCollisionMatrix();
    auto piece_move_collisions = collision_matrix_before_motion;
    auto collision_object_ids = motion->initial_planning_scene->getWorld()->getObjectIds();
    // Reserve its collision rules now; the floor geometry is added only after lifting.
    collision_object_ids.push_back(TRANSFER_FLOOR_ID);
    std::vector<const moveit::core::AttachedBody*> attached_bodies;
    motion->initial_planning_scene->getCurrentState().getAttachedBodies(attached_bodies);
    for (const auto* body : attached_bodies)
        collision_object_ids.push_back(body->getName());
    // Piece and transfer-floor checks are enabled only for this task.
    for (const auto& collision_object_id : collision_object_ids)
    {
        if (collision_object_id != TRANSFER_FLOOR_ID && collision_object_id.compare(0, 11, "ludo_piece_") != 0)
            continue;
        piece_move_collisions.setEntry(collision_object_id, false);
        piece_move_collisions.setDefaultEntry(collision_object_id, false);
        // Preserve the fixed-base exemption configured by Scene::initialize().
        piece_move_collisions.setEntry(collision_object_id, "link1", true);
    }
    // The virtual floor constrains the gripper and carried piece; arm links may cross it.
    const auto gripper_links = gripper_interface_.getLinkNames();
    piece_move_collisions.setEntry(TRANSFER_FLOOR_ID, robot_model->getLinkModelNames(), true);
    piece_move_collisions.setEntry(TRANSFER_FLOOR_ID, gripper_links, false);
    // Gripper contact is enabled separately by the stage below.
    motion->initial_planning_scene->getAllowedCollisionMatrixNonConst() = piece_move_collisions;
    if (!request.observed_pieces.empty())
    {
        piece_move_collisions.setEntry("ludo_piece_0", gripper_links, true);
    }
    collision_matrix_before_motion.getMessage(motion->collision_matrix_to_restore);

    // Attaching and detaching the piece changes its location, but not its name.
    auto collision_entity_names = robot_model->getLinkModelNames();
    collision_entity_names.insert(collision_entity_names.end(), collision_object_ids.begin(),
                                  collision_object_ids.end());
    const collision_detection::AllowedCollisionMatrix release_lift_collisions(collision_entity_names, true);

    // All MTC scene changes remain private until execution.
    auto& planning_start_state = motion->initial_planning_scene->getCurrentStateNonConst();
    planning_start_state.setVariablePositions(planned_start_state.getVariablePositions());
    planning_start_state.update();
    auto starting_scene_generator = std::make_unique<mtc::stages::FixedState>("Starting scene");
    starting_scene_generator->setState(motion->initial_planning_scene);
    motion->task.add(std::move(starting_scene_generator));

    auto& task_container = *motion->task.stages();
    if (!request.observed_pieces.empty())
        motion->add_collision_propagator("Allow gripper contact", piece_move_collisions);
    motion->add_arm_propagator(task_container, "Approach pickup", lifted_joint_radians, 0.5);
    motion->add_gripper_propagator(task_container, "Open gripper", gripper_joint_target("open_piece"), 0.2);
    auto pickup_fallbacks = std::make_unique<mtc::Fallbacks>("Pick up piece");
    const int pickup_radius_step_count = initial_pickup_piece_radius_multiplier > 0.0 ? PICKUP_RADIUS_REDUCTION_STEPS : 0;
    for (int pickup_radius_step = 0; pickup_radius_step <= pickup_radius_step_count; ++pickup_radius_step)
    {
        const double pickup_radius_multiplier = initial_pickup_piece_radius_multiplier *
            (PICKUP_RADIUS_REDUCTION_STEPS - pickup_radius_step) / PICKUP_RADIUS_REDUCTION_STEPS;
        std::ostringstream pickup_route_name;
        pickup_route_name << "Pickup at " << std::fixed << std::setprecision(1)
                          << 100.0 * pickup_radius_multiplier << "% piece radius";
        auto pickup_route = std::make_unique<mtc::SerialContainer>(pickup_route_name.str());
        motion->add_piece_radius_propagator(*pickup_route, "Set pickup piece radii",
                                           PIECE_COLLISION_RADIUS * pickup_radius_multiplier, true);
        motion->add_arm_propagator(*pickup_route, "Lower to pickup", pickup_joint_radians, 0.025,
                                   ArmStagePrecision{true, true, 0.5, 0.5});
        if (!request.move_to_pickup_only)
        {
            motion->add_gripper_propagator(*pickup_route, "Close gripper", gripper_joint_target("close_piece"), 0.3);
            auto attach_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Attach piece");
            attach_propagator->restrictDirection(mtc::stages::ModifyPlanningScene::FORWARD);
            attach_propagator->attachObject("ludo_piece_0", "piece_grasp_frame");
            pickup_route->add(std::move(attach_propagator));
            motion->add_arm_propagator(*pickup_route, "Lift slightly", pickup_transfer_lift_joint_radians, 0.025);
        }
        pickup_fallbacks->add(std::move(pickup_route));
    }
    motion->task.add(std::move(pickup_fallbacks));
    if (request.move_to_pickup_only)
        motion->add_piece_radius_propagator(task_container, "Restore full piece radii after pickup",
                                           PIECE_COLLISION_RADIUS);
    else
    {
        auto transfer_fallbacks = std::make_unique<mtc::Fallbacks>("Transfer to destination");
        const auto add_transfer_route = [&](bool use_lifted_destination, double transfer_radius_multiplier)
        {
            std::ostringstream transfer_route_name;
            transfer_route_name << (use_lifted_destination ? "Via lifted destination" : "Direct destination")
                                << " at " << std::fixed << std::setprecision(1)
                                << 100.0 * transfer_radius_multiplier << "% piece radius";
            auto transfer_route = std::make_unique<mtc::SerialContainer>(transfer_route_name.str());
            motion->add_piece_radius_propagator(*transfer_route, "Set transfer piece radii",
                                               PIECE_COLLISION_RADIUS * transfer_radius_multiplier, true);
            const auto& destination_piece_transform =
                use_lifted_destination ? lifted_destination_piece_transform : release_piece_transform;
            auto transfer_floor_propagator =
                std::make_unique<mtc::stages::ModifyPlanningScene>("Add transfer floor after lift");
            transfer_floor_propagator->restrictDirection(mtc::stages::ModifyPlanningScene::FORWARD);
            transfer_floor_propagator->setCallback([destination_piece_transform](const auto& scene, const auto&)
            {
                auto& lifted_robot_state = scene->getCurrentStateNonConst();
                lifted_robot_state.update();
                const auto* lifted_piece = lifted_robot_state.getAttachedBody("ludo_piece_0");
                if (!lifted_piece)
                    throw std::runtime_error("Cannot add the transfer floor without the attached piece.");
                // Match the floor to this route's physical endpoint, including its actual tilt.
                const auto transfer_floor =
                    make_transfer_floor(lifted_piece->getGlobalPose(), destination_piece_transform);
                if (!scene->processCollisionObjectMsg(transfer_floor))
                    throw std::runtime_error("Could not add the piece transfer floor after lifting.");
                std_msgs::msg::ColorRGBA floor_color;
                floor_color.g = 0.7;
                floor_color.b = 1.0;
                floor_color.a = 0.4;
                scene->setObjectColor(TRANSFER_FLOOR_ID, floor_color);
            });
            transfer_route->add(std::move(transfer_floor_propagator));
            auto* transfer_stage = motion->add_arm_propagator(
                *transfer_route, use_lifted_destination ? "Move to lifted destination" : "Move to destination",
                use_lifted_destination ? destination_transfer_lift_joint_radians : release_joint_radians,
                0.1, ArmStagePrecision{true});
            transfer_stage->setPathConstraints(
                use_lifted_destination ? piece_transfer_constraints : direct_piece_transfer_constraints);
            motion->transfer_workspace_stages.insert(transfer_stage);
            auto remove_floor_propagator =
                std::make_unique<mtc::stages::ModifyPlanningScene>("Remove transfer floor before lowering or release");
            remove_floor_propagator->restrictDirection(mtc::stages::ModifyPlanningScene::FORWARD);
            remove_floor_propagator->removeObject(TRANSFER_FLOOR_ID);
            transfer_route->add(std::move(remove_floor_propagator));
            if (use_lifted_destination)
                motion->add_arm_propagator(*transfer_route, "Lower to destination", release_joint_radians,
                                           0.025, ArmStagePrecision{true});
            transfer_fallbacks->add(std::move(transfer_route));
        };
        add_transfer_route(true, 1.0);
        add_transfer_route(false, 1.0);
        for (int direct_transfer_radius_step = 1;
             direct_transfer_radius_step <= DIRECT_TRANSFER_RADIUS_REDUCTION_STEPS; ++direct_transfer_radius_step)
            add_transfer_route(false, static_cast<double>(DIRECT_TRANSFER_RADIUS_REDUCTION_STEPS -
                                                          direct_transfer_radius_step) /
                                       DIRECT_TRANSFER_RADIUS_REDUCTION_STEPS);
        motion->task.add(std::move(transfer_fallbacks));
        motion->add_collision_propagator("Ignore collisions for release lift", release_lift_collisions);
        // Restore geometry only after allowing the modeled contact at the release pose.
        motion->add_piece_radius_propagator(task_container, "Restore full piece radii before release",
                                           PIECE_COLLISION_RADIUS);
        motion->add_gripper_propagator(task_container, "Release piece slowly", gripper_joint_target("release_piece"), 0.05);
        auto detach_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Place piece");
        detach_propagator->restrictDirection(mtc::stages::ModifyPlanningScene::FORWARD);
        detach_propagator->detachObject("ludo_piece_0", "piece_grasp_frame");
        motion->task.add(std::move(detach_propagator));
        // motion->add_gripper_propagator(task_container, "Open gripper after placement", gripper_joint_target("open_piece"), 0.3);

        motion->add_arm_propagator(task_container, "Lift after release", destination_lift_joint_radians, 0.10);

        motion->add_collision_propagator("Restore collisions after release lift", piece_move_collisions);
        // The sequence planner adds the home return to the final move only.
        // Intermediate moves end lifted clear of the placed piece.
    }
    return motion;
}

void RobotMotion::preflight_steps(const mtc::SolutionBase& solution, const MotionTask& motion) const
{
    motion_safety_.require_motion_allowed();
    if (motion.motion_safety_generation != motion_safety_.stop_generation())
        throw std::runtime_error("Motion plan predates a safety stop; prepare the motion again.");
    if (const auto* solution_sequence = dynamic_cast<const mtc::SolutionSequence*>(&solution))
        for (const auto* child_solution : solution_sequence->solutions())
            preflight_steps(*child_solution, motion);
    else if (const auto* wrapped_solution = dynamic_cast<const mtc::WrappedSolution*>(&solution))
        preflight_steps(*wrapped_solution->wrapped(), motion);
    else if (const auto* subtrajectory_solution = dynamic_cast<const mtc::SubTrajectory*>(&solution))
    {
        const auto arm_speed_scaling_entry = motion.arm_speed_scaling_by_stage.find(subtrajectory_solution->creator());
        const auto trajectory = subtrajectory_solution->trajectory();
        if (arm_speed_scaling_entry != motion.arm_speed_scaling_by_stage.end() && trajectory && !trajectory->empty())
        {
            moveit_msgs::msg::RobotTrajectory nominal_trajectory;
            trajectory->getRobotTrajectoryMsg(nominal_trajectory);
            try
            {
                joint_coordinate_converter_->convert_trajectory(nominal_trajectory.joint_trajectory,
                                                                   arm_speed_scaling_entry->second);
            }
            catch (const std::exception& error)
            {
                throw std::runtime_error(subtrajectory_solution->creator()->name() +
                                         ": calibration preflight failed: " + error.what());
            }
        }
    }
}

void RobotMotion::execute_steps(const mtc::SolutionBase& solution, const MotionTask& motion)
{
    motion_safety_.require_motion_allowed();
    if (motion.motion_safety_generation != motion_safety_.stop_generation())
        throw std::runtime_error("Motion plan predates a safety stop; prepare the motion again.");
    if (const auto* solution_sequence = dynamic_cast<const mtc::SolutionSequence*>(&solution))
        for (const auto* child_solution : solution_sequence->solutions())
            execute_steps(*child_solution, motion);
    else if (const auto* wrapped_solution = dynamic_cast<const mtc::WrappedSolution*>(&solution))
        execute_steps(*wrapped_solution->wrapped(), motion);
    else if (const auto* subtrajectory_solution = dynamic_cast<const mtc::SubTrajectory*>(&solution))
    {
        if (dynamic_cast<const mtc::stages::FixedState*>(subtrajectory_solution->creator()))
            return;
        RCLCPP_INFO(node_->get_logger(), "Execute: %s", subtrajectory_solution->creator()->name().c_str());
        const auto trajectory = subtrajectory_solution->trajectory();
        const auto gripper_speed_scaling_entry =
            motion.gripper_speed_scaling_by_stage.find(subtrajectory_solution->creator());
        if (gripper_speed_scaling_entry != motion.gripper_speed_scaling_by_stage.end())
        {
            const double target_joint_position =
                subtrajectory_solution->end()->scene()->getCurrentState().getVariablePosition("gripper_left_joint");
            if (gripper_speed_scaling_entry->second < 0.3)
            {
                const auto actual_state = arm_interface_.getCurrentState(2.0);
                if (!actual_state)
                    throw std::runtime_error("Current robot state is unavailable.");
                move_gripper_gradually(actual_state->getVariablePosition("gripper_left_joint"),
                                       target_joint_position, gripper_speed_scaling_entry->second);
            }
            else // Match MoveIt's action-result handling, including successful contact stops.
                move_gripper_to_joint_position(target_joint_position, false);
        }
        else if (trajectory && !trajectory->empty())
        {
            const bool show_transfer_workspace = motion.transfer_workspace_stages.count(subtrajectory_solution->creator()) > 0;
            if (show_transfer_workspace)
            {
                const auto& transfer_constraints = subtrajectory_solution->creator()->properties()
                    .get<moveit_msgs::msg::Constraints>("path_constraints");
                scene_.publish_transfer_constraint_marker(&transfer_constraints);
            }
            const auto arm_speed_scaling_entry = motion.arm_speed_scaling_by_stage.find(subtrajectory_solution->creator());
            const auto& arm_stage_precision = motion.arm_stage_precision_by_stage.at(subtrajectory_solution->creator());
            bool replan_approach = false;
            if (subtrajectory_solution->creator() == motion.approach_stage)
            {
                const auto actual_state = arm_interface_.getCurrentState(2.0);
                if (!actual_state)
                    throw std::runtime_error("Current robot state is unavailable.");
                replan_approach = std::abs(actual_state->getVariablePosition("gripper_left_joint") -
                                          trajectory->getFirstWayPoint().getVariablePosition("gripper_left_joint")) > 0.001;
            }
            if (replan_approach)
            {
                ArmJointRadians target_joint_radians;
                for (std::size_t joint_index = 0; joint_index < ARM_JOINT_COUNT; ++joint_index)
                    target_joint_radians[joint_index] =
                        trajectory->getLastWayPoint().getVariablePosition(ARM_JOINT_NAMES[joint_index]);
                plan_and_execute_arm_to_joint_target(target_joint_radians, subtrajectory_solution->creator()->name(),
                                                      arm_speed_scaling_entry->second, arm_stage_precision);
            }
            else // Reuse the prepared arm path when its gripper geometry still matches.
            {
                moveit_msgs::msg::RobotTrajectory arm_trajectory;
                trajectory->getRobotTrajectoryMsg(arm_trajectory);
                execute_arm_trajectory(std::move(arm_trajectory.joint_trajectory),
                                       subtrajectory_solution->creator()->name(),
                                       arm_speed_scaling_entry->second,
                                       arm_stage_precision);
            }
            if (show_transfer_workspace)
                scene_.publish_transfer_constraint_marker();
        }
        else
        {
            moveit_msgs::msg::PlanningScene planning_scene_diff;
            subtrajectory_solution->end()->scene()->getPlanningSceneDiffMsg(planning_scene_diff);
            scene_.apply_task_scene(planning_scene_diff);
        }
    }
    else
        throw std::runtime_error("Unsupported task solution type.");
}

srv::MovePieceExecute::Response RobotMotion::move_piece_execute(const srv::MovePieceExecute::Request& request)
{
    MotionSafety::MotionScope monitored_motion(motion_safety_);
    std::vector<std::shared_ptr<MotionTask>> motion_tasks;
    srv::MovePieceExecute::Response response;
    try
    {
        {
            std::lock_guard<std::mutex> lock(plan_state_mutex_);
            const auto prepared_plan_entry = piece_motion_tasks_by_plan_id_.find(request.plan_id);
            if (prepared_plan_entry == piece_motion_tasks_by_plan_id_.end())
                throw std::invalid_argument("Unknown or released piece plan. Plan the move again.");
            motion_tasks = std::move(prepared_plan_entry->second);
            piece_motion_tasks_by_plan_id_.erase(prepared_plan_entry); // A plan can only be executed once.
        }
        // Validate the entire batch in motor coordinates before the first movement.
        for (const auto& motion : motion_tasks)
            preflight_steps(*motion->task.solutions().front(), *motion);
        for (const auto& motion : motion_tasks)
        {
            try
            {
                require_planned_motor_start_state(motion->initial_planning_scene->getCurrentState());
                moveit_msgs::msg::PlanningScene initial_scene_message;
                motion->initial_planning_scene->getPlanningSceneMsg(initial_scene_message);
                scene_.apply_task_scene(initial_scene_message, motion->collision_matrix_to_restore);
                execute_steps(*motion->task.solutions().front(), *motion);
                ++response.completed_move_count;
                scene_.restore_collisions();
            }
            catch (const std::exception& error)
            {
                throw std::runtime_error("Executing " + motion->piece_move_description + " failed: " + error.what());
            }
        }
        if (const auto& calibration_target_position = motion_tasks.front()->calibration_target_position)
            response.joint_offsets_radians = joint_calibration_map_.interpolate(
                {calibration_target_position->x, calibration_target_position->y});
        response.success = true;
        response.message = motion_tasks.front()->move_to_pickup_only ? "Robot moved to pickup position."
                                                                     : "Piece move sequence completed.";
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
    return response;
}

std::shared_ptr<RobotMotion::MotionTask>
RobotMotion::prepare_dice_task(const srv::RollDicePlan::Request& request,
                               const planning_scene::PlanningSceneConstPtr& planning_scene_before_move,
                               const geometry_msgs::msg::Point& release_position, const std::string& plan_id)
{
    const auto& starting_state = planning_scene_before_move->getCurrentState();
    const auto& pickup_position = request.pickup_position;
    if (!std::isfinite(pickup_position.x) || !std::isfinite(pickup_position.y) ||
        !std::isfinite(pickup_position.z))
        throw std::invalid_argument("Dice pickup must contain finite world coordinates in metres.");
    if (!motor_home_joint_radians_)
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    const auto describe_target = [](const char* stage_description, const geometry_msgs::msg::Point& target_position)
    {
        std::ostringstream description;
        description << "Dice " << stage_description << " at world (x=" << std::fixed << std::setprecision(4)
                    << target_position.x << ", y=" << target_position.y << ", z=" << target_position.z << ") m";
        return description.str();
    };
    const auto reachable_dice_tilt =
        [&](const char* stage_description, const geometry_msgs::msg::Point& target_position)
    {
        auto tilt_search_robot_state = starting_state;
        const auto reachable_tilt_intervals = get_tilt_intervals(target_position, angles::from_degrees(-45.0), 0.0,
                                                                 tilt_search_robot_state);
        if (reachable_tilt_intervals.max_tilts_radians.empty())
            throw std::runtime_error(describe_target(stage_description, target_position) +
                                     ", searched tilt=-45.0..0.0 deg: no reachable gripper tilt.");
        // Prefer vertical. Otherwise stay slightly inside the closest feasible
        // interval rather than commanding its joint-limit boundary.
        double gripper_tilt_radians = reachable_tilt_intervals.max_tilts_radians.back();
        if (gripper_tilt_radians < 0.0)
            gripper_tilt_radians -=
                std::min(angles::from_degrees(0.1),
                         (gripper_tilt_radians - reachable_tilt_intervals.min_tilts_radians.back()) / 2.0);
        RCLCPP_INFO(node_->get_logger(), "Dice %s tilt: %.1f degrees.", stage_description,
                    angles::to_degrees(gripper_tilt_radians));
        return gripper_tilt_radians;
    };

    auto approach_position = pickup_position;
    approach_position.z += 0.03;
    const double release_tilt_radians = angles::from_degrees(-45.0);  // Outward from vertically down.
    // Validate the requested poses before the first gripper or arm motion.
    const double pickup_tilt_radians = reachable_dice_tilt("pickup", pickup_position);
    const auto pickup_joint_radians = get_arm_target_radians("Dice pickup", pickup_position, pickup_tilt_radians);
    const double approach_tilt_radians = reachable_dice_tilt("approach", approach_position);
    const auto approach_joint_radians =
        get_arm_target_radians("Dice approach", approach_position, approach_tilt_radians);
    auto dice_motion_task = std::make_shared<MotionTask>(node_, "dice_roll", motion_safety_.stop_generation());
    auto& motion = *dice_motion_task;
    const auto robot_model = arm_interface_.getRobotModel();
    motion.task.setRobotModel(robot_model);
    motion.move_to_pickup_only = request.move_to_pickup_only;
    if (request.move_to_pickup_only)
        motion.calibration_target_position = pickup_position;
    motion.initial_planning_scene = planning_scene_before_move->diff();

    const auto collision_matrix_before_motion = motion.initial_planning_scene->getAllowedCollisionMatrix();
    auto pickup_collisions = collision_matrix_before_motion;
    // Ignore the bowl and tall guide against robot links during lower, close, and lift.
    pickup_collisions.setEntry(std::vector<std::string>{"ludo_bowl", TALL_BOWL_EXTENSION_ID},
                               robot_model->getLinkModelNames(), true);
    auto dice_carry_collisions = collision_matrix_before_motion;
    // Check the tall extension against the pads during transfer and release.
    dice_carry_collisions.setEntry(
        TALL_BOWL_EXTENSION_ID, std::vector<std::string>{"gripper_left_pad", "gripper_right_pad"}, false);

    collision_matrix_before_motion.getMessage(motion.collision_matrix_to_restore);

    auto& planning_start_state = motion.initial_planning_scene->getCurrentStateNonConst();
    planning_start_state.setVariablePositions(starting_state.getVariablePositions());
    planning_start_state.update();
    auto starting_scene_generator = std::make_unique<mtc::stages::FixedState>("Starting scene");
    starting_scene_generator->setState(motion.initial_planning_scene);
    motion.task.add(std::move(starting_scene_generator));
    auto& task_container = *motion.task.stages();

    motion.add_arm_propagator(task_container, "Approach dice", approach_joint_radians, 0.75);
    motion.add_gripper_propagator(task_container, "Open gripper", gripper_joint_target("open_dice"), 0.2);
    motion.add_collision_propagator("Allow bowl contact", pickup_collisions);

    motion.add_arm_propagator(task_container, "Lower to dice", pickup_joint_radians, 0.2, ArmStagePrecision{true, true});
    mtc::stages::MoveTo* lift_propagator = nullptr;
    mtc::stages::MoveTo* transfer_propagator = nullptr;
    if (!request.move_to_pickup_only)
    {
        auto dice_release_position = release_position;
        dice_release_position.z = pickup_position.z + DICE_RELEASE_HEIGHT_OFFSET;
        const auto release_joint_radians =
            get_arm_target_radians("Dice release", dice_release_position, release_tilt_radians);
        if (std::abs(release_joint_radians[0] - pickup_joint_radians[0]) > std::acos(-1.0))
            throw std::runtime_error("Dice release would cross joint1's angle limit; refusing to start.");
        motion.add_gripper_propagator(task_container, "Close gripper", gripper_joint_target("close_dice"), 0.3);
        lift_propagator =
            motion.add_arm_propagator(task_container, "Lift dice 3 cm", approach_joint_radians, 0.2);
        motion.add_collision_propagator("Check tall extension against pads", dice_carry_collisions);

        transfer_propagator = motion.add_arm_propagator(task_container, "Dice transfer above release point",
                                                        release_joint_radians, 0.3, ArmStagePrecision{true});
        motion.add_gripper_propagator(task_container, "Release dice", gripper_joint_target("open_dice"), 0.3);
        motion.add_collision_propagator("Restore bowl collisions", collision_matrix_before_motion);
        motion.add_home(nominal_home_joint_radians());
    }

    RCLCPP_INFO(node_->get_logger(), "Planning complete dice task before execution.");
    plan_task(dice_motion_task, plan_id);
    const auto& solution = *motion.task.solutions().front();
    if (!request.move_to_pickup_only &&
        dice_transfer_rotation(solution, lift_propagator, transfer_propagator) > std::acos(-1.0))
        throw std::runtime_error("Dice transfer would rotate joint1 more than 180 degrees; refusing to start.");
    return dice_motion_task;
}

srv::RollDicePlan::Response RobotMotion::roll_dice_plan(const srv::RollDicePlan::Request& request)
{
    const auto& plan_id = request.plan_id;
    if (plan_id.empty())
        throw std::invalid_argument("A caller-generated plan ID is required.");
    {
        std::lock_guard<std::mutex> lock(plan_state_mutex_);
        require_plan_active(plan_id);
    }
    geometry_msgs::msg::Point release_position;
    auto initial_planning_scene = scene_.dice_scene(arm_interface_.getRobotModel(), release_position);
    set_planning_start(*initial_planning_scene, request.use_home_start_state, "release_piece");
    std::vector<std::shared_ptr<MotionTask>> motion_tasks;
    motion_tasks.push_back(prepare_dice_task(request, initial_planning_scene, release_position, plan_id));
    std::lock_guard<std::mutex> lock(plan_state_mutex_);
    require_plan_active(plan_id);
    srv::RollDicePlan::Response response;
    response.plan_id = plan_id;
    dice_motion_tasks_by_plan_id_[response.plan_id] = std::move(motion_tasks);
    response.success = true;
    response.message = "Complete dice task planned; robot has not moved.";
    return response;
}

srv::RollDiceExecute::Response RobotMotion::roll_dice_execute(const srv::RollDiceExecute::Request& request)
{
    MotionSafety::MotionScope monitored_motion(motion_safety_);
    std::vector<std::shared_ptr<MotionTask>> motion_tasks;
    {
        std::lock_guard<std::mutex> lock(plan_state_mutex_);
        const auto prepared_plan_entry = dice_motion_tasks_by_plan_id_.find(request.plan_id);
        if (prepared_plan_entry == dice_motion_tasks_by_plan_id_.end())
            throw std::invalid_argument("Unknown or released dice plan. Plan the roll again.");
        motion_tasks = std::move(prepared_plan_entry->second);
        dice_motion_tasks_by_plan_id_.erase(prepared_plan_entry); // A plan can only be executed once.
    }
    const MotionTask& dice_motion_task = *motion_tasks.front();
    preflight_steps(*dice_motion_task.task.solutions().front(), dice_motion_task);
    scene_.require_dice_geometry(*dice_motion_task.initial_planning_scene);
    require_planned_motor_start_state(dice_motion_task.initial_planning_scene->getCurrentState());
    moveit_msgs::msg::PlanningScene collision_restore_scene_diff;
    collision_restore_scene_diff.is_diff = true;
    collision_restore_scene_diff.robot_state.is_diff = true;
    collision_restore_scene_diff.allowed_collision_matrix = dice_motion_task.collision_matrix_to_restore;
    try
    {
        moveit_msgs::msg::PlanningScene initial_scene_message;
        dice_motion_task.initial_planning_scene->getPlanningSceneMsg(initial_scene_message);
        scene_.apply_task_scene(initial_scene_message);
        execute_steps(*dice_motion_task.task.solutions().front(), dice_motion_task);
        scene_.apply_task_scene(collision_restore_scene_diff);
    }
    catch (...)
    {
        try
        {
            scene_.apply_task_scene(collision_restore_scene_diff);
        }
        catch (const std::exception& error)
        {
            RCLCPP_ERROR(node_->get_logger(), "Could not restore bowl collision permissions: %s", error.what());
        }
        throw;
    }
    srv::RollDiceExecute::Response response;
    if (const auto& calibration_target_position = dice_motion_task.calibration_target_position)
        response.joint_offsets_radians = joint_calibration_map_.interpolate(
            {calibration_target_position->x, calibration_target_position->y});
    response.success = true;
    response.message = dice_motion_task.move_to_pickup_only ? "Robot moved to dice position." :
        "Dice roll completed; arm returned home.";
    return response;
}

void RobotMotion::reload_joint_calibration()
{
    joint_calibration_map_.reload_from_file();
    // Planning must consume a current state expressed in the reloaded coordinates.
    joint_coordinate_converter_->wait_for_feedback_revision(joint_calibration_map_.revision());
}

srv::MoveArmSimple::Response RobotMotion::move_arm_simple(const srv::MoveArmSimple::Request& request)
{
    MotionSafety::MotionScope monitored_motion(motion_safety_, request.motion_safety_generation);
    scene_.update_bowl();
    const auto& target_position = request.target_position;
    if (!std::isfinite(target_position.x) || !std::isfinite(target_position.y) ||
        !std::isfinite(target_position.z))
        throw std::invalid_argument("Grasp target must contain finite world coordinates.");
    if (!arm_interface_.getCurrentState(2.0))
        throw std::runtime_error("Current robot state is unavailable.");
    const auto target_joint_radians =
        get_arm_target_radians("Move arm to position", target_position, request.gripper_tilt_radians);
    scene_.allow_calibration_contact();
    try
    {
        plan_and_execute_arm_to_joint_target(target_joint_radians, "Move arm to position", 0.025, ArmStagePrecision{true});
    }
    catch (...)
    {
        scene_.restore_collisions();
        throw;
    }
    scene_.restore_collisions();
    srv::MoveArmSimple::Response response;
    response.joint_offsets_radians = joint_calibration_map_.interpolate(
        {target_position.x, target_position.y});
    response.success = true;
    response.message = "Grasp position adjusted.";
    return response;
}

srv::MoveArmHome::Response RobotMotion::move_arm_home(const srv::MoveArmHome::Request& request)
{
    MotionSafety::MotionScope monitored_motion(motion_safety_, request.motion_safety_generation);
    // Validate the request before explicit Home changes the scene; automatic returns keep the pieces.
    scene_.clear_pieces();
    scene_.update_bowl();
    if (!motor_home_joint_radians_)
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    if (!arm_interface_.getCurrentState(2.0))
        throw std::runtime_error("Current robot state is unavailable.");
    plan_and_execute_arm_to_joint_target(nominal_home_joint_radians(), "Home pose", 1.0, ArmStagePrecision{});
    srv::MoveArmHome::Response response;
    response.success = true;
    response.message = "Arm returned home; gripper unchanged.";
    return response;
}

srv::GetTiltRangeTables::Response
RobotMotion::get_tilt_range_tables(const srv::GetTiltRangeTables::Request& request) const
{
    if (!std::isfinite(request.pickup_height) || !std::isfinite(request.lifted_height))
        throw std::invalid_argument("Tilt table heights must be finite world Z coordinates in metres.");
    auto robot_model = arm_interface_.getRobotModel();
    double min_tilt_radians = -std::acos(-1.0) / 2;
    double max_tilt_radians = min_tilt_radians;
    for (const auto* joint_name : {"joint2", "joint3", "joint4"})
    {
        const auto& joint_bounds = robot_model->getVariableBounds(joint_name);
        min_tilt_radians += joint_bounds.min_position_;
        max_tilt_radians += joint_bounds.max_position_;
    }
    moveit::core::RobotState tilt_search_robot_state(robot_model);
    tilt_search_robot_state.setToDefaultValues();
    planning_scene::PlanningScene self_collision_scene(robot_model);
    // Match the normal scene's fixed-base exemption and retain the SRDF allowances.
    self_collision_scene.getAllowedCollisionMatrixNonConst().setEntry("link1", true);
    srv::GetTiltRangeTables::Response response;
    response.shoulder_position.x = arm_geometry_.shoulder_position.x();
    response.shoulder_position.y = arm_geometry_.shoulder_position.y();
    response.shoulder_position.z = arm_geometry_.shoulder_position.z();
    const auto calculate_tilt_ranges_at_height = [&](double height)
    {
        std::vector<msg::TiltRange> tilt_ranges_at_height;
        tilt_ranges_at_height.reserve(381);
        for (int radial_distance_mm = 20; radial_distance_mm <= 400; ++radial_distance_mm)
        {
            auto sample_position = response.shoulder_position;
            sample_position.x += radial_distance_mm / 1000.0;
            sample_position.z = height;
            tilt_ranges_at_height.push_back(
                get_tilt_intervals(sample_position, min_tilt_radians, max_tilt_radians, tilt_search_robot_state,
                                   radial_distance_mm <= TILT_SELF_COLLISION_CHECK_MAX_DISTANCE_MM
                                       ? &self_collision_scene : nullptr));
        }
        return tilt_ranges_at_height;
    };
    response.pickup_tilt_ranges = calculate_tilt_ranges_at_height(request.pickup_height);
    response.lifted_tilt_ranges = calculate_tilt_ranges_at_height(request.lifted_height);
    response.success = true;
    return response;
}

}  // namespace ludo_player
