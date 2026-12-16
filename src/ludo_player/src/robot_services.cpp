#include <ludo_player/robot_motion.hpp>
#include <ludo_player/bowl_collision.hpp>
#include <ludo_player/transfer_floor.hpp>
#include <ludo_player/calibrated_arm_execution.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <future>
#include <iomanip>
#include <random>
#include <set>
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
    {"open_piece", 16.0}, // 14: used to be 20, but in crowded areas it's too much
    {"open_dice", 30.0},
    {"close_piece", 8.0},
    {"close_dice", 15.0},
    {"release_piece", 14.0},
}};

constexpr double DICE_RELEASE_HEIGHT_OFFSET_M = 0.15;
constexpr double TRANSFER_LIFT_FRACTION = 0.45;

std::string describe_piece_pose(const std::string& stage_description, const geometry_msgs::msg::Point& position_m,
                                double gripper_tilt_radians)
{
    std::ostringstream description;
    description << stage_description << " at world (x=" << std::fixed << std::setprecision(4) << position_m.x
                << ", y=" << position_m.y << ", z=" << position_m.z << ") m, tilt=" << std::setprecision(1)
                << angles::to_degrees(gripper_tilt_radians) << " deg";
    return description.str();
}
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
    std::map<const mtc::Stage*, double> gripper_velocity_scaling_by_stage;
    std::map<const mtc::Stage*, std::pair<double, double>> arm_motion_scaling_by_stage;
    const mtc::Stage* approach_stage = nullptr;
    std::set<const mtc::Stage*> precise_arm_stages;
    moveit_msgs::msg::AllowedCollisionMatrix collision_matrix_to_restore;
    bool move_to_pickup_only = false;
    std::string piece_move_description;

    mtc::stages::MoveTo* add_arm_propagator(mtc::ContainerBase& container, const std::string& stage_name,
                                            const std::map<std::string, double>& target_joint_radians,
                                            double velocity_scaling, double acceleration_scaling,
                                            bool require_precise_goal = false)
    {
        auto planner = std::make_shared<mtc::solvers::PipelinePlanner>(node);
        planner->setMaxVelocityScalingFactor(velocity_scaling);
        planner->setMaxAccelerationScalingFactor(acceleration_scaling);
        planner->setProperty("num_planning_attempts", 10u);
        auto arm_move_propagator = std::make_unique<mtc::stages::MoveTo>(stage_name, planner);
        arm_move_propagator->setGroup("arm");
        arm_move_propagator->setGoal(target_joint_radians);
        arm_move_propagator->setTimeout(10.0);
        arm_move_propagator->restrictDirection(mtc::stages::MoveTo::FORWARD);
        auto* arm_move_stage = arm_move_propagator.get();
        container.insert(std::move(arm_move_propagator));
        arm_motion_scaling_by_stage[arm_move_stage] = {velocity_scaling, acceleration_scaling};
        if (!approach_stage)
            approach_stage = arm_move_stage;
        // Tighten controller completion tolerance; the trajectory start check is independent.
        if (require_precise_goal)
            precise_arm_stages.insert(arm_move_stage);
        return arm_move_stage;
    }

    void add_gripper_propagator(const std::string& stage_name, double gripper_joint_position_m, double velocity_scaling,
                                double acceleration_scaling)
    {
        auto planner = std::make_shared<mtc::solvers::JointInterpolationPlanner>();
        planner->setMaxVelocityScalingFactor(velocity_scaling);
        planner->setMaxAccelerationScalingFactor(acceleration_scaling);
        auto gripper_move_propagator = std::make_unique<mtc::stages::MoveTo>(stage_name, planner);
        gripper_move_propagator->setGroup("gripper");
        gripper_move_propagator->setGoal(
            std::map<std::string, double>{{"gripper_left_joint", gripper_joint_position_m}});
        gripper_move_propagator->setTimeout(5.0);
        gripper_move_propagator->restrictDirection(mtc::stages::MoveTo::FORWARD);
        gripper_velocity_scaling_by_stage[gripper_move_propagator.get()] = velocity_scaling;
        task.add(std::move(gripper_move_propagator));
    }

    void add_home(const std::map<std::string, double>& home_arm_joint_radians)
    {
        add_arm_propagator(*task.stages(), "Home pose", home_arm_joint_radians, 1.0, 1.0);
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

    void add_piece_radius_propagator(const std::string& stage_name, double radius_m)
    {
        auto radius_update_stage = std::make_unique<mtc::stages::ModifyPlanningScene>(stage_name);
        radius_update_stage->restrictDirection(mtc::stages::ModifyPlanningScene::FORWARD);
        radius_update_stage->setCallback([radius_m](const auto& scene, const auto&)
                                        { set_piece_collision_radius(*scene, radius_m); });
        task.add(std::move(radius_update_stage));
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

void require_arm_start_state(const moveit::core::RobotState& actual_robot_state,
                             const moveit::core::RobotState& planned_start_state, double angular_tolerance_radians)
{
    for (const auto* joint : planned_start_state.getRobotModel()->getJointModelGroup("arm")->getActiveJointModels())
    {
        if (joint->distance(actual_robot_state.getJointPositions(joint),
                            planned_start_state.getJointPositions(joint)) > angular_tolerance_radians)
            throw std::runtime_error("Robot moved since planning; prepare the motion again.");
    }
}
}  // namespace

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
        const double gripper_joint_position_m = (gap_mm - GRIPPER_ZERO_GAP_MM) * GRIPPER_JOINT_METRES_PER_GAP_MM;
        if (!std::isfinite(gripper_joint_position_m) || gripper_joint_position_m < gripper_joint_bounds.min_position_ ||
            gripper_joint_position_m > gripper_joint_bounds.max_position_)
            throw std::invalid_argument(std::string(pose_name) + ": " + std::to_string(gap_mm) +
                                        " mm gap exceeds gripper travel limits.");
        gripper_joint_position_m_by_pose_name_[pose_name] = gripper_joint_position_m;
        RCLCPP_INFO(node_->get_logger(), "Gripper pose %s: %.3f mm gap, joint position %.6f m.", pose_name, gap_mm,
                    gripper_joint_position_m);
    }
}

double RobotMotion::gripper_joint_target(const std::string& pose_name) const
{
    const auto gripper_pose_entry = gripper_joint_position_m_by_pose_name_.find(pose_name);
    if (gripper_pose_entry == gripper_joint_position_m_by_pose_name_.end())
        throw std::invalid_argument("Unknown gripper pose: " + pose_name);
    return gripper_pose_entry->second;
}

srv::MoveGripper::Response RobotMotion::move_gripper(const srv::MoveGripper::Request& request)
{
    MotionSafety::MotionScope monitored_motion(motion_safety_, request.motion_safety_generation);
    move_gripper_to_joint_position(gripper_joint_target(request.pose));
    srv::MoveGripper::Response response;
    response.success = true;
    response.message = "Gripper reached pose: " + request.pose;
    return response;
}

void RobotMotion::move_gripper_to_joint_position(double gripper_joint_position_m, bool require_reached_goal)
{
    motion_safety_.require_motion_allowed();
    control_msgs::action::GripperCommand::Goal gripper_goal;
    gripper_goal.command.position = gripper_joint_position_m;
    if (!gripper_controller_->action_server_is_ready())
        throw std::runtime_error("Gripper controller is unavailable.");

    rclcpp_action::ClientGoalHandle<control_msgs::action::GripperCommand>::SharedPtr gripper_goal_handle;
    {
        MotionSafety::GoalSubmissionScope goal_submission(motion_safety_);
        auto gripper_goal_future = gripper_controller_->async_send_goal(gripper_goal);
        const bool acknowledgement_timed_out =
            gripper_goal_future.wait_for(std::chrono::seconds(2)) != std::future_status::ready;
        gripper_goal_handle = gripper_goal_future.get();
        if (acknowledgement_timed_out)
        {
            if (gripper_goal_handle)
                gripper_controller_->async_cancel_goal(gripper_goal_handle);
            throw std::runtime_error("Gripper controller did not acknowledge the goal within 2 seconds.");
        }
    }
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

void RobotMotion::set_planning_start(planning_scene::PlanningScene& planning_scene, bool start_from_home,
                                     const std::string& expected_gripper_pose)
{
    auto& planning_start_state = planning_scene.getCurrentStateNonConst();
    if (start_from_home)
    {
        if (motor_home_joint_radians_.empty())
            throw std::runtime_error("The home joint positions are not configured.");
        planning_start_state.setToDefaultValues();
        planning_start_state.setVariablePositions(nominal_home_joint_radians());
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
    if (request.moves.empty() || request.moves.size() > 4)
        throw std::invalid_argument("A piece plan must contain one to four moves.");
    if (request.moves.size() > 1 && std::any_of(request.moves.begin(), request.moves.end(),
            [](const auto& move) { return move.move_to_pickup_only; }))
        throw std::invalid_argument("A pickup-only calibration move must be requested on its own.");
    if (!std::isfinite(request.piece_transfer_radius_multiplier) ||
        request.piece_transfer_radius_multiplier < 0.0 || request.piece_transfer_radius_multiplier > 1.0)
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
    set_planning_start(*initial_planning_scene, request.start_from_home, "open_dice");
    planning_scene::PlanningSceneConstPtr planning_scene_before_move = initial_planning_scene;
    for (const auto& move : request.moves)
    {
        const auto move_label = "move " + std::to_string(motion_tasks.size() + 1) + " of " +
                                std::to_string(request.moves.size()) +
                                (move.pieces.empty() ? std::string() : " (" + move.pieces.front().color + " piece)");
        std::shared_ptr<MotionTask> piece_motion_task;
        try
        {
            piece_motion_task = prepare_piece_task(move, planning_scene_before_move,
                                                   request.piece_transfer_radius_multiplier);
            if (motion_tasks.size() + 1 == request.moves.size() && !move.move_to_pickup_only)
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
                                double piece_transfer_radius_multiplier)
{
    if (!request.move_to_pickup_only && request.pieces.empty())
        throw std::invalid_argument("Pickup requires a camera snapshot with the selected piece first.");
    if (!request.move_to_pickup_only && motor_home_joint_radians_.empty())
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    const auto& pickup_position_m = request.pickup_position;
    const auto& lifted_pickup_position_m = request.lifted_position;
    const auto& destination_position_m = request.destination_position;
    const auto& lifted_destination_position_m = request.lifted_destination_position;
    for (const auto& point : {pickup_position_m, lifted_pickup_position_m})
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
            throw std::invalid_argument("Pickup and lifted positions must contain finite world coordinates.");
    if (std::hypot(pickup_position_m.x - lifted_pickup_position_m.x, pickup_position_m.y - lifted_pickup_position_m.y) >
            1e-9 ||
        lifted_pickup_position_m.z <= pickup_position_m.z)
        throw std::invalid_argument("The lifted position must be vertically above the pickup position.");
    if (!request.move_to_pickup_only)
    {
        for (const auto& point : {destination_position_m, lifted_destination_position_m})
            if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
                throw std::invalid_argument(
                    "Destination and lifted destination must contain finite world coordinates.");
        if (std::hypot(destination_position_m.x - lifted_destination_position_m.x,
                       destination_position_m.y - lifted_destination_position_m.y) > 1e-9 ||
            lifted_destination_position_m.z <= destination_position_m.z)
            throw std::invalid_argument("The lifted destination must be vertically above the destination.");
    }
    const auto& planned_start_state = planning_scene_before_move->getCurrentState();

    const auto piece_arm_target = [&](const char* stage_description, const geometry_msgs::msg::Point& target_position_m,
                                      double gripper_tilt_radians)
    {
        try
        {
            return get_arm_target_radians(target_position_m, gripper_tilt_radians);
        }
        catch (const std::exception& error)
        {
            throw std::runtime_error(describe_piece_pose(stage_description, target_position_m, gripper_tilt_radians) +
                                     ": " + error.what());
        }
    };
    const auto pickup_joint_radians =
        piece_arm_target("Piece pickup", pickup_position_m, request.pickup_tilt_radians);
    const auto lifted_joint_radians = piece_arm_target("Piece above pickup", lifted_pickup_position_m,
                                                       request.lifted_tilt_radians);
    auto pickup_transfer_lift_joint_radians = pickup_joint_radians;
    for (auto& [joint_name, joint_radians] : pickup_transfer_lift_joint_radians)
        joint_radians +=
            TRANSFER_LIFT_FRACTION * (lifted_joint_radians.at(joint_name) - joint_radians);
    std::map<std::string, double> release_joint_radians;
    std::map<std::string, double> destination_lift_joint_radians;
    std::map<std::string, double> destination_transfer_lift_joint_radians;
    if (!request.move_to_pickup_only)
    {
        release_joint_radians = piece_arm_target("Piece placement", destination_position_m,
                                                 request.destination_tilt_radians);
        destination_lift_joint_radians =
            piece_arm_target("Piece above placement", lifted_destination_position_m,
                             request.lifted_destination_tilt_radians);
        destination_transfer_lift_joint_radians = release_joint_radians;
        for (auto& [joint_name, joint_radians] : destination_transfer_lift_joint_radians)
            joint_radians +=
                TRANSFER_LIFT_FRACTION * (destination_lift_joint_radians.at(joint_name) - joint_radians);
    }

    auto motion = std::make_shared<MotionTask>(node_, "piece_move", motion_safety_.stop_generation());
    moveit_msgs::msg::Constraints piece_transfer_constraints;
    moveit_msgs::msg::Constraints direct_piece_transfer_constraints;
    Eigen::Isometry3d lifted_destination_piece_transform = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d release_piece_transform = Eigen::Isometry3d::Identity();
    const auto robot_model = arm_interface_.getRobotModel();
    motion->task.setRobotModel(robot_model);
    motion->move_to_pickup_only = request.move_to_pickup_only;
    if (request.pieces.empty())
        motion->initial_planning_scene = planning_scene_before_move->diff();
    else
    {
        auto piece_snapshots = request.pieces;
        auto& selected_piece_snapshot = piece_snapshots.front();
        if (std::hypot(pickup_position_m.x - selected_piece_snapshot.base.point.x,
                       pickup_position_m.y - selected_piece_snapshot.base.point.y) > 1e-9)
            throw std::invalid_argument("The first snapshot piece must match the pickup position.");
        std::vector<geometry_msgs::msg::Pose> observed_piece_poses;
        for (const auto& piece_snapshot : piece_snapshots)
            observed_piece_poses.push_back(observed_piece_pose(piece_snapshot));
        motion->initial_planning_scene = scene_.piece_scene(robot_model, piece_snapshots, observed_piece_poses,
                                                            planning_scene_before_move);
        if (!request.move_to_pickup_only)
        {
            moveit::core::RobotState transfer_robot_state(robot_model);
            transfer_robot_state.setToDefaultValues();
            transfer_robot_state.setVariablePositions(pickup_joint_radians);
            transfer_robot_state.update();
            const Eigen::Isometry3d pickup_grasp_transform =
                transfer_robot_state.getGlobalLinkTransform("piece_grasp_frame");
            transfer_robot_state.setVariablePositions(destination_transfer_lift_joint_radians);
            transfer_robot_state.update();
            const Eigen::Isometry3d destination_grasp_transform =
                transfer_robot_state.getGlobalLinkTransform("piece_grasp_frame");
            const auto& pickup_piece_transform = motion->initial_planning_scene->getFrameTransform("ludo_piece_0");
            const Eigen::Isometry3d grasp_to_piece_transform = pickup_grasp_transform.inverse() * pickup_piece_transform;
            lifted_destination_piece_transform = destination_grasp_transform * grasp_to_piece_transform;
            piece_transfer_constraints = make_piece_transfer_constraints(
                pickup_grasp_transform.translation(), destination_grasp_transform.translation());
            transfer_robot_state.setVariablePositions(release_joint_radians);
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
    if (!request.pieces.empty())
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
    if (!request.pieces.empty())
        motion->add_collision_propagator("Allow gripper contact", piece_move_collisions);
    motion->add_arm_propagator(task_container, "Approach pickup", lifted_joint_radians, 0.5, 0.1);
    motion->add_gripper_propagator("Open gripper", gripper_joint_target("open_piece"), 0.2, 0.2);
    std::ostringstream radius_stage_name;
    radius_stage_name << "Reduce piece radii to " << std::fixed << std::setprecision(1)
                      << 100.0 * piece_transfer_radius_multiplier << "%";
    motion->add_piece_radius_propagator(radius_stage_name.str(),
                                       PIECE_COLLISION_RADIUS_M * piece_transfer_radius_multiplier);
    motion->add_arm_propagator(task_container, "Lower to pickup", pickup_joint_radians, 0.01, 0.01, true);
    if (!request.move_to_pickup_only)
    {
        motion->add_gripper_propagator("Close gripper", gripper_joint_target("close_piece"), 0.3, 0.3);
        auto attach_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Attach piece");
        attach_propagator->attachObject("ludo_piece_0", "piece_grasp_frame");
        motion->task.add(std::move(attach_propagator));
        motion->add_arm_propagator(task_container, "Lift slightly", pickup_transfer_lift_joint_radians, 0.025, 0.025);
    }
    motion->add_piece_radius_propagator("Restore full piece radii", PIECE_COLLISION_RADIUS_M);
    if (!request.move_to_pickup_only)
    {
        auto transfer_fallbacks = std::make_unique<mtc::Fallbacks>("Transfer to destination");
        for (const bool use_lifted_destination : {true, false})
        {
            auto transfer_route = std::make_unique<mtc::SerialContainer>(
                use_lifted_destination ? "Via lifted destination" : "Direct destination fallback");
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
                0.1, 0.1, true);
            transfer_stage->setPathConstraints(
                use_lifted_destination ? piece_transfer_constraints : direct_piece_transfer_constraints);
            auto remove_floor_propagator =
                std::make_unique<mtc::stages::ModifyPlanningScene>("Remove transfer floor before lowering or release");
            remove_floor_propagator->restrictDirection(mtc::stages::ModifyPlanningScene::FORWARD);
            remove_floor_propagator->removeObject(TRANSFER_FLOOR_ID);
            transfer_route->add(std::move(remove_floor_propagator));
            if (use_lifted_destination)
                motion->add_arm_propagator(*transfer_route, "Lower to destination", release_joint_radians, 0.025, 0.025, true);
            transfer_fallbacks->add(std::move(transfer_route));
        }
        motion->task.add(std::move(transfer_fallbacks));
        motion->add_collision_propagator("Ignore collisions for release lift", release_lift_collisions);
        motion->add_gripper_propagator("Release piece slowly", gripper_joint_target("release_piece"), 0.05, 0.05);
        auto detach_propagator = std::make_unique<mtc::stages::ModifyPlanningScene>("Place piece");
        detach_propagator->detachObject("ludo_piece_0", "piece_grasp_frame");
        motion->task.add(std::move(detach_propagator));
        motion->add_piece_radius_propagator("Restore placed piece radius", PIECE_COLLISION_RADIUS_M);
        // motion->add_gripper_propagator("Open gripper after placement", gripper_joint_target("open_piece"), 0.3, 0.3);

        motion->add_arm_propagator(task_container, "Lift after release", destination_lift_joint_radians, 0.10, 0.10);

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
        const auto arm_scaling_entry = motion.arm_motion_scaling_by_stage.find(subtrajectory_solution->creator());
        const auto trajectory = subtrajectory_solution->trajectory();
        if (arm_scaling_entry != motion.arm_motion_scaling_by_stage.end() && trajectory && !trajectory->empty())
        {
            moveit_msgs::msg::RobotTrajectory nominal_trajectory;
            trajectory->getRobotTrajectoryMsg(nominal_trajectory);
            try
            {
                calibrated_arm_execution_->convert_trajectory(nominal_trajectory.joint_trajectory,
                                                               arm_scaling_entry->second.first,
                                                               arm_scaling_entry->second.second);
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
        const auto gripper_velocity_scaling_entry =
            motion.gripper_velocity_scaling_by_stage.find(subtrajectory_solution->creator());
        if (gripper_velocity_scaling_entry != motion.gripper_velocity_scaling_by_stage.end())
        {
            const double target_joint_position_m =
                subtrajectory_solution->end()->scene()->getCurrentState().getVariablePosition("gripper_left_joint");
            if (gripper_velocity_scaling_entry->second < 0.3)
            {
                const auto actual_state = arm_interface_.getCurrentState(2.0);
                if (!actual_state)
                    throw std::runtime_error("Current robot state is unavailable.");
                move_gripper_gradually(actual_state->getVariablePosition("gripper_left_joint"),
                                       target_joint_position_m, gripper_velocity_scaling_entry->second);
            }
            else // Match MoveIt's action-result handling, including successful contact stops.
                move_gripper_to_joint_position(target_joint_position_m, false);
            if (subtrajectory_solution->creator()->name() == "Open gripper")
            {
                // The controller can report success before reaching its target opening.
                const auto opening_deadline_timestamp = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (true)
                {
                    motion_safety_.require_motion_allowed();
                    const auto actual_state = arm_interface_.getCurrentState(0.1);
                    if (actual_state && std::abs(actual_state->getVariablePosition("gripper_left_joint") -
                                                 target_joint_position_m) <= 0.0005)
                        break;
                    if (std::chrono::steady_clock::now() >= opening_deadline_timestamp)
                    {
                        throw std::runtime_error("Open gripper: measured opening did not reach its target within 2 seconds.");
                    }
                    if (!rclcpp::sleep_for(std::chrono::milliseconds(20)))
                        throw std::runtime_error("Open gripper: interrupted while waiting for the measured opening.");
                }
            }
        }
        else if (trajectory && !trajectory->empty())
        {
            const bool is_piece_transfer =
                subtrajectory_solution->creator()->name() == "Move to lifted destination" ||
                subtrajectory_solution->creator()->name() == "Move to destination";
            if (is_piece_transfer)
                scene_.show_piece_transfer_workspace(subtrajectory_solution->creator()->properties()
                    .get<moveit_msgs::msg::Constraints>("path_constraints"));
            if (subtrajectory_solution->creator()->name() == "Lower to dice" ||
                subtrajectory_solution->creator()->name() == "Lower to pickup")
            {
                const auto& stage_name = subtrajectory_solution->creator()->name();
                // Allow settling during opening, then require the precise approach pose before lowering.
                double arm_settling_tolerance_degrees = 1.0;
                if (stage_name == "Lower to pickup")
                    arm_settling_tolerance_degrees = 0.5;
                const double arm_settling_tolerance_radians = angles::from_degrees(arm_settling_tolerance_degrees);
                const auto& arm_joints = trajectory->getGroup()->getActiveJointModels();
                const auto settling_deadline_timestamp = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                while (true)
                {
                    motion_safety_.require_motion_allowed();
                    const auto actual_state = arm_interface_.getCurrentState(0.1);
                    if (actual_state && std::all_of(arm_joints.begin(), arm_joints.end(), [&](const auto* joint)
                        {
                            return joint->distance(actual_state->getJointPositions(joint),
                                                   trajectory->getFirstWayPoint().getJointPositions(joint))
                                   <= arm_settling_tolerance_radians;
                        }))
                        break;
                    if (std::chrono::steady_clock::now() >= settling_deadline_timestamp)
                    {
                        std::ostringstream settling_error_message;
                        settling_error_message << stage_name << ": arm did not settle within "
                                               << arm_settling_tolerance_degrees
                                               << " degrees of the approach target within 10 seconds.";
                        throw std::runtime_error(settling_error_message.str());
                    }
                    if (!rclcpp::sleep_for(std::chrono::milliseconds(20)))
                        throw std::runtime_error(stage_name + ": interrupted while waiting for the arm to settle.");
                }
            }
            const auto arm_scaling_entry = motion.arm_motion_scaling_by_stage.find(subtrajectory_solution->creator());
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
                std::map<std::string, double> target_joint_radians;
                for (const auto* joint : trajectory->getGroup()->getActiveJointModels())
                    target_joint_radians[joint->getName()] = trajectory->getLastWayPoint().getJointPositions(joint)[0];
                move_arm(target_joint_radians, subtrajectory_solution->creator()->name(),
                         arm_scaling_entry->second.first, arm_scaling_entry->second.second,
                         motion.precise_arm_stages.count(subtrajectory_solution->creator()));
            }
            else // Reuse the prepared arm path when its gripper geometry still matches.
            {
                moveit::planning_interface::MoveGroupInterface::Plan trajectory_plan;
                moveit::core::robotStateToRobotStateMsg(trajectory->getFirstWayPoint(), trajectory_plan.start_state);
                trajectory->getRobotTrajectoryMsg(trajectory_plan.trajectory);
                execute_arm_trajectory(trajectory_plan.trajectory.joint_trajectory,
                                       subtrajectory_solution->creator()->name(),
                                       motion.precise_arm_stages.count(subtrajectory_solution->creator()),
                                       arm_scaling_entry->second.first, arm_scaling_entry->second.second);
            }
            if (is_piece_transfer)
                scene_.clear_piece_transfer_workspace();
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
                const auto current_robot_state = arm_interface_.getCurrentState(2.0);
                if (!current_robot_state)
                    throw std::runtime_error("Current robot state is unavailable.");
                require_arm_start_state(*current_robot_state, motion->initial_planning_scene->getCurrentState(),
                                    node_->get_parameter_or<double>("trajectory_execution.allowed_start_tolerance",
                                                                    angles::from_degrees(5.0)));
                moveit_msgs::msg::PlanningScene initial_scene_message;
                motion->initial_planning_scene->getPlanningSceneMsg(initial_scene_message);
                scene_.apply_task_scene(initial_scene_message, motion->collision_matrix_to_restore);
                execute_steps(*motion->task.solutions().front(), *motion);
                ++response.completed_moves;
                scene_.restore_collisions();
            }
            catch (const std::exception& error)
            {
                throw std::runtime_error("Executing " + motion->piece_move_description + " failed: " + error.what());
            }
        }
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
                               const geometry_msgs::msg::Point& release_position_m, const std::string& plan_id)
{
    const auto& starting_state = planning_scene_before_move->getCurrentState();
    const auto& pickup_position_m = request.pickup_position;
    if (!std::isfinite(pickup_position_m.x) || !std::isfinite(pickup_position_m.y) ||
        !std::isfinite(pickup_position_m.z))
        throw std::invalid_argument("Dice pickup must contain finite world coordinates in metres.");
    if (motor_home_joint_radians_.empty())
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    const auto describe_target = [](const char* stage_description, const geometry_msgs::msg::Point& target_position_m)
    {
        std::ostringstream description;
        description << "Dice " << stage_description << " at world (x=" << std::fixed << std::setprecision(4)
                    << target_position_m.x << ", y=" << target_position_m.y << ", z=" << target_position_m.z << ") m";
        return description.str();
    };
    const auto dice_arm_target = [&](const char* stage_description, const geometry_msgs::msg::Point& target_position_m,
                                     double gripper_tilt_radians)
    {
        try
        {
            return get_arm_target_radians(target_position_m, gripper_tilt_radians);
        }
        catch (const std::exception& error)
        {
            std::ostringstream message;
            message << describe_target(stage_description, target_position_m) << ", tilt=" << std::fixed
                    << std::setprecision(1) << angles::to_degrees(gripper_tilt_radians) << " deg: " << error.what();
            throw std::runtime_error(message.str());
        }
    };
    const auto reachable_dice_tilt =
        [&](const char* stage_description, const geometry_msgs::msg::Point& target_position_m)
    {
        auto tilt_search_robot_state = starting_state;
        const auto reachable_tilt_intervals = get_tilt_intervals(target_position_m, angles::from_degrees(-45.0), 0.0,
                                                                 tilt_search_robot_state);
        if (reachable_tilt_intervals.max_tilts_radians.empty())
            throw std::runtime_error(describe_target(stage_description, target_position_m) +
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

    auto approach_position_m = pickup_position_m;
    approach_position_m.z += 0.03;
    const double release_tilt_radians = angles::from_degrees(-45.0);  // Outward from vertically down.
    // Validate the requested poses before the first gripper or arm motion.
    const double pickup_tilt_radians = reachable_dice_tilt("pickup", pickup_position_m);
    const auto pickup_joint_radians = dice_arm_target("pickup", pickup_position_m, pickup_tilt_radians);
    const double approach_tilt_radians = reachable_dice_tilt("approach", approach_position_m);
    const auto approach_joint_radians = dice_arm_target("approach", approach_position_m, approach_tilt_radians);
    auto dice_motion_task = std::make_shared<MotionTask>(node_, "dice_roll", motion_safety_.stop_generation());
    auto& motion = *dice_motion_task;
    const auto robot_model = arm_interface_.getRobotModel();
    motion.task.setRobotModel(robot_model);
    motion.move_to_pickup_only = request.move_to_pickup_only;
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

    motion.add_arm_propagator(task_container, "Approach dice", approach_joint_radians, 0.25, 0.5);
    motion.add_gripper_propagator("Open gripper", gripper_joint_target("open_dice"), 0.2, 0.2);
    motion.add_collision_propagator("Allow bowl contact", pickup_collisions);

    motion.add_arm_propagator(task_container, "Lower to dice", pickup_joint_radians, 0.2, 0.2, true);
    mtc::stages::MoveTo* lift_propagator = nullptr;
    mtc::stages::MoveTo* transfer_propagator = nullptr;
    if (!request.move_to_pickup_only)
    {
        auto dice_release_position_m = release_position_m;
        dice_release_position_m.z = pickup_position_m.z + DICE_RELEASE_HEIGHT_OFFSET_M;
        RCLCPP_INFO(node_->get_logger(), "Dice release target for plan %s: x=%.4f, y=%.4f, z=%.4f m.",
                    plan_id.c_str(), dice_release_position_m.x, dice_release_position_m.y, dice_release_position_m.z);
        const auto release_joint_radians = dice_arm_target("release", dice_release_position_m, release_tilt_radians);
        if (std::abs(release_joint_radians.at("joint1") - pickup_joint_radians.at("joint1")) > std::acos(-1.0))
            throw std::runtime_error("Dice release would cross joint1's angle limit; refusing to start.");
        motion.add_gripper_propagator("Close gripper", gripper_joint_target("close_dice"), 0.3, 0.3);
        lift_propagator =
            motion.add_arm_propagator(task_container, "Lift dice 3 cm", approach_joint_radians, 0.2, 0.2);
        motion.add_collision_propagator("Check tall extension against pads", dice_carry_collisions);

        transfer_propagator = motion.add_arm_propagator(task_container, "Dice transfer above release point",
                                                        release_joint_radians, 0.3, 0.3, true);
        motion.add_gripper_propagator("Release dice", gripper_joint_target("open_dice"), 0.3, 0.3);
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
    double release_curve_fraction = 0.5;
    if (!request.move_to_pickup_only && DICE_RELEASE_CURVE_SPREAD_FRACTION > 0.0)
    {
        static thread_local std::mt19937 release_position_random_generator{std::random_device{}()};
        release_curve_fraction = std::uniform_real_distribution<double>(
            0.5 - DICE_RELEASE_CURVE_SPREAD_FRACTION / 2,
            0.5 + DICE_RELEASE_CURVE_SPREAD_FRACTION / 2)(release_position_random_generator);
    }
    geometry_msgs::msg::Point release_position_m;
    auto initial_planning_scene = scene_.dice_scene(arm_interface_.getRobotModel(), release_position_m,
                                                    release_curve_fraction);
    set_planning_start(*initial_planning_scene, request.start_from_home, "release_piece");
    std::vector<std::shared_ptr<MotionTask>> motion_tasks;
    motion_tasks.push_back(prepare_dice_task(request, initial_planning_scene, release_position_m, plan_id));
    std::lock_guard<std::mutex> lock(plan_state_mutex_);
    require_plan_active(plan_id);
    srv::RollDicePlan::Response response;
    response.plan_id = plan_id;
    dice_motion_tasks_by_plan_id_[response.plan_id] = std::move(motion_tasks);
    response.success = true;
    response.message = "Complete dice task planned; robot has not moved.";
    return response;
}

srv::RollDice::Response RobotMotion::roll_dice(const srv::RollDice::Request& request)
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
    const auto& motion = *motion_tasks.front();
    preflight_steps(*motion.task.solutions().front(), motion);
    scene_.require_dice_geometry(*motion.initial_planning_scene);
    const auto current_robot_state = arm_interface_.getCurrentState(2.0);
    if (!current_robot_state)
        throw std::runtime_error("Current robot state is unavailable.");
    require_arm_start_state(
        *current_robot_state, motion.initial_planning_scene->getCurrentState(),
        node_->get_parameter_or<double>("trajectory_execution.allowed_start_tolerance", angles::from_degrees(5.0)));
    moveit_msgs::msg::PlanningScene collision_restore_scene_diff;
    collision_restore_scene_diff.is_diff = true;
    collision_restore_scene_diff.robot_state.is_diff = true;
    collision_restore_scene_diff.allowed_collision_matrix = motion.collision_matrix_to_restore;
    try
    {
        moveit_msgs::msg::PlanningScene initial_scene_message;
        motion.initial_planning_scene->getPlanningSceneMsg(initial_scene_message);
        scene_.apply_task_scene(initial_scene_message);
        execute_steps(*motion.task.solutions().front(), motion);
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
    srv::RollDice::Response response;
    response.success = true;
    response.message = motion.move_to_pickup_only ? "Robot moved to dice position." :
        "Dice roll completed; arm returned home.";
    return response;
}

void RobotMotion::reload_joint_calibration()
{
    joint_calibration_.reload();
    publish_joint_calibration_state();
    // Planning must consume a current state expressed in the reloaded coordinates.
    calibrated_arm_execution_->wait_for_feedback_revision(joint_calibration_.snapshot()->revision);
}

void RobotMotion::publish_joint_calibration_state() const
{
    const auto calibration_snapshot = joint_calibration_.snapshot();
    msg::JointCalibrationState state_message;
    state_message.configuration_path = joint_calibration_.configuration_path();
    state_message.revision = calibration_snapshot->revision;
    state_message.positions_m.reserve(calibration_snapshot->samples.size());
    for (const auto& calibration_sample : calibration_snapshot->samples)
    {
        auto& position_m = state_message.positions_m.emplace_back();
        position_m.x = calibration_sample.position_m[0];
        position_m.y = calibration_sample.position_m[1];
        position_m.z = calibration_sample.position_m[2];
    }
    for (const auto& edge : calibration_snapshot->edges)
    {
        state_message.edge_indices.push_back(edge[0]);
        state_message.edge_indices.push_back(edge[1]);
    }
    joint_calibration_state_publisher_->publish(state_message);
}

srv::MoveArmSimple::Response RobotMotion::move_arm_simple(const srv::MoveArmSimple::Request& request)
{
    MotionSafety::MotionScope monitored_motion(motion_safety_, request.motion_safety_generation);
    scene_.update_bowl();
    const auto& target_position_m = request.target;
    if (!std::isfinite(target_position_m.x) || !std::isfinite(target_position_m.y) ||
        !std::isfinite(target_position_m.z))
        throw std::invalid_argument("Grasp target must contain finite world coordinates.");
    if (!arm_interface_.getCurrentState(2.0))
        throw std::runtime_error("Current robot state is unavailable.");
    const auto target_joint_radians =
        get_arm_target_radians(target_position_m, request.gripper_tilt_radians);
    scene_.allow_calibration_contact(true);
    try
    {
        move_arm(target_joint_radians, "Move arm to position", 0.025, 0.025, true);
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

srv::MoveArmHome::Response RobotMotion::move_arm_home(const srv::MoveArmHome::Request& request)
{
    MotionSafety::MotionScope monitored_motion(motion_safety_, request.motion_safety_generation);
    // Validate the request before explicit Home changes the scene; automatic returns keep the pieces.
    scene_.clear_pieces();
    scene_.update_bowl();
    if (motor_home_joint_radians_.empty())
        throw std::runtime_error("The startup joint positions are not configured. Restart the robot launch.");
    if (!arm_interface_.getCurrentState(2.0))
        throw std::runtime_error("Current robot state is unavailable.");
    move_arm(nominal_home_joint_radians(), "Home pose", 1.0, 1.0);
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
    srv::GetTiltRangeTables::Response response;
    response.shoulder.x = arm_geometry_.shoulder_position_m.x();
    response.shoulder.y = arm_geometry_.shoulder_position_m.y();
    response.shoulder.z = arm_geometry_.shoulder_position_m.z();
    response.ranges.reserve(2 * 381);
    for (const double height_m : {request.pickup_height, request.lifted_height})
        for (int radial_distance_mm = 20; radial_distance_mm <= 400; ++radial_distance_mm)
        {
            auto sample_position_m = response.shoulder;
            sample_position_m.x += radial_distance_mm / 1000.0;
            sample_position_m.z = height_m;
            response.ranges.push_back(
                get_tilt_intervals(sample_position_m, min_tilt_radians, max_tilt_radians, tilt_search_robot_state));
        }
    response.success = true;
    return response;
}

}  // namespace ludo_player
