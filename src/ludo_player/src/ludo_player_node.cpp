#include <chrono>
#include <exception>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <ludo_player/scene.hpp>
#include <ludo_player/robot_motion.hpp>

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>(
        "ludo_player", rclcpp::NodeOptions().automatically_declare_parameters_from_overrides(true));
    int exit_code = 0;
    try
    {
        ludo_player::Scene planning_scene(node);
        planning_scene.initialize();
        ludo_player::MotionSafety motion_safety(node);
        ludo_player::JointCalibrationMap joint_calibration_map(node);
        ludo_player::RobotMotion robot_motion(node, planning_scene, motion_safety, joint_calibration_map);
        // Motion remains serialized. Planning from the home state can run
        // beside it; another executor thread serves MoveIt client responses.
        auto motion_callback_group = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        auto planning_callback_group = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        // Resource release must not wait behind a running trajectory or planner.
        auto plan_discard_callback_group = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        std::mutex motion_mutex;
        auto gripper_service = node->create_service<ludo_player::srv::MoveGripper>(
            "move_gripper",
            [&](const std::shared_ptr<ludo_player::srv::MoveGripper::Request> request,
                std::shared_ptr<ludo_player::srv::MoveGripper::Response> response)
            {
                std::lock_guard<std::mutex> motion_lock(motion_mutex);
                try
                {
                    if (request->reload_joint_calibration)
                        robot_motion.reload_joint_calibration();
                    *response = robot_motion.move_gripper(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            },
            rclcpp::ServicesQoS(), motion_callback_group);
        auto piece_plan_service = node->create_service<ludo_player::srv::MovePiecePlan>(
            "move_piece_plan",
            [&](const std::shared_ptr<ludo_player::srv::MovePiecePlan::Request> request,
                std::shared_ptr<ludo_player::srv::MovePiecePlan::Response> response)
            {
                std::unique_lock<std::mutex> motion_lock(motion_mutex, std::defer_lock);
                if (!request->use_home_start_state || request->reload_joint_calibration)
                    motion_lock.lock();
                const auto planning_start_timestamp = std::chrono::steady_clock::now();
                try
                {
                    if (!request->use_home_start_state)
                        planning_scene.restore_collisions();
                    if (request->reload_joint_calibration)
                        robot_motion.reload_joint_calibration();
                    *response = robot_motion.move_piece_plan(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
                std::ostringstream planning_message;
                planning_message << response->message << " Planning took " << std::fixed << std::setprecision(2)
                                 << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                                  planning_start_timestamp).count()
                                 << " s.";
                response->message = planning_message.str();
            },
            rclcpp::ServicesQoS(), planning_callback_group);
        auto plan_discard_service = node->create_service<ludo_player::srv::DiscardPlans>(
            "discard_plans",
            [&](const std::shared_ptr<ludo_player::srv::DiscardPlans::Request> request,
                std::shared_ptr<ludo_player::srv::DiscardPlans::Response> response)
            {
                try
                {
                    *response = robot_motion.discard_plans(*request);
                    if (request->reload_joint_calibration)
                    {
                        // Apply cancellation first; an optional reload never delays preemption.
                        std::unique_lock<std::mutex> motion_lock(motion_mutex, std::try_to_lock);
                        if (!motion_lock.owns_lock())
                            throw std::runtime_error("Plans discarded; joint calibration reload requires idle motion.");
                        robot_motion.reload_joint_calibration();
                    }
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            },
            rclcpp::ServicesQoS(), plan_discard_callback_group);
        auto piece_execute_service = node->create_service<ludo_player::srv::MovePieceExecute>(
            "move_piece_execute",
            [&](const std::shared_ptr<ludo_player::srv::MovePieceExecute::Request> request,
                std::shared_ptr<ludo_player::srv::MovePieceExecute::Response> response)
            {
                std::lock_guard<std::mutex> motion_lock(motion_mutex);
                try
                {
                    planning_scene.restore_collisions();
                    if (request->reload_joint_calibration)
                        robot_motion.reload_joint_calibration();
                    *response = robot_motion.move_piece_execute(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            },
            rclcpp::ServicesQoS(), motion_callback_group);
        auto dice_plan_service = node->create_service<ludo_player::srv::RollDicePlan>(
            "roll_dice_plan",
            [&](const std::shared_ptr<ludo_player::srv::RollDicePlan::Request> request,
                std::shared_ptr<ludo_player::srv::RollDicePlan::Response> response)
            {
                std::unique_lock<std::mutex> motion_lock(motion_mutex, std::defer_lock);
                if (!request->use_home_start_state || request->reload_joint_calibration)
                    motion_lock.lock();
                const auto planning_start_timestamp = std::chrono::steady_clock::now();
                try
                {
                    if (request->reload_joint_calibration)
                        robot_motion.reload_joint_calibration();
                    *response = robot_motion.roll_dice_plan(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
                std::ostringstream planning_message;
                planning_message << response->message << " Planning took " << std::fixed << std::setprecision(2)
                                 << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                                  planning_start_timestamp).count()
                                 << " s.";
                response->message = planning_message.str();
            },
            rclcpp::ServicesQoS(), planning_callback_group);
        auto dice_execute_service = node->create_service<ludo_player::srv::RollDiceExecute>(
            "roll_dice_execute",
            [&](const std::shared_ptr<ludo_player::srv::RollDiceExecute::Request> request,
                std::shared_ptr<ludo_player::srv::RollDiceExecute::Response> response)
            {
                std::lock_guard<std::mutex> motion_lock(motion_mutex);
                try
                {
                    if (request->reload_joint_calibration)
                        robot_motion.reload_joint_calibration();
                    *response = robot_motion.roll_dice_execute(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            },
            rclcpp::ServicesQoS(), motion_callback_group);
        auto move_arm_service = node->create_service<ludo_player::srv::MoveArmSimple>(
            "move_arm_simple",
            [&](const std::shared_ptr<ludo_player::srv::MoveArmSimple::Request> request,
                std::shared_ptr<ludo_player::srv::MoveArmSimple::Response> response)
            {
                std::lock_guard<std::mutex> motion_lock(motion_mutex);
                try
                {
                    if (request->reload_joint_calibration)
                        robot_motion.reload_joint_calibration();
                    *response = robot_motion.move_arm_simple(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            },
            rclcpp::ServicesQoS(), motion_callback_group);
        auto arm_home_service = node->create_service<ludo_player::srv::MoveArmHome>(
            "move_arm_home",
            [&](const std::shared_ptr<ludo_player::srv::MoveArmHome::Request> request,
                std::shared_ptr<ludo_player::srv::MoveArmHome::Response> response)
            {
                std::lock_guard<std::mutex> motion_lock(motion_mutex);
                try
                {
                    if (request->reload_joint_calibration)
                        robot_motion.reload_joint_calibration();
                    *response = robot_motion.move_arm_home(*request);
                    response->message = "Cleared all ROS pieces and the transfer floor. " + response->message;
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            },
            rclcpp::ServicesQoS(), motion_callback_group);
        auto tilt_range_tables_service = node->create_service<ludo_player::srv::GetTiltRangeTables>(
            "get_tilt_range_tables",
            [&](const std::shared_ptr<ludo_player::srv::GetTiltRangeTables::Request> request,
                std::shared_ptr<ludo_player::srv::GetTiltRangeTables::Response> response)
            {
                std::lock_guard<std::mutex> motion_lock(motion_mutex);
                const auto calculation_start_timestamp = std::chrono::steady_clock::now();
                try
                {
                    if (request->reload_joint_calibration)
                        robot_motion.reload_joint_calibration();
                    *response = robot_motion.get_tilt_range_tables(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
                const double calculation_duration_seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - calculation_start_timestamp)
                        .count();
                RCLCPP_INFO(node->get_logger(), "Tilt range calculation took %.3f seconds.",
                            calculation_duration_seconds);
            },
            rclcpp::ServicesQoS(), motion_callback_group);
        RCLCPP_INFO(
            node->get_logger(),
            "Ready: /move_piece_plan, /discard_plans, /move_piece_execute, /roll_dice_plan, /roll_dice_execute, /move_arm_simple, /move_arm_home, /get_tilt_range_tables and /move_gripper.");
        rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 4);
        executor.add_node(node);
        executor.spin();
    }
    catch (const std::exception& error)
    {
        RCLCPP_ERROR(node->get_logger(), "%s", error.what());
        exit_code = 1;
    }
    rclcpp::shutdown();
    return exit_code;
}
