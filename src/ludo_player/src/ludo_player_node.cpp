#include <chrono>
#include <exception>
#include <memory>
#include <mutex>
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
        ludo_player::Scene scene(node);
        scene.initialize();
        ludo_player::RobotMotion motion(node, scene);
        // Motion remains serialized. Planning from the home state can run
        // beside it; another executor thread serves MoveIt client responses.
        auto requests = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        auto planning_requests = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        // Resource release must not wait behind a running trajectory or planner.
        auto resource_requests = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        std::mutex motion_mutex;
        auto gripper_service = node->create_service<ludo_player::srv::MoveGripper>(
            "move_gripper", [&](const std::shared_ptr<ludo_player::srv::MoveGripper::Request> request,
                                std::shared_ptr<ludo_player::srv::MoveGripper::Response> response) {
                std::lock_guard<std::mutex> motion_lock(motion_mutex);
                try
                {
                    *response = motion.move_gripper(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto plan_service = node->create_service<ludo_player::srv::MovePiecePlan>(
            "move_piece_plan", [&](const std::shared_ptr<ludo_player::srv::MovePiecePlan::Request> request,
                              std::shared_ptr<ludo_player::srv::MovePiecePlan::Response> response) {
                std::unique_lock<std::mutex> motion_lock(motion_mutex, std::defer_lock);
                if (!request->start_from_home)
                    motion_lock.lock();
                try
                {
                    if (!request->start_from_home)
                        scene.restore_collisions();
                    *response = motion.move_piece_plan(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), planning_requests);
        auto release_service = node->create_service<ludo_player::srv::DiscardPlans>(
            "discard_plans",
            [&](const std::shared_ptr<ludo_player::srv::DiscardPlans::Request> request,
                std::shared_ptr<ludo_player::srv::DiscardPlans::Response> response) {
                try
                {
                    *response = motion.discard_plans(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), resource_requests);
        auto execute_service = node->create_service<ludo_player::srv::MovePieceExecute>(
            "move_piece_execute", [&](const std::shared_ptr<ludo_player::srv::MovePieceExecute::Request> request,
                                 std::shared_ptr<ludo_player::srv::MovePieceExecute::Response> response) {
                std::lock_guard<std::mutex> motion_lock(motion_mutex);
                try
                {
                    scene.restore_collisions();
                    *response = motion.move_piece_execute(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto dice_plan_service = node->create_service<ludo_player::srv::RollDicePlan>(
            "roll_dice_plan", [&](const std::shared_ptr<ludo_player::srv::RollDicePlan::Request> request,
                                  std::shared_ptr<ludo_player::srv::RollDicePlan::Response> response) {
                std::unique_lock<std::mutex> motion_lock(motion_mutex, std::defer_lock);
                if (!request->start_from_home)
                    motion_lock.lock();
                try
                {
                    *response = motion.roll_dice_plan(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), planning_requests);
        auto roll_service = node->create_service<ludo_player::srv::RollDice>(
            "roll_dice", [&](const std::shared_ptr<ludo_player::srv::RollDice::Request> request,
                             std::shared_ptr<ludo_player::srv::RollDice::Response> response) {
                std::lock_guard<std::mutex> motion_lock(motion_mutex);
                try
                {
                    *response = motion.roll_dice(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto move_arm_service = node->create_service<ludo_player::srv::MoveArmSimple>(
            "move_arm_simple", [&](const std::shared_ptr<ludo_player::srv::MoveArmSimple::Request> request,
                                   std::shared_ptr<ludo_player::srv::MoveArmSimple::Response> response) {
                std::lock_guard<std::mutex> motion_lock(motion_mutex);
                try
                {
                    scene.update_bowl();
                    *response = motion.move_arm_simple(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto home_service = node->create_service<ludo_player::srv::MoveArmHome>(
            "move_arm_home", [&](const std::shared_ptr<ludo_player::srv::MoveArmHome::Request>,
                                std::shared_ptr<ludo_player::srv::MoveArmHome::Response> response) {
                std::lock_guard<std::mutex> motion_lock(motion_mutex);
                try
                {
                    // The explicit Home action clears pieces and their floor; automatic returns keep them.
                    scene.clear_pieces();
                    scene.update_bowl();
                    *response = motion.move_arm_home();
                    response->message = "Cleared all ROS pieces and the transfer floor. " + response->message;
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto tilt_service = node->create_service<ludo_player::srv::GetTiltRangeTables>(
            "get_tilt_range_tables", [&](const std::shared_ptr<ludo_player::srv::GetTiltRangeTables::Request> request,
                                   std::shared_ptr<ludo_player::srv::GetTiltRangeTables::Response> response) {
                std::lock_guard<std::mutex> motion_lock(motion_mutex);
                const auto start = std::chrono::steady_clock::now();
                try
                {
                    *response = motion.get_tilt_range_tables(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                RCLCPP_INFO(node->get_logger(), "Tilt range calculation took %.3f seconds.", seconds);
            }, rclcpp::ServicesQoS(), requests);
        RCLCPP_INFO(node->get_logger(),
                    "Ready: /move_piece_plan, /discard_plans, /move_piece_execute, /roll_dice_plan, /roll_dice, /move_arm_simple, /move_arm_home, /get_tilt_range_tables and /move_gripper.");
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
