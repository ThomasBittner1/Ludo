#include <chrono>
#include <exception>
#include <memory>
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
        // Keep scene mutations serialized while MoveIt clients receive replies
        // through the node's default callback group on another executor thread.
        auto requests = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        auto gripper_pose_service = node->create_service<ludo_player::srv::GetGripperPose>(
            "get_gripper_pose", [&](const std::shared_ptr<ludo_player::srv::GetGripperPose::Request> request,
                                    std::shared_ptr<ludo_player::srv::GetGripperPose::Response> response) {
                try
                {
                    *response = motion.get_gripper_pose(*request);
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
                try
                {
                    scene.update_bowl();
                    *response = motion.move_piece_plan(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto execute_service = node->create_service<ludo_player::srv::MovePieceExecute>(
            "move_piece_execute", [&](const std::shared_ptr<ludo_player::srv::MovePieceExecute::Request> request,
                                 std::shared_ptr<ludo_player::srv::MovePieceExecute::Response> response) {
                try
                {
                    scene.update_bowl();
                    *response = motion.move_piece_execute(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto roll_service = node->create_service<ludo_player::srv::RollDice>(
            "roll_dice", [&](const std::shared_ptr<ludo_player::srv::RollDice::Request> request,
                             std::shared_ptr<ludo_player::srv::RollDice::Response> response) {
                try
                {
                    scene.update_bowl();
                    *response = motion.roll_dice(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto move_arm_service = node->create_service<ludo_player::srv::MoveArmToPosition>(
            "move_arm_to_position", [&](const std::shared_ptr<ludo_player::srv::MoveArmToPosition::Request> request,
                             std::shared_ptr<ludo_player::srv::MoveArmToPosition::Response> response) {
                try
                {
                    scene.update_bowl();
                    *response = motion.move_arm_to_position(*request);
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
                    "Ready: /move_piece_plan, /move_piece_execute, /roll_dice, /move_arm_to_position, /move_arm_home, /get_tilt_range_tables and /get_gripper_pose.");
        rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 2);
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
