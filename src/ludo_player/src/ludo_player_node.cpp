#include <chrono>
#include <exception>
#include <memory>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <ludo_player/scene.hpp>
#include <ludo_player/piece_mover.hpp>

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
        ludo_player::PieceMover mover(node, scene);
        // Keep scene mutations serialized while MoveIt clients receive replies
        // through the node's default callback group on another executor thread.
        auto requests = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        auto plan_service = node->create_service<ludo_player::srv::PlanPiece>(
            "plan_piece", [&](const std::shared_ptr<ludo_player::srv::PlanPiece::Request> request,
                              std::shared_ptr<ludo_player::srv::PlanPiece::Response> response) {
                try
                {
                    scene.update_box();
                    *response = mover.plan_piece(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto execute_service = node->create_service<ludo_player::srv::ExecutePiece>(
            "execute_piece", [&](const std::shared_ptr<ludo_player::srv::ExecutePiece::Request> request,
                                 std::shared_ptr<ludo_player::srv::ExecutePiece::Response> response) {
                try
                {
                    scene.update_box();
                    *response = mover.execute_piece(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto move_service = node->create_service<ludo_player::srv::MovePiece>(
            "move_piece", [&](const std::shared_ptr<ludo_player::srv::MovePiece::Request> request,
                              std::shared_ptr<ludo_player::srv::MovePiece::Response> response) {
                try
                {
                    scene.update_box();
                    *response = mover.move_piece(*request);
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
                    scene.update_box();
                    *response = mover.roll_dice(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto jog_service = node->create_service<ludo_player::srv::JogGrasp>(
            "jog_grasp", [&](const std::shared_ptr<ludo_player::srv::JogGrasp::Request> request,
                             std::shared_ptr<ludo_player::srv::JogGrasp::Response> response) {
                try
                {
                    scene.update_box();
                    *response = mover.jog(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto default_service = node->create_service<ludo_player::srv::DefaultPose>(
            "default_pose", [&](const std::shared_ptr<ludo_player::srv::DefaultPose::Request>,
                                std::shared_ptr<ludo_player::srv::DefaultPose::Response> response) {
                try
                {
                    // The explicit Default action clears pieces and their floor; automatic returns keep them.
                    scene.clear_pieces();
                    scene.update_box();
                    *response = mover.default_pose();
                    response->message = "Cleared all ROS pieces and the transfer floor. " + response->message;
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto tilt_service = node->create_service<ludo_player::srv::GetTiltRanges>(
            "get_tilt_ranges", [&](const std::shared_ptr<ludo_player::srv::GetTiltRanges::Request> request,
                                   std::shared_ptr<ludo_player::srv::GetTiltRanges::Response> response) {
                const auto start = std::chrono::steady_clock::now();
                try
                {
                    *response = mover.tilt_ranges(*request);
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
                    "Ready: /plan_piece, /execute_piece, /move_piece, /roll_dice, /jog_grasp, /default_pose and /get_tilt_ranges.");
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
