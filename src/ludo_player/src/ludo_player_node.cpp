#include <exception>
#include <memory>

#include <rclcpp/rclcpp.hpp>
#include <ludo_player/scene.hpp>
#include <ludo_player/piece_mover.hpp>
#include <ludo_player/srv/get_pieces.hpp>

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
        auto add_service = node->create_service<ludo_player::srv::AddPiece>(
            "add_piece", [&](const std::shared_ptr<ludo_player::srv::AddPiece::Request> request,
                             std::shared_ptr<ludo_player::srv::AddPiece::Response> response) {
                try
                {
                    *response = scene.add(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto get_service = node->create_service<ludo_player::srv::GetPieces>(
            "get_pieces", [&](const std::shared_ptr<ludo_player::srv::GetPieces::Request>,
                              std::shared_ptr<ludo_player::srv::GetPieces::Response> response) {
                response->ids = scene.ids();
            }, rclcpp::ServicesQoS(), requests);
        auto move_service = node->create_service<ludo_player::srv::MovePiece>(
            "move_piece", [&](const std::shared_ptr<ludo_player::srv::MovePiece::Request> request,
                              std::shared_ptr<ludo_player::srv::MovePiece::Response> response) {
                try
                {
                    *response = mover.move(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        auto move_robot_service = node->create_service<ludo_player::srv::AddPiece>(
            "move_robot_to_piece", [&](const std::shared_ptr<ludo_player::srv::AddPiece::Request> request,
                                        std::shared_ptr<ludo_player::srv::AddPiece::Response> response) {
                try
                {
                    *response = mover.move_to_piece(*request);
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
                    *response = mover.jog(*request);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            }, rclcpp::ServicesQoS(), requests);
        RCLCPP_INFO(node->get_logger(), "Ready: /add_piece, /get_pieces, /move_piece, /move_robot_to_piece and /jog_grasp.");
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
