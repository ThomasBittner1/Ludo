#include <exception>
#include <memory>

#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <ludo_player/piece_scene.hpp>

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("ludo_player");
    int exit_code = 0;
    try
    {
        ludo_player::PieceScene scene;
        scene.initialize();
        auto publisher = node->create_publisher<visualization_msgs::msg::MarkerArray>(
            "piece_labels", rclcpp::QoS(1).transient_local());
        visualization_msgs::msg::MarkerArray labels;
        auto service = node->create_service<ludo_player::srv::AddPiece>(
            "add_piece", [&](const std::shared_ptr<ludo_player::srv::AddPiece::Request> request,
                             std::shared_ptr<ludo_player::srv::AddPiece::Response> response) {
                try
                {
                    *response = scene.add(*request);
                    visualization_msgs::msg::Marker label;
                    label.header.frame_id = "world";
                    label.header.stamp = node->now();
                    label.ns = "piece_indices";
                    label.id = static_cast<int>(labels.markers.size());
                    label.type = label.TEXT_VIEW_FACING;
                    label.action = label.ADD;
                    label.pose = response->center;
                    label.pose.position.z += ludo_player::PIECE_HEIGHT / 2 + 0.006;
                    label.scale.z = 0.008;
                    label.color.r = label.color.a = 1.0;
                    label.color.g = 0.85;
                    label.color.b = 0.2;
                    label.text = request->color + " " + response->id.substr(11);
                    labels.markers.push_back(label);
                    publisher->publish(labels);
                }
                catch (const std::exception& error)
                {
                    response->success = false;
                    response->message = error.what();
                }
            });
        RCLCPP_INFO(node->get_logger(), "Ready: /add_piece adds a piece to the scene.");
        rclcpp::spin(node);
    }
    catch (const std::exception& error)
    {
        RCLCPP_ERROR(node->get_logger(), "%s", error.what());
        exit_code = 1;
    }
    rclcpp::shutdown();
    return exit_code;
}
