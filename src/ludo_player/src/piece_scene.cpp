#include <ludo_player/piece_scene.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ludo_player
{
void PieceScene::initialize()
{
    moveit_msgs::msg::CollisionObject board;
    board.id = "ludo_board";
    board.header.frame_id = "world";
    board.operation = board.ADD;
    board.pose.position.x = 0.04025 + 0.28 / 2;
    board.pose.position.z = BOARD_SURFACE_Z - 0.001;
    board.pose.orientation.w = 1.0;
    board.primitives.resize(1);
    board.primitives[0].type = shape_msgs::msg::SolidPrimitive::BOX;
    board.primitives[0].dimensions = {0.28, 0.28, 0.002};
    if (!interface_.applyCollisionObject(board))
        throw std::runtime_error("Could not initialize the Ludo board.");
}

srv::AddPiece::Response PieceScene::add(const srv::AddPiece::Request& request)
{
    if (request.base.header.frame_id != "world")
        throw std::invalid_argument("Position must be in the world frame, in metres.");
    const auto& point = request.base.point;
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
        throw std::invalid_argument("Position must contain finite coordinates.");
    if (std::abs(point.z - BOARD_SURFACE_Z) > 0.0001)
        throw std::invalid_argument("Piece base must lie on the board plane at Z=0.001 m.");

    std_msgs::msg::ColorRGBA color;
    color.a = 1.0;
    if (request.color == "blue") color.b = 1.0;
    else if (request.color == "red") color.r = 1.0;
    else if (request.color == "yellow") color.r = color.g = 1.0;
    else if (request.color == "black") color.r = color.g = color.b = 0.08;
    else throw std::invalid_argument("Unknown piece color.");

    // Never replace an object, including after restarting just this node.
    const auto known = interface_.getKnownObjectNames();
    std::string id;
    do { id = "ludo_piece_" + std::to_string(next_id_++); }
    while (std::find(known.begin(), known.end(), id) != known.end());

    moveit_msgs::msg::CollisionObject object;
    object.id = id;
    object.header = request.base.header;
    object.operation = object.ADD;
    object.pose.position = point;
    object.pose.position.z += PIECE_HEIGHT / 2;
    object.pose.orientation.w = 1.0;
    object.primitives.resize(1);
    object.primitives[0].type = shape_msgs::msg::SolidPrimitive::CYLINDER;
    object.primitives[0].dimensions = {PIECE_HEIGHT, PIECE_RADIUS};
    if (!interface_.applyCollisionObject(object, color))
        throw std::runtime_error("MoveIt rejected the piece.");

    srv::AddPiece::Response response;
    response.success = true;
    response.message = "Added " + id + " to the simulation scene.";
    response.id = id;
    response.center = object.pose;
    return response;
}
}  // namespace ludo_player
