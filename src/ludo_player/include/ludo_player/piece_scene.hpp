#pragma once

#include <cstddef>

#include <ludo_player/srv/add_piece.hpp>
#include <moveit/planning_scene_interface/planning_scene_interface.hpp>

namespace ludo_player
{
inline constexpr double BOARD_SURFACE_Z = 0.001;
inline constexpr double PIECE_HEIGHT = 0.024;
inline constexpr double PIECE_RADIUS = 0.004;

class PieceScene
{
public:
    void initialize();
    srv::AddPiece::Response add(const srv::AddPiece::Request& request);

private:
    moveit::planning_interface::PlanningSceneInterface interface_;
    std::size_t next_id_ = 0;
};
}  // namespace ludo_player
