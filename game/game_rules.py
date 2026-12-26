"""Board rules and move selection independent of cameras, ROS, and Qt."""

import dataclasses

from helpers import has_no_value


PIECES_PER_COLOR = 4
MOVE_PIECE_OUT_OF_HOME_WHEN_NO_PIECES_OUT = True

MAIN_PATH_FIELDS = tuple(range(40))
HOME_FIELDS = {
    "blue": tuple(range(40, 44)),
    "red": tuple(range(44, 48)),
    "yellow": tuple(range(48, 52)),
    "green": tuple(range(52, 56)),
}
RED_CAPTURE_FALLBACK_HOME_FIELD = 44
FINISH_FIELDS = {
    "blue": tuple(range(56, 60)),
    "red": tuple(range(60, 64)),
    "yellow": tuple(range(64, 68)),
    "green": tuple(range(68, 72)),
}
START_FIELDS = {"blue": 0, "red": 10, "yellow": 20, "green": 30}
# Nearest to each color's start first, based on the board.yaml field positions.
HOME_EXIT_FIELD_INDICES_BY_COLOR = {
    "blue": (40, 43, 41, 42),
    "red": (47, 46, 44, 45),
    "yellow": (48, 49, 51, 50),
    "green": (53, 54, 52, 55),
}
PLAYER_ORDER = tuple(START_FIELDS)


@dataclasses.dataclass(frozen=True)
class GameMove:
    """One piece move expressed as board field indices."""

    color: str
    piece_index: int
    source_field_index: int
    destination_field_index: int


def piece_path_progress(color, field_index):
    """Count progress from this color's start, with home pieces not yet on the path."""
    if field_index in MAIN_PATH_FIELDS:
        progress = (field_index - START_FIELDS[color]) % len(MAIN_PATH_FIELDS)
    else:  # Pieces still at home have not entered the path.
        progress = -1
    return progress


def turn_move_options(piece_fields_by_color, current_player, dice_value) -> list[list[GameMove]]:
    """Order legal move sequences by strategy, trying home exits nearest to the start first."""
    color = current_player
    if color not in piece_fields_by_color or dice_value not in range(1, 7):
        raise ValueError("Moving a piece needs a current player and a dice value from 1 to 6.")
    candidates = [(index, field) for index, field in enumerate(piece_fields_by_color[color])
                  if field >= 0 and field not in FINISH_FIELDS[color]]
    if not candidates:
        raise RuntimeError(f"No unfinished {color} piece has a known field. Update the model and initialize again.")
    can_leave_home = dice_value == 6 or (
        MOVE_PIECE_OUT_OF_HOME_WHEN_NO_PIECES_OUT
        and not any(field_index in MAIN_PATH_FIELDS for field_index in piece_fields_by_color[color]))
    candidates = [(index, field) for index, field in candidates
                  if field not in HOME_FIELDS[color] or can_leave_home]
    if START_FIELDS[color] in piece_fields_by_color[color]:
        candidates = [(index, field) for index, field in candidates if field not in HOME_FIELDS[color]]
    piece_by_occupied_field = {
        field: (owner, piece_index)
        for owner, field_indices in piece_fields_by_color.items()
        for piece_index, field in enumerate(field_indices) if field >= 0
    }
    own_fields = set(piece_fields_by_color[color])
    legal_moves = []
    for index, source in candidates:
        if source in HOME_FIELDS[color]:
            destination = START_FIELDS[color]
        elif source in MAIN_PATH_FIELDS:
            progress = piece_path_progress(color, source)
            if progress + dice_value < len(MAIN_PATH_FIELDS):
                destination = MAIN_PATH_FIELDS[(source + dice_value) % len(MAIN_PATH_FIELDS)]
            else:  # The move enters the finish fields.
                destination = next(
                    (field for field in FINISH_FIELDS[color] if field not in piece_by_occupied_field), None)
                if has_no_value(destination):
                    raise RuntimeError(f"No free finish field for {color}.")
        else:  # The source field is outside the playable path.
            raise ValueError(f"The {color} piece at field {source} is outside its home and main path.")
        if destination not in own_fields:
            legal_moves.append((index, source, destination))
    game_move_options = []
    if legal_moves:
        home_exit_moves = sorted(
            (move for move in legal_moves if move[1] in HOME_FIELDS[color]),
            key=lambda move: HOME_EXIT_FIELD_INDICES_BY_COLOR[color].index(move[1]))
        path_moves = sorted(
            (move for move in legal_moves if move[1] in MAIN_PATH_FIELDS),
            key=lambda move: (-piece_path_progress(color, move[1]), move[0]))
        ordered_moves = path_moves + home_exit_moves
        finishing_moves = [move for move in ordered_moves if move[2] in FINISH_FIELDS[color]]
        six_start_moves = []
        if dice_value == 6:
            if START_FIELDS[color] in own_fields:
                six_start_moves = [move for move in ordered_moves if move[1] == START_FIELDS[color]]
            else:  # A free start field or an opponent allows a piece to leave home.
                six_start_moves = home_exit_moves
        opponent_start_fields_with_home_pieces = {
            start_field for opponent_color, start_field in START_FIELDS.items()
            if opponent_color != color and any(
                field_index in HOME_FIELDS[opponent_color]
                for field_index in piece_fields_by_color.get(opponent_color, ()))
        }
        opponent_start_moves = [
            move for move in ordered_moves if move[1] in opponent_start_fields_with_home_pieces]
        ranked_moves = []
        for move_group in (finishing_moves, six_start_moves, opponent_start_moves, ordered_moves):
            for move in move_group:
                if move not in ranked_moves:
                    ranked_moves.append(move)
        for index, source, destination in ranked_moves:
            game_moves = []
            if destination in piece_by_occupied_field:
                owner, occupant_index = piece_by_occupied_field[destination]
                captured_piece_home_field = next(
                    (field for field in HOME_FIELDS[owner] if field not in piece_by_occupied_field), None)
                if has_no_value(captured_piece_home_field):
                    raise RuntimeError(f"No free home field for the captured {owner} piece.")
                game_moves.append(GameMove(
                    color=owner, piece_index=occupant_index, source_field_index=destination,
                    destination_field_index=captured_piece_home_field))
            game_moves.append(GameMove(
                color=color, piece_index=index, source_field_index=source, destination_field_index=destination))
            game_move_options.append(game_moves)
    return game_move_options


def choose_turn_moves(piece_fields_by_color, current_player, dice_value) -> list[GameMove]:
    """Choose the highest-priority legal move sequence for the current turn."""
    game_move_options = turn_move_options(piece_fields_by_color, current_player, dice_value)
    if game_move_options:
        game_moves = game_move_options[0]
    else:  # No legal destination is available for this roll.
        game_moves = []
    return game_moves
