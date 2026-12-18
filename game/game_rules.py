"""Board rules and move selection independent of cameras, ROS, and Qt."""

import random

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
FINISH_FIELDS = {
    "blue": tuple(range(56, 60)),
    "red": tuple(range(60, 64)),
    "yellow": tuple(range(64, 68)),
    "green": tuple(range(68, 72)),
}
START_FIELDS = {"blue": 0, "red": 10, "yellow": 20, "green": 30}
PLAYER_ORDER = tuple(START_FIELDS)


def choose_turn_moves(piece_fields_by_color, current_player, dice_value):
    """Choose an unblocked move, or return no moves when the roll cannot be used."""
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
            progress = (source - START_FIELDS[color]) % len(MAIN_PATH_FIELDS)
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
    game_moves = []
    if legal_moves:
        preferred_moves = [move for move in legal_moves if move[2] in FINISH_FIELDS[color]]
        if dice_value == 6 and not preferred_moves:
            if START_FIELDS[color] in own_fields:
                preferred_moves = [move for move in legal_moves if move[1] == START_FIELDS[color]]
            else:  # A free start field or an opponent allows a piece to leave home.
                preferred_moves = [move for move in legal_moves if move[1] in HOME_FIELDS[color]]
        index, source, destination = random.choice(preferred_moves or legal_moves)
        if destination in piece_by_occupied_field:
            owner, occupant_index = piece_by_occupied_field[destination]
            captured_piece_home_field = next(
                (field for field in HOME_FIELDS[owner] if field not in piece_by_occupied_field), None)
            if has_no_value(captured_piece_home_field):
                raise RuntimeError(f"No free home field for the captured {owner} piece.")
            game_moves.append((owner, occupant_index, destination, captured_piece_home_field))
        game_moves.append((color, index, source, destination))
    return game_moves
