"""Choose home destinations for the shared piece-movement queue."""

import numpy
import scipy.optimize

import board_helpers
from helpers import has_no_value


def home_piece_targets(window, observed_pieces, pending_targets, home_fields_by_color):
    """Preserve home occupants and assign the remaining pieces to free home slots."""
    if has_no_value(pending_targets):
        home_targets = []
        for color, field_indices in window.piece_fields_by_color.items():
            occupied_home_fields = set(field_indices) & set(home_fields_by_color[color])
            piece_indices = [index for index, field_index in enumerate(field_indices)
                             if field_index >= 0 and field_index not in occupied_home_fields]
            free_home_fields = [field_index for field_index in home_fields_by_color[color]
                                if field_index not in occupied_home_fields]
            if piece_indices:
                observed_positions_xy = numpy.asarray(
                    [observed_pieces[color, index].board_position[:2] for index in piece_indices])
                target_positions_xy = board_helpers.FIELD_POSITIONS[free_home_fields, :2]
                distances_m = numpy.linalg.norm(
                    observed_positions_xy[:, None, :] - target_positions_xy[None, :, :], axis=2)
                assigned_piece_indices, assigned_target_indices = scipy.optimize.linear_sum_assignment(distances_m)
                for piece_index, target_index in zip(assigned_piece_indices, assigned_target_indices):
                    target = (color, piece_indices[piece_index], free_home_fields[target_index])
                    home_targets.append(target)
                    window.append_service_message(
                        f"Queued {color.capitalize()} #{target[1] + 1} for home field {target[2]}.")
    else:  # Remove placements confirmed by execution; final centering verifies their physical positions.
        home_targets = [target for target in pending_targets
                        if window.piece_fields_by_color[target[0]][target[1]] != target[2]]
    return home_targets
