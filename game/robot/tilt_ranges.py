"""Store shared tilt tables, look up reachable intervals, and choose gripper angles."""

import copy

import numpy

from helpers import has_no_value
from helpers import has_value


TILT_MARGIN_DEGREES = 0.1
# Match the startup table cutoff in src/ludo_player/src/robot_services.cpp.
TILT_SELF_COLLISION_CHECK_MAX_DISTANCE = 0.075

tilt_range_tables = None
zero_tilt_radius_by_height = {}


class NoCommonTiltError(ValueError):
    """The requested positions have no shared reachable gripper tilt."""


def set_tilt_range_tables(loaded_tilt_range_tables):
    """Replace or clear the shared tables and rebuild their zero-tilt radius cache."""
    global tilt_range_tables
    global zero_tilt_radius_by_height
    tilt_range_tables = loaded_tilt_range_tables
    zero_tilt_radius_by_height = calculate_zero_tilt_radius_by_height()


def horizontal_distance_from_shoulder(position):
    """Return the target's XY distance from the shoulder, or None without the inputs."""
    distance_from_shoulder = None
    if has_value(position) and has_value(tilt_range_tables):
        shoulder_position = tilt_range_tables.shoulder_position
        distance_from_shoulder = float(numpy.hypot(
            position[0] - shoulder_position.x, position[1] - shoulder_position.y))
    return distance_from_shoulder


def intersect_tilt_intervals(first_tilt_ranges_radians, second_tilt_ranges_radians):
    """Intersect two lists of (minimum, maximum) tilt ranges in radians, including endpoints."""
    common_tilt_intervals_radians = []
    for first_min_tilt_radians, first_max_tilt_radians in first_tilt_ranges_radians:
        for second_min_tilt_radians, second_max_tilt_radians in second_tilt_ranges_radians:
            common_min_tilt_radians = max(first_min_tilt_radians, second_min_tilt_radians)
            common_max_tilt_radians = min(first_max_tilt_radians, second_max_tilt_radians)
            if common_min_tilt_radians <= common_max_tilt_radians:
                common_tilt_intervals_radians.append((common_min_tilt_radians, common_max_tilt_radians))
    return common_tilt_intervals_radians


def tilt_range_row(position, height):
    """Select a height/distance row, intersecting nearby self-collision samples when needed."""
    if has_no_value(position):
        raise ValueError("position unavailable")
    if has_no_value(tilt_range_tables):
        raise ValueError("Tilt ranges unavailable.")
    distance_from_shoulder = horizontal_distance_from_shoulder(position)
    tilt_rows_at_height = [row for row in tilt_range_tables.tilt_ranges if abs(row.world_height - height) < 1e-9]
    if not tilt_rows_at_height:
        raise ValueError("height unavailable")
    if (distance_from_shoulder < tilt_rows_at_height[0].shoulder_distance_xy - 1e-9
            or distance_from_shoulder > tilt_rows_at_height[-1].shoulder_distance_xy + 1e-9):
        raise ValueError("outside the 20–400 mm table")
    # Round up to the next sampled distance, tolerating floating-point noise at grid points.
    selected_row_index = next(index for index, row in enumerate(tilt_rows_at_height)
                              if row.shoulder_distance_xy >= distance_from_shoulder - 1e-9)
    selected_row = tilt_rows_at_height[selected_row_index]
    if (selected_row.shoulder_distance_xy <= TILT_SELF_COLLISION_CHECK_MAX_DISTANCE + 1e-9
            and selected_row_index > 0 and selected_row.shoulder_distance_xy > distance_from_shoulder + 1e-9):
        # A pose between samples must satisfy both neighboring self-collision-filtered rows.
        lower_distance_row = tilt_rows_at_height[selected_row_index - 1]
        common_tilt_intervals_radians = intersect_tilt_intervals(
            list(zip(selected_row.min_tilts_radians, selected_row.max_tilts_radians)),
            list(zip(lower_distance_row.min_tilts_radians, lower_distance_row.max_tilts_radians)))
        selected_row = copy.copy(selected_row)
        selected_row.min_tilts_radians = [
            min_tilt_radians for min_tilt_radians, max_tilt_radians in common_tilt_intervals_radians]
        selected_row.max_tilts_radians = [
            max_tilt_radians for min_tilt_radians, max_tilt_radians in common_tilt_intervals_radians]
    return selected_row


def choose_tilt_degrees(positions, height, *, preferred_tilt_degrees=0.0):
    """Choose the nearest preferred tilt shared by all positions at one height."""
    if not positions:
        raise ValueError("No positions supplied for a common tilt.")
    if not numpy.isfinite(preferred_tilt_degrees):
        raise ValueError("Preferred tilt must be a finite angle in degrees.")
    preferred_tilt_radians = numpy.deg2rad(preferred_tilt_degrees)
    tilt_intervals_radians = [(-numpy.inf, numpy.inf)]
    for position in positions:
        row = tilt_range_row(position, height)
        tilt_intervals_radians = intersect_tilt_intervals(
            tilt_intervals_radians, list(zip(row.min_tilts_radians, row.max_tilts_radians)))
        if not tilt_intervals_radians:
            raise NoCommonTiltError("No common tilt is reachable at these positions.")
    candidate_tilts_radians = []
    for min_tilt_radians, max_tilt_radians in tilt_intervals_radians:
        margin_radians = min(numpy.deg2rad(TILT_MARGIN_DEGREES), (max_tilt_radians - min_tilt_radians) / 2)
        candidate_tilts_radians.append(
            numpy.clip(preferred_tilt_radians, min_tilt_radians + margin_radians, max_tilt_radians - margin_radians))
    return float(numpy.rad2deg(min(candidate_tilts_radians,
                                  key=lambda tilt_radians: abs(tilt_radians - preferred_tilt_radians))))


def calculate_zero_tilt_radius_by_height():
    """Return the outermost sampled distance allowing zero tilt at each height."""
    calculated_zero_tilt_radius_by_height = {}
    if has_value(tilt_range_tables):
        for row in tilt_range_tables.tilt_ranges:
            if any(min_tilt_radians <= 0 <= max_tilt_radians
                   for min_tilt_radians, max_tilt_radians
                   in zip(row.min_tilts_radians, row.max_tilts_radians)):
                calculated_zero_tilt_radius_by_height[row.world_height] = max(
                    calculated_zero_tilt_radius_by_height.get(row.world_height, 0.0), row.shoulder_distance_xy)
    return calculated_zero_tilt_radius_by_height
