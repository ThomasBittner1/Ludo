"""Store shared tilt tables, look up reachable ranges, and choose gripper angles."""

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


def intersect_tilt_ranges(first_tilt_ranges_radians, second_tilt_ranges_radians):
    """Intersect two lists of (minimum, maximum) tilt ranges in radians, including endpoints."""
    common_tilt_ranges_radians = []
    for first_min_tilt_radians, first_max_tilt_radians in first_tilt_ranges_radians:
        for second_min_tilt_radians, second_max_tilt_radians in second_tilt_ranges_radians:
            common_min_tilt_radians = max(first_min_tilt_radians, second_min_tilt_radians)
            common_max_tilt_radians = min(first_max_tilt_radians, second_max_tilt_radians)
            if common_min_tilt_radians <= common_max_tilt_radians:
                common_tilt_ranges_radians.append((common_min_tilt_radians, common_max_tilt_radians))
    return common_tilt_ranges_radians


def tilt_range_at(position, height):
    """Select tilt ranges for a position and height, intersecting nearby self-collision samples."""
    if has_no_value(position):
        raise ValueError("position unavailable")
    if has_no_value(tilt_range_tables):
        raise ValueError("Tilt ranges unavailable.")
    distance_from_shoulder = horizontal_distance_from_shoulder(position)
    if (tilt_range_tables.pickup_tilt_ranges
            and abs(tilt_range_tables.pickup_tilt_ranges[0].world_height - height) < 1e-9):
        tilt_ranges_at_height = tilt_range_tables.pickup_tilt_ranges
    elif (tilt_range_tables.lifted_tilt_ranges
          and abs(tilt_range_tables.lifted_tilt_ranges[0].world_height - height) < 1e-9):
        tilt_ranges_at_height = tilt_range_tables.lifted_tilt_ranges
    else:  # Neither returned table matches the requested height.
        raise ValueError("height unavailable")
    if (distance_from_shoulder < tilt_ranges_at_height[0].shoulder_distance_xy - 1e-9
            or distance_from_shoulder > tilt_ranges_at_height[-1].shoulder_distance_xy + 1e-9):
        raise ValueError("outside the 20–400 mm table")
    # Round up to the next sampled distance, tolerating floating-point noise at grid points.
    selected_tilt_range_index = next(
        index for index, tilt_range in enumerate(tilt_ranges_at_height)
        if tilt_range.shoulder_distance_xy >= distance_from_shoulder - 1e-9)
    selected_tilt_range = tilt_ranges_at_height[selected_tilt_range_index]
    if (selected_tilt_range.shoulder_distance_xy <= TILT_SELF_COLLISION_CHECK_MAX_DISTANCE + 1e-9
            and selected_tilt_range_index > 0 and selected_tilt_range.shoulder_distance_xy > distance_from_shoulder + 1e-9):
        # A pose between samples must satisfy both neighboring self-collision-filtered samples.
        previous_distance_tilt_range = tilt_ranges_at_height[selected_tilt_range_index - 1]
        common_tilt_ranges_radians = intersect_tilt_ranges(
            list(zip(selected_tilt_range.min_tilts_radians, selected_tilt_range.max_tilts_radians)),
            list(zip(previous_distance_tilt_range.min_tilts_radians, previous_distance_tilt_range.max_tilts_radians)))
        selected_tilt_range = copy.copy(selected_tilt_range)
        selected_tilt_range.min_tilts_radians = [
            min_tilt_radians for min_tilt_radians, max_tilt_radians in common_tilt_ranges_radians]
        selected_tilt_range.max_tilts_radians = [
            max_tilt_radians for min_tilt_radians, max_tilt_radians in common_tilt_ranges_radians]
    return selected_tilt_range


def choose_tilt_degrees(positions, height, *, preferred_tilt_degrees=0.0):
    """Choose the nearest preferred tilt shared by all positions at one height."""
    if not positions:
        raise ValueError("No positions supplied for a common tilt.")
    if not numpy.isfinite(preferred_tilt_degrees):
        raise ValueError("Preferred tilt must be a finite angle in degrees.")
    preferred_tilt_radians = numpy.deg2rad(preferred_tilt_degrees)
    common_tilt_ranges_radians = [(-numpy.inf, numpy.inf)]
    for position in positions:
        tilt_range = tilt_range_at(position, height)
        common_tilt_ranges_radians = intersect_tilt_ranges(
            common_tilt_ranges_radians, list(zip(tilt_range.min_tilts_radians, tilt_range.max_tilts_radians)))
        if not common_tilt_ranges_radians:
            raise NoCommonTiltError("No common tilt is reachable at these positions.")
    candidate_tilts_radians = []
    for min_tilt_radians, max_tilt_radians in common_tilt_ranges_radians:
        margin_radians = min(numpy.deg2rad(TILT_MARGIN_DEGREES), (max_tilt_radians - min_tilt_radians) / 2)
        candidate_tilts_radians.append(
            numpy.clip(preferred_tilt_radians, min_tilt_radians + margin_radians, max_tilt_radians - margin_radians))
    return float(numpy.rad2deg(min(candidate_tilts_radians,
                                  key=lambda tilt_radians: abs(tilt_radians - preferred_tilt_radians))))


def calculate_zero_tilt_radius_by_height():
    """Return the outermost sampled distance allowing zero tilt at each height."""
    calculated_zero_tilt_radius_by_height = {}
    if has_value(tilt_range_tables):
        for tilt_ranges_at_height in (tilt_range_tables.pickup_tilt_ranges, tilt_range_tables.lifted_tilt_ranges):
            for tilt_range in tilt_ranges_at_height:
                if any(min_tilt_radians <= 0 <= max_tilt_radians
                       for min_tilt_radians, max_tilt_radians
                       in zip(tilt_range.min_tilts_radians, tilt_range.max_tilts_radians)):
                    calculated_zero_tilt_radius_by_height[tilt_range.world_height] = max(
                        calculated_zero_tilt_radius_by_height.get(tilt_range.world_height, 0.0), tilt_range.shoulder_distance_xy)
    return calculated_zero_tilt_radius_by_height
