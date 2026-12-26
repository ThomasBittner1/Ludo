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


def distance_from_shoulder_xy(position_xy):
    """Return the target's XY distance from the shoulder, or None without the inputs."""
    distance_from_shoulder = None
    if has_value(position_xy) and has_value(tilt_range_tables):
        shoulder_position = tilt_range_tables.shoulder_position
        distance_from_shoulder = float(numpy.hypot(
            position_xy[0] - shoulder_position.x, position_xy[1] - shoulder_position.y))
    return distance_from_shoulder


def intersect_tilt_ranges(first_tilt_range, second_tilt_range):
    """Copy the first entry with the shared bounds, marking an empty overlap unreachable."""
    common_tilt_range = copy.copy(first_tilt_range)
    if first_tilt_range.reachable and second_tilt_range.reachable:
        common_tilt_range.min_tilt_radians = max(first_tilt_range.min_tilt_radians, second_tilt_range.min_tilt_radians)
        common_tilt_range.max_tilt_radians = min(first_tilt_range.max_tilt_radians, second_tilt_range.max_tilt_radians)
        common_tilt_range.reachable = common_tilt_range.min_tilt_radians <= common_tilt_range.max_tilt_radians
    else:  # Both entries must have a reachable tilt before their bounds can overlap.
        common_tilt_range.reachable = False
    return common_tilt_range


def tilt_range_at(position_xy, height):
    """Select tilt ranges for an XY position and height, intersecting nearby self-collision samples."""
    if has_no_value(position_xy):
        raise ValueError("position unavailable")
    if has_no_value(tilt_range_tables):
        raise ValueError("Tilt ranges unavailable.")
    distance_from_shoulder = distance_from_shoulder_xy(position_xy)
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
        selected_tilt_range = intersect_tilt_ranges(selected_tilt_range, previous_distance_tilt_range)
    return selected_tilt_range


def choose_tilt_degrees(positions_xy, height, *, preferred_tilt_degrees=0.0):
    """Choose the nearest preferred tilt shared by all XY positions at one height."""
    if not positions_xy:
        raise ValueError("No positions supplied for a common tilt.")
    if not numpy.isfinite(preferred_tilt_degrees):
        raise ValueError("Preferred tilt must be a finite angle in degrees.")
    preferred_tilt_radians = numpy.deg2rad(preferred_tilt_degrees)
    common_tilt_range = None
    for position_xy in positions_xy:
        tilt_range = tilt_range_at(position_xy, height)
        if has_value(common_tilt_range):
            common_tilt_range = intersect_tilt_ranges(common_tilt_range, tilt_range)
        else:  # The first position initializes the common bounds.
            common_tilt_range = tilt_range
        if not common_tilt_range.reachable:
            raise NoCommonTiltError("No common tilt is reachable at these positions.")
    margin_radians = min(
        numpy.deg2rad(TILT_MARGIN_DEGREES),
        (common_tilt_range.max_tilt_radians - common_tilt_range.min_tilt_radians) / 2)
    selected_tilt_radians = numpy.clip(
        preferred_tilt_radians,
        common_tilt_range.min_tilt_radians + margin_radians,
        common_tilt_range.max_tilt_radians - margin_radians)
    return float(numpy.rad2deg(selected_tilt_radians))


def calculate_zero_tilt_radius_by_height():
    """Return the outermost sampled distance allowing zero tilt at each height."""
    calculated_zero_tilt_radius_by_height = {}
    if has_value(tilt_range_tables):
        for tilt_ranges_at_height in (tilt_range_tables.pickup_tilt_ranges, tilt_range_tables.lifted_tilt_ranges):
            for tilt_range in tilt_ranges_at_height:
                if tilt_range.reachable and tilt_range.min_tilt_radians <= 0 <= tilt_range.max_tilt_radians:
                    calculated_zero_tilt_radius_by_height[tilt_range.world_height] = max(
                        calculated_zero_tilt_radius_by_height.get(tilt_range.world_height, 0.0), tilt_range.shoulder_distance_xy)
    return calculated_zero_tilt_radius_by_height
