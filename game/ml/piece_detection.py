"""Independent snapshot of piece detection and calibration controls for the ML viewer."""

import json
import math
import dataclasses
import pathlib
import sys

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtWidgets

import helpers

GAME_MODULE_DIRECTORY = pathlib.Path(__file__).resolve().parents[1]
if str(GAME_MODULE_DIRECTORY) not in sys.path:
    # Share only the existing native helper; local Python modules remain first.
    sys.path.append(str(GAME_MODULE_DIRECTORY))

try:
    import cpp._piece_symmetry
except ImportError as error:
    raise ImportError(
        "Build the shared symmetry helper from the workspace root: "
        "cmake -S game/cpp -B build/piece_symmetry -DCMAKE_BUILD_TYPE=Release "
        f'-DPython_EXECUTABLE="{sys.executable}" '
        "then cmake --build build/piece_symmetry --parallel 2."
    ) from error


# OpenCV 5 changed nearest-neighbor affine sampling. Probe the Python build so
# the native helper matches it even when linked against another OpenCV version.
_EXACT_NEAREST = bool(cv2.warpAffine(
    numpy.arange(8, dtype=numpy.uint8).reshape(1, 8),
    numpy.float32(((1, 0, 0.5001), (0, 1, 0))), (8, 1), flags=cv2.INTER_NEAREST,
)[0, 4] == 3)


SETTINGS_FILE = pathlib.Path(__file__).resolve().with_name("pieces_colors.json")
DEFAULT_TRACKING_DISAPPEAR_TIME_MS = 250
COLORS = ("yellow", "blue", "green", "red")
COLOR_BGR = {"yellow": (0, 255, 255), "blue": (255, 0, 0),
             "green": (0, 255, 0), "red": (0, 0, 255)}
DISPLAY_ELEMENTS = (
    ("contours", "Contours"),
    ("axes", "Mirror axes"),
    ("bounds", "Bounding boxes"),
    ("base_edges", "Base edges"),
    ("midpoints", "Height midpoints"),
    ("labels", "Dimensions"),
    ("detected_base_centers", "Detected base centers"),
    ("tracked_base_centers", "Tracked base centers"),
)


@dataclasses.dataclass(frozen=True)
class SliderSpec:
    key: str
    label: str
    minimum: int
    maximum: int
    scale: int = 1
    step: int = 1
    tooltip: str = ""


COLOR_SPACES = {"hsv": "HSV", "lab": "Lab", "hsv*lab": "HSV*LAB"}
COLOR_RANGE_GROUPS = {
    "hsv": ("HSV range (H min > H max wraps around red)", (
        SliderSpec("h_min", "H min", 0, 179),
        SliderSpec("h_max", "H max", 0, 179),
        SliderSpec("s_min", "S min", 0, 255),
        SliderSpec("s_max", "S max", 0, 255),
        SliderSpec("v_min", "V min", 0, 255),
        SliderSpec("v_max", "V max", 0, 255),
    )),
    "lab": ("Lab range (8-bit channels: 0–255)", (
        SliderSpec("l_min", "L min", 0, 255),
        SliderSpec("l_max", "L max", 0, 255),
        SliderSpec("a_min", "a(g->r) min", 0, 255),
        SliderSpec("a_max", "a(g->r) max", 0, 255),
        SliderSpec("b_min", "b(b-y) min", 0, 255),
        SliderSpec("b_max", "b(b-y) max", 0, 255),
    )),
}
LAB_DEFAULTS = {"l_min": 0, "l_max": 255, "a_min": 0, "a_max": 255, "b_min": 0, "b_max": 255}
COLOR_SLIDER_GROUPS = (
    ("Contour filters", (
        SliderSpec("min_area", "Minimum area (px squared)", 0, 20000, tooltip=(
            "Smallest accepted contour area, measured in full-resolution square pixels.\n"
            "Increase to reject small specks and noise."
        )),
        SliderSpec("max_area", "Maximum area (px squared)", 1, 20000, tooltip=(
            "Largest accepted contour area, measured in full-resolution square pixels.\n"
            "Decrease to reject large background regions or merged pieces."
        )),
        SliderSpec("min_circularity", "Minimum circularity", 0, 100, scale=100, tooltip=(
            "Roundness: 4 * pi * area / perimeter squared.\n"
            "1 is a perfect circle; irregular or elongated shapes have lower values.\n"
            "Increase to require rounder shapes; lower for pieces viewed from the side.\n"
            "Set to 0 to disable this filter."
        )),
    )),
)
SHARED_SLIDER_GROUPS = (
    ("Mask cleanup (radius 0 disables opening/closing)", (
        SliderSpec("opening_radius", "Opening radius (px)", 0, 10),
        SliderSpec("closing_radius", "Closing radius (px)", 0, 10),
        SliderSpec("blur_kernel", "Median blur kernel (px)", 1, 31, step=2),
    )),
    ("Mirror axis", (
        SliderSpec("axis_angle_step", "Angle search step (degrees)", 1, 15, tooltip=(
            "Search possible mirror-line directions at this spacing, then refine the best to 1 degree.\n"
            "Lower values search more thoroughly but take longer."
        )),
        SliderSpec("axis_offset_percent", "Maximum axis offset (%)", 0, 20, tooltip=(
            "How far the mirror line may move sideways from the silhouette centroid,\n"
            "as a percentage of the piece's longest bounding-box dimension.\n"
            "Allows for segmentation noise or missing pixels on one side."
        )),
        SliderSpec("axis_profile_weight", "Pawn profile influence", 0, 100, scale=100, tooltip=(
            "Prefer a width profile with a broad base, a narrower neck, and a rounded head.\n"
            "Helps distinguish competing mirror axes. Set to 0 to use symmetry alone."
        )),
    )),
    ("Base center", (
        SliderSpec("base_offset_percent", "Offset at ratio 1.75 (%)", 0, 100, tooltip=(
            "Distance from the symmetry-line midpoint towards its base endpoint at ratio 1.75.\n"
            "0% stays at the midpoint; 100% reaches the endpoint. Default: 50%.\n"
            "The offset is zero up to ratio 1.05, blends linearly up to 1.75,\n"
            "and stays at this value for higher ratios."
        )),
    )),
    ("Base center tracking", (
        SliderSpec("tracking_disappear_time_ms", "Disappear time (ms)", 0, 2000, step=10, tooltip=(
            "Keep a tracked piece at its last detected base center for this long after it disappears.\n"
            "The game continues to receive that tracked position during this interval.\n"
            "Set to 0 to remove missing pieces immediately. Default: 250 ms."
        )),
    )),
)
DEFAULT_GROUP_COUNT = 1
MAX_GROUP_COUNT = 4
GROUP_SPECS = {spec.key: spec for _, group in (*COLOR_RANGE_GROUPS.values(), *COLOR_SLIDER_GROUPS)
               for spec in group}
SHARED_SPECS = {spec.key: spec for _, group in SHARED_SLIDER_GROUPS for spec in group}


def default_settings():
    settings = {"version": 2, "colors": {}}
    hsv_ranges = {
        "yellow": (20, 40, 80, 255, 70, 255),
        "blue": (95, 130, 70, 255, 50, 255),
        "green": (45, 85, 70, 255, 50, 255),
        "red": (170, 10, 100, 255, 70, 255),
    }
    for color, bounds in hsv_ranges.items():
        group_values = dict(
            zip(("h_min", "h_max", "s_min", "s_max", "v_min", "v_max"), bounds)
        )
        group_values.update(
            enabled=True, color_space="hsv", **LAB_DEFAULTS,
            min_area=75, max_area=3000, min_circularity=0,
        )
        settings["colors"][color] = dict(
            group_count=DEFAULT_GROUP_COUNT,
            groups=[dict(group_values) for _group_index in range(MAX_GROUP_COUNT)],
            opening_radius=1, closing_radius=1, blur_kernel=5,
            axis_angle_step=5, axis_offset_percent=8, axis_profile_weight=0.25,
            base_offset_percent=50,
            tracking_disappear_time_ms=DEFAULT_TRACKING_DISAPPEAR_TIME_MS,
        )
    return settings


def normalize_display_settings(settings):
    """Normalize saved display preferences for controls and previews alike."""
    settings = settings if isinstance(settings, dict) else {}
    display = settings.get("display_elements", {})
    display = dict(display) if isinstance(display, dict) else {}
    for key in ("axes", "bounds", "base_edges", "midpoints"):
        display.setdefault(key, display.get("lines", True))
    display.setdefault("labels", display.get("dimensions", True))
    display.setdefault("detected_base_centers", display.pop("base_centers", True))
    enabled_colors = settings.get("enabled_colors", {})
    enabled_colors = enabled_colors if isinstance(enabled_colors, dict) else {}
    blend_percents = settings.get("blend_percents", {})
    blend_percents = blend_percents if isinstance(blend_percents, dict) else {}
    active_color = settings.get("active_color", COLORS[0])
    normalized = {
        "active_color": active_color if active_color in COLORS else COLORS[0],
        "display_elements": {key: display.get(key, True) if isinstance(display.get(key, True), bool) else True
                             for key, _label in DISPLAY_ELEMENTS},
        "enabled_colors": {color: enabled_colors.get(color, True)
                           if isinstance(enabled_colors.get(color, True), bool) else True for color in COLORS},
        "blend_percents": {},
    }
    for color in COLORS:
        # Migrate the previous shared slider to each color on first load.
        value = blend_percents.get(color, settings.get("blend_percent", 100))
        normalized["blend_percents"][color] = value if type(value) is int and 0 <= value <= 100 else 100
    return normalized


def validate_slider_values(values, specs, settings_location):
    """Validate numeric controls and retain only their canonical settings keys."""
    normalized_values = {}
    for key, spec in specs.items():
        value = values.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{settings_location}.{key} must be numeric.")
        scaled = value * spec.scale
        if (
            not math.isfinite(scaled)
            or not spec.minimum <= scaled <= spec.maximum
            or not math.isclose(scaled, round(scaled), abs_tol=1e-8)
            or (round(scaled) - spec.minimum) % spec.step
        ):
            raise ValueError(f"{settings_location}.{key} is outside its slider range or step.")
        normalized_values[key] = value
    return normalized_values


def validate_group_settings(group_values, settings_location):
    """Validate one independently enabled color range and its contour filters."""
    if not isinstance(group_values, dict):
        raise ValueError(f"{settings_location} must be a settings object.")
    group_values = {"enabled": True, "color_space": "hsv", **LAB_DEFAULTS, **group_values}
    if not isinstance(group_values["enabled"], bool):
        raise ValueError(f"{settings_location}.enabled must be true or false.")
    color_space = group_values["color_space"]
    if not isinstance(color_space, str) or color_space not in COLOR_SPACES:
        raise ValueError(f"{settings_location}.color_space must be hsv, lab or hsv*lab.")
    normalized_values = validate_slider_values(group_values, GROUP_SPECS, settings_location)
    for lower, upper in (
        ("s_min", "s_max"), ("v_min", "v_max"), ("min_area", "max_area"),
        ("l_min", "l_max"), ("a_min", "a_max"), ("b_min", "b_max"),
    ):
        if normalized_values[lower] > normalized_values[upper]:
            raise ValueError(f"{settings_location}.{lower} must not exceed {upper}.")
    return {"enabled": group_values["enabled"], "color_space": color_space, **normalized_values}


def validate_settings(settings):
    """Migrate old calibrations and reject invalid files before changing controls."""
    if not isinstance(settings, dict) or settings.get("version") not in (1, 2):
        raise ValueError("Expected a settings object with version 1 or 2.")
    color_settings = settings.get("colors")
    if not isinstance(color_settings, dict):
        raise ValueError("Missing color settings.")
    colors = {}
    for color in COLORS:
        values = color_settings.get(color)
        if not isinstance(values, dict):
            raise ValueError(f"Missing {color} settings.")
        values = {"base_offset_percent": 50,
                  "tracking_disappear_time_ms": DEFAULT_TRACKING_DISAPPEAR_TIME_MS, **values}
        if settings["version"] == 1:
            # Retain old calibration as the first group and independent hidden copies.
            first_group_values = validate_group_settings(values, f"{color}.groups[0]")
            groups = [dict(first_group_values) for _group_index in range(MAX_GROUP_COUNT)]
            group_count = DEFAULT_GROUP_COUNT
        else:  # Version 2 saves every group slot, including temporarily hidden groups.
            group_count = values.get("group_count")
            if type(group_count) is not int or not DEFAULT_GROUP_COUNT <= group_count <= MAX_GROUP_COUNT:
                raise ValueError(f"{color}.group_count must be an integer from 1 to {MAX_GROUP_COUNT}.")
            saved_groups = values.get("groups")
            if not isinstance(saved_groups, list) or len(saved_groups) != MAX_GROUP_COUNT:
                raise ValueError(f"{color}.groups must contain {MAX_GROUP_COUNT} groups.")
            groups = [validate_group_settings(group_values, f"{color}.groups[{group_index}]")
                      for group_index, group_values in enumerate(saved_groups)]
        colors[color] = {
            "group_count": group_count, "groups": groups,
            **validate_slider_values(values, SHARED_SPECS, color),
        }
    # Shared mask cleanup, geometry and tracking use yellow's saved values for all colors.
    shared_values = {key: colors[COLORS[0]][key] for key in SHARED_SPECS}
    for values in colors.values():
        values.update(shared_values)
    # Older files also stored display preferences; only calibration belongs here.
    return {"version": 2, "colors": colors}


def load_settings(path):
    with pathlib.Path(path).open("r", encoding="utf-8") as settings_file:
        settings = json.load(settings_file)
    return validate_settings(settings)


def save_settings(path, settings):
    settings = validate_settings(settings)
    path = pathlib.Path(path)
    # Replacing a completed temporary file preserves the previous save on failure.
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        temporary_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def detect_group_pieces(frame, values, shared_values, *, region=None):
    """Clean and filter one group before its mask is combined with other groups."""
    color_space = values.get("color_space", "hsv")
    if color_space not in COLOR_SPACES:
        raise ValueError(f"Unknown color space: {color_space}")
    if color_space in ("hsv", "hsv*lab"):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_color_bounds = (values["h_min"], values["s_min"], values["v_min"])
        upper_color_bounds = (values["h_max"], values["s_max"], values["v_max"])
        if lower_color_bounds[0] <= upper_color_bounds[0]:
            mask = cv2.inRange(hsv, lower_color_bounds, upper_color_bounds)
        else:  # The hue interval wraps through red at the HSV boundary.
            low_red = cv2.inRange(hsv, (0, *lower_color_bounds[1:]), upper_color_bounds)
            high_red = cv2.inRange(hsv, lower_color_bounds, (179, *upper_color_bounds[1:]))
            mask = cv2.bitwise_or(low_red, high_red)
    if color_space in ("lab", "hsv*lab"):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lower_color_bounds = (values["l_min"], values["a_min"], values["b_min"])
        upper_color_bounds = (values["l_max"], values["a_max"], values["b_max"])
        lab_mask = cv2.inRange(lab, lower_color_bounds, upper_color_bounds)
        # Normalize the product so matching pixels stay 255 rather than overflowing.
        mask = cv2.multiply(mask, lab_mask, scale=1 / 255) if color_space == "hsv*lab" else lab_mask

    if region is not None:
        mask = cv2.bitwise_and(mask, region)
    for key, operation in (
        ("opening_radius", cv2.MORPH_OPEN), ("closing_radius", cv2.MORPH_CLOSE),
    ):
        radius = shared_values[key]
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            mask = cv2.morphologyEx(mask, operation, kernel)
    mask = cv2.medianBlur(mask, shared_values["blur_kernel"])
    if region is not None:
        mask = cv2.bitwise_and(mask, region)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    accepted_contours = []
    oversized_contours = []
    for contour in contours:
        contour_area_px2 = cv2.contourArea(contour)
        if contour_area_px2 > 0 and values['min_area'] <= contour_area_px2 <= values['max_area']:
            contour_perimeter_px = cv2.arcLength(contour, True)
            if contour_perimeter_px > 0:
                circularity = min(1.0, 4.0 * math.pi * contour_area_px2 / (contour_perimeter_px * contour_perimeter_px))
                if circularity >= values["min_circularity"]:
                    accepted_contours.append(contour)
        elif contour_area_px2 > values["max_area"]:
            oversized_contours.append(contour)
    return mask, accepted_contours, oversized_contours


def contours_share_piece(first_contour_data, second_contour_data):
    """Treat strong overlap as alternate masks of one piece, rather than neighbors."""
    first_x_px, first_y_px, first_width_px, first_height_px = first_contour_data["bounds_px"]
    second_x_px, second_y_px, second_width_px, second_height_px = second_contour_data["bounds_px"]
    left_px = max(first_x_px, second_x_px)
    top_px = max(first_y_px, second_y_px)
    right_px = min(first_x_px + first_width_px, second_x_px + second_width_px)
    bottom_px = min(first_y_px + first_height_px, second_y_px + second_height_px)
    share_piece = False
    if left_px < right_px and top_px < bottom_px:
        first_overlap_mask = first_contour_data["mask"][
            top_px - first_y_px:bottom_px - first_y_px, left_px - first_x_px:right_px - first_x_px]
        second_overlap_mask = second_contour_data["mask"][
            top_px - second_y_px:bottom_px - second_y_px, left_px - second_x_px:right_px - second_x_px]
        overlap_area_px2 = cv2.countNonZero(cv2.bitwise_and(first_overlap_mask, second_overlap_mask))
        smaller_area_px2 = min(first_contour_data["area_px2"], second_contour_data["area_px2"])
        share_piece = overlap_area_px2 >= smaller_area_px2 * 0.5
    return share_piece


def merge_overlapping_piece_contours(contours):
    """Union strongly overlapping accepted masks without joining touching neighbors."""
    contour_clusters = []
    for contour in contours:
        x_px, y_px, width_px, height_px = cv2.boundingRect(contour)
        contour_mask = numpy.zeros((height_px, width_px), dtype=numpy.uint8)
        cv2.drawContours(contour_mask, [contour], -1, 255, cv2.FILLED, offset=(-x_px, -y_px))
        contour_data = {"contour": contour, "bounds_px": (x_px, y_px, width_px, height_px),
                        "mask": contour_mask, "area_px2": cv2.countNonZero(contour_mask)}
        matching_cluster_indices = {
            cluster_index for cluster_index, contour_cluster in enumerate(contour_clusters)
            if any(contours_share_piece(contour_data, existing_contour_data)
                   for existing_contour_data in contour_cluster)
        }
        merged_cluster = [contour_data]
        for cluster_index in sorted(matching_cluster_indices):
            merged_cluster.extend(contour_clusters[cluster_index])
        contour_clusters = [contour_cluster for cluster_index, contour_cluster in enumerate(contour_clusters)
                            if cluster_index not in matching_cluster_indices]
        contour_clusters.append(merged_cluster)

    merged_contours = []
    for contour_cluster in contour_clusters:
        if len(contour_cluster) == 1:
            merged_contours.append(contour_cluster[0]["contour"])
        else:  # Alternate masks of the same piece contribute their complete silhouette.
            left_px = min(contour_data["bounds_px"][0] for contour_data in contour_cluster)
            top_px = min(contour_data["bounds_px"][1] for contour_data in contour_cluster)
            right_px = max(contour_data["bounds_px"][0] + contour_data["bounds_px"][2]
                           for contour_data in contour_cluster)
            bottom_px = max(contour_data["bounds_px"][1] + contour_data["bounds_px"][3]
                            for contour_data in contour_cluster)
            cluster_mask = numpy.zeros((bottom_px - top_px, right_px - left_px), dtype=numpy.uint8)
            for contour_data in contour_cluster:
                cv2.drawContours(cluster_mask, [contour_data["contour"]], -1, 255, cv2.FILLED,
                                 offset=(-left_px, -top_px))
            cluster_contours, _ = cv2.findContours(cluster_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                                                   offset=(left_px, top_px))
            merged_contours.extend(cluster_contours)
    return merged_contours


def detect_pieces(frame, values, *, region=None):
    """OR enabled group masks and return independently filtered, distinct contours."""
    active_groups = [group_values for group_values in values["groups"][:values["group_count"]]
                     if group_values["enabled"]]
    combined_mask = numpy.zeros(frame.shape[:2], dtype=numpy.uint8)
    accepted_contours = []
    oversized_contours = []
    for group_values in active_groups:
        group_mask, group_contours, group_oversized_contours = detect_group_pieces(
            frame, group_values, values, region=region)
        combined_mask = cv2.bitwise_or(combined_mask, group_mask)
        accepted_contours.extend(group_contours)
        oversized_contours.extend(group_oversized_contours)
    if len(active_groups) > 1:
        accepted_contours = merge_overlapping_piece_contours(accepted_contours)
        if oversized_contours:
            oversized_mask = numpy.zeros(frame.shape[:2], dtype=numpy.uint8)
            for contour in oversized_contours:
                cv2.drawContours(oversized_mask, [contour], -1, 255, cv2.FILLED)
            oversized_contours, _ = cv2.findContours(oversized_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return combined_mask, accepted_contours, oversized_contours


def find_covered_field_centers_px(mask, oversized_contours, field_centers_px):
    """Find each field center covered by an oversized contour and its actual mask."""
    covered_field_centers_px = []
    mask_height_px, mask_width_px = mask.shape
    if oversized_contours:
        for field_center_px in field_centers_px:
            if (helpers.is_finite_vector(field_center_px, 2)
                    and 0 <= field_center_px[0] < mask_width_px
                    and 0 <= field_center_px[1] < mask_height_px):
                field_x_px, field_y_px = (int(round(coordinate)) for coordinate in field_center_px)
                if (0 <= field_x_px < mask_width_px and 0 <= field_y_px < mask_height_px
                        and mask[field_y_px, field_x_px] != 0):
                    contour_point_px = tuple(float(coordinate) for coordinate in field_center_px)
                    if any(cv2.pointPolygonTest(contour, contour_point_px, False) >= 0
                           for contour in oversized_contours):
                        covered_field_centers_px.append(numpy.asarray(field_center_px, dtype=float).copy())
    return covered_field_centers_px


@dataclasses.dataclass(frozen=True)
class SymmetryAxis:
    start: tuple[int, int]
    end: tuple[int, int]


def fit_symmetry_axis(contour, values):
    """Search the silhouette in C++, preserving the calibrated settings."""
    result = cpp._piece_symmetry.fit_symmetry_axis(
        contour, values["axis_angle_step"], values["axis_offset_percent"],
        values["axis_profile_weight"], 0.0, 0.0,  # Overlap and confidence rejection are disabled.
        exact_nearest=_EXACT_NEAREST,
    )
    return SymmetryAxis(*result) if result is not None else None


def fit_symmetry_rectangle(contour, axis):
    """Enclose the contour with a rectangle centered on its fitted mirror line."""
    return cpp._piece_symmetry.fit_symmetry_rectangle(contour, axis.start, axis.end)


@dataclasses.dataclass(frozen=True)
class RectangleMeasurement:
    width: float
    height: float
    divider: numpy.ndarray
    base_edge: numpy.ndarray | None


def measure_rectangle(rectangle, contour, mask):
    """Split along the longer side and compare this piece's actual white mask pixels."""
    corners = numpy.asarray(rectangle, dtype=numpy.float64)
    first_length = numpy.linalg.norm(corners[1] - corners[0])
    second_length = numpy.linalg.norm(corners[3] - corners[0])
    # Height must follow the mirror axis; never silently rotate the base split.
    if not second_length > first_length + 1e-06:
        height, width = float(first_length), float(second_length)
        if not width <= 0 and (not height <= 0):
            direction = (corners[1] - corners[0]) / height
            divider = numpy.array([(corners[0] + corners[1]) / 2,
                                (corners[3] + corners[2]) / 2])

            # Isolate the contour so neighbouring blobs cannot contribute to its base vote.
            x, y, w, h = cv2.boundingRect(contour)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(mask.shape[1], x + w), min(mask.shape[0], y + h)
            first_area = second_area = 0.0
            if x1 > x0 and y1 > y0:
                region = numpy.zeros((y1 - y0, x1 - x0), numpy.uint8)
                cv2.fillPoly(region, [contour - (x0, y0)], 255)
                ys, xs = numpy.nonzero(cv2.bitwise_and(mask[y0:y1, x0:x1], region))
                points = numpy.column_stack((xs + x0, ys + y0))
                distance = (points - corners[0]) @ direction - height / 2
                # Pixels whose centers lie exactly on the split contribute equally to both halves.
                on_split = numpy.count_nonzero(numpy.abs(distance) <= 1e-6)
                first_area = float(numpy.count_nonzero(distance < -1e-6) + on_split / 2)
                second_area = float(numpy.count_nonzero(distance > 1e-6) + on_split / 2)

            base_edge = None
            if first_area > second_area:
                base_edge = corners[[0, 3]]
            elif second_area > first_area:
                base_edge = corners[[1, 2]]
            return RectangleMeasurement(width, height, divider, base_edge)
        else:  # The measured rectangle has no usable width or height.
            return None
    else:  # The rectangle height does not follow the mirror axis.
        return None


def estimate_base_center(axis, measurement, offset_percent):
    """Interpolate on the mirror line using the rectangle's height/width ratio."""
    start, end = numpy.asarray(axis.start, dtype=float), numpy.asarray(axis.end, dtype=float)
    center = (start + end) / 2
    ratio = measurement.height / measurement.width
    blend = float(numpy.clip((ratio - 1.05) / (1.75 - 1.05), 0, 1))
    t = blend * offset_percent / 100.0
    if t == 0:
        return center
    else:  # The base-center offset needs a reliable base direction.
        if measurement.base_edge is not None:
            # Use the endpoint towards the heavier half, keeping the point on the mirror line.
            base_midpoint = measurement.base_edge.mean(axis=0)
            towards_base = float((base_midpoint - center) @ (end - start))
            if not abs(towards_base) <= 1e-06:
                base = end if towards_base > 0 else start
                return center + t * (base - center)
            else:  # The base direction is too close to the axis midpoint.
                return None
        else:  # The heavier rectangle edge could not be determined.
            return None


def draw_rectangle_measurements(image, rectangle, measurement, *,
                                show_midpoint=True, show_base_edge=True, show_labels=True):
    if show_midpoint:
        divider = measurement.divider.round().astype(numpy.int32)
        cv2.line(image, tuple(divider[0]), tuple(divider[1]), (180, 180, 180), 1, cv2.LINE_AA)
    if show_base_edge and measurement.base_edge is not None:
        edge = measurement.base_edge.round().astype(numpy.int32)
        cv2.line(image, tuple(edge[0]), tuple(edge[1]), (255, 0, 255), 1, cv2.LINE_AA)
    if show_labels:
        label = (f"W:{measurement.width:.0f} H:{measurement.height:.0f} "
                 f"ratio:{measurement.height / measurement.width:.2f}")
        if measurement.base_edge is None:
            label += " tie"
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.4
        (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
        x = max(0, min(round(float(rectangle[:, 0].min())), image.shape[1] - text_width - 1))
        y = max(text_height + 1, min(round(float(rectangle[:, 1].min())) - 6,
                                    image.shape[0] - baseline - 1))
        cv2.putText(image, label, (x, y), font, scale, (0, 0, 0), 1, cv2.LINE_AA)


@dataclasses.dataclass(frozen=True)
class DetectedContour:
    color: str
    contour: numpy.ndarray
    axis: SymmetryAxis | None
    rectangle: numpy.ndarray | None
    measurement: RectangleMeasurement | None
    center: numpy.ndarray | None


def detection_preview(frame, colors, *, region=None, display_elements=None,
                      enabled_colors=None, blend_percents=None, field_centers_px=()):
    """Check enabled colors and draw diagnostics and detected base centers."""
    display = normalize_display_settings({"display_elements": display_elements})["display_elements"]
    enabled_colors = enabled_colors if enabled_colors is not None else {}
    blend_percents = blend_percents if blend_percents is not None else {}
    active_colors = {color: values for color, values in colors.items() if enabled_colors.get(color, True)}
    combined_mask = numpy.zeros(frame.shape[:2], dtype=numpy.float32)
    background_alpha = 0.0
    detections = []
    diagnostic_contours = []
    axis_count = 0
    for color, values in active_colors.items():
        mask, contours, oversized_contours = detect_pieces(frame, values, region=region)
        diagnostic_contours.extend(contours)
        diagnostic_contours.extend(oversized_contours)
        alpha = blend_percents.get(color, 100) / 100.0
        # A weighted union keeps mask visibility independent of color iteration order.
        numpy.maximum(combined_mask, mask * alpha, out=combined_mask)
        background_alpha = max(background_alpha, alpha)
        for contour in contours:
            rectangle = rectangle_measurements = center = None
            axis = fit_symmetry_axis(contour, values)
            if axis is not None:
                axis_count += 1
                rectangle = fit_symmetry_rectangle(contour, axis)
                if rectangle is not None:
                    rectangle_measurements = measure_rectangle(rectangle, contour, mask)
                    if rectangle_measurements is not None:
                        center = estimate_base_center(axis, rectangle_measurements, values["base_offset_percent"])
            else:  # No reliable symmetry axis exists; use the area centroid.
                # Use the shape's area centroid when no reliable symmetry axis exists.
                contour_moments = cv2.moments(contour)
                if contour_moments["m00"] > 0:
                    center = numpy.array([contour_moments["m10"], contour_moments["m01"]]) / contour_moments["m00"]
            detections.append(DetectedContour(color, contour, axis, rectangle, rectangle_measurements, center))
        detected_piece_contours = [detection.contour for detection in detections
                                   if detection.color == color and detection.center is not None]
        for field_center_px in find_covered_field_centers_px(mask, oversized_contours, field_centers_px):
            # Another group may already detect this field as a normal piece.
            field_has_detected_piece = any(
                cv2.pointPolygonTest(contour, tuple(float(coordinate) for coordinate in field_center_px), False) >= 0
                for contour in detected_piece_contours
            )
            if not field_has_detected_piece:
                # Keep selection local to this field rather than the entire oversized silhouette.
                field_contour_px = numpy.asarray([[field_center_px]], dtype=numpy.float32)
                detections.append(DetectedContour(color, field_contour_px, None, None, None, field_center_px))

    annotated_frame = frame.copy()
    if active_colors:
        annotated_frame = cv2.addWeighted(frame, 1.0 - background_alpha,
                                 cv2.cvtColor(combined_mask, cv2.COLOR_GRAY2BGR), 1, 0, dtype=cv2.CV_8U)
    if display["contours"]:
        cv2.drawContours(annotated_frame, diagnostic_contours, -1, (0, 255, 0), 1)
    for detection in detections:
        if detection.rectangle is not None:
            if detection.measurement is not None:
                draw_rectangle_measurements(
                    annotated_frame, detection.rectangle, detection.measurement, show_midpoint=display["midpoints"],
                    show_base_edge=display["base_edges"], show_labels=display["labels"])
            if display["bounds"]:
                corners = detection.rectangle.round().astype(numpy.int32)
                cv2.polylines(annotated_frame, [corners], True, (0, 255, 255), 1, cv2.LINE_AA)
        if display["axes"] and detection.axis is not None:
            cv2.line(annotated_frame, detection.axis.start, detection.axis.end, (255, 255, 0), 1, cv2.LINE_AA)
    pieces = []
    for detection in detections:
        if detection.center is not None:
            if display["detected_base_centers"]:
                point = tuple(int(round(coordinate)) for coordinate in detection.center)
                cv2.circle(annotated_frame, point, 6, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(annotated_frame, point, 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(annotated_frame, point, 2, COLOR_BGR[detection.color], -1, cv2.LINE_AA)
            pieces.append((detection.color, detection.contour, detection.center))
    return annotated_frame, pieces, len(diagnostic_contours), axis_count


class SliderRow(QtWidgets.QWidget):
    changed = QtCore.pyqtSignal()

    def __init__(self, spec, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(spec.minimum, spec.maximum)
        self.slider.setSingleStep(spec.step)
        self.slider.setPageStep(spec.step * 5)
        self.number = QtWidgets.QLabel()
        self.number.setMinimumWidth(35)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        label = QtWidgets.QLabel(spec.label)
        label.setMinimumWidth(220)
        for widget in (self, label, self.slider, self.number):
            widget.setToolTip(spec.tooltip)
        layout.addWidget(label)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.number)
        self.slider.valueChanged.connect(self._changed)

    def _changed(self, value):
        # Mouse dragging can land between the odd blur kernel sizes.
        value = self.spec.minimum + round(
            (value - self.spec.minimum) / self.spec.step
        ) * self.spec.step
        self.slider.blockSignals(True)
        self.slider.setValue(value)
        self.slider.blockSignals(False)
        self.number.setText(f"{self.value():g}")
        self.changed.emit()

    def value(self):
        value = self.slider.value()
        return value / self.spec.scale if self.spec.scale != 1 else value

    def set_value(self, value):
        self.slider.setValue(round(value * self.spec.scale))
        self.number.setText(f"{self.value():g}")


class BlendSlider(QtWidgets.QSlider):
    """Allow dragging anywhere on the bar, including when the handle is at 100%."""

    def __init__(self):
        super().__init__(QtCore.Qt.Horizontal)
        self.setRange(0, 100)
        self.setToolTip(
            "This color's mask visibility: 0% hidden, 100% white.\n"
            "Set all enabled colors to 0% for the original image.\n"
            "Detection and selected overlays are unchanged."
        )

    def _move_to(self, event):
        percent = round(100 * event.pos().x() / max(1, self.width() - 1))
        self.setValue(max(0, min(100, percent)))
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.setSliderDown(True)
            self._move_to(event)
        else:  # Forward other mouse buttons to the standard slider.
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self._move_to(event)
        else:  # No left-button drag is active; use the standard slider.
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self.isSliderDown():
            self._move_to(event)
            self.setSliderDown(False)
        else:  # Forward other button releases to the standard slider.
            super().mouseReleaseEvent(event)


class ColorMaskGroupControls(QtWidgets.QGroupBox):
    settings_changed = QtCore.pyqtSignal()

    def __init__(self, group_index, parent=None):
        super().__init__(f"Group {group_index + 1}", parent)
        self.setCheckable(True)
        self.setChecked(True)
        self.parameter_rows = {}
        self.color_range_groups = {}
        layout = QtWidgets.QVBoxLayout(self)
        self.copy_from_button = QtWidgets.QPushButton("Copy from…")
        self.copy_from_button.setToolTip("Copy color space, HSV/Lab ranges and contour filters from another current group.")
        self.copy_from_menu = QtWidgets.QMenu(self.copy_from_button)
        self.copy_from_button.setMenu(self.copy_from_menu)
        copy_controls = QtWidgets.QHBoxLayout()
        copy_controls.addWidget(self.copy_from_button)
        copy_controls.addStretch()
        layout.addLayout(copy_controls)
        color_space_layout = QtWidgets.QHBoxLayout()
        color_space_layout.addWidget(QtWidgets.QLabel("Color space"))
        self.color_space_combo = QtWidgets.QComboBox()
        for color_space, label in COLOR_SPACES.items():
            self.color_space_combo.addItem(label, color_space)
        color_space_layout.addWidget(self.color_space_combo, 1)
        layout.addLayout(color_space_layout)
        for color_space, (title, specs) in COLOR_RANGE_GROUPS.items():
            range_group = self.create_parameter_group(title, specs)
            self.color_range_groups[color_space] = range_group
            layout.addWidget(range_group)
        for title, specs in COLOR_SLIDER_GROUPS:
            layout.addWidget(self.create_parameter_group(title, specs))
        self.color_space_combo.currentIndexChanged.connect(self.color_space_changed)
        self.toggled.connect(lambda _checked: self.settings_changed.emit())
        self.update_color_range_visibility()

    def create_parameter_group(self, title, specs):
        parameter_group = QtWidgets.QGroupBox(title)
        layout = QtWidgets.QVBoxLayout(parameter_group)
        for spec in specs:
            parameter_row = SliderRow(spec)
            parameter_row.changed.connect(lambda key=spec.key: self.parameter_changed(key))
            self.parameter_rows[spec.key] = parameter_row
            layout.addWidget(parameter_row)
        return parameter_group

    def update_color_range_visibility(self):
        color_space = self.color_space_combo.currentData()
        for range_color_space, range_group in self.color_range_groups.items():
            range_group.setVisible(color_space in (range_color_space, "hsv*lab"))

    def color_space_changed(self):
        self.update_color_range_visibility()
        self.settings_changed.emit()

    def parameter_changed(self, parameter_key):
        pairs = (("s_min", "s_max"), ("v_min", "v_max"), ("min_area", "max_area"),
                 ("l_min", "l_max"), ("a_min", "a_max"), ("b_min", "b_max"))
        for lower_key, upper_key in pairs:
            if parameter_key in (lower_key, upper_key) and self.parameter_rows[lower_key].value() > self.parameter_rows[upper_key].value():
                other_key = upper_key if parameter_key == lower_key else lower_key
                self.parameter_rows[other_key].set_value(self.parameter_rows[parameter_key].value())
        self.settings_changed.emit()

    def settings(self):
        return {"enabled": self.isChecked(), "color_space": self.color_space_combo.currentData(),
                **{key: row.value() for key, row in self.parameter_rows.items()}}


    def apply_settings(self, settings):
        signals_were_blocked = self.blockSignals(True)
        self.setChecked(settings["enabled"])
        self.color_space_combo.blockSignals(True)
        self.color_space_combo.setCurrentIndex(self.color_space_combo.findData(settings["color_space"]))
        self.color_space_combo.blockSignals(False)
        for key, row in self.parameter_rows.items():
            row.blockSignals(True)
            row.set_value(settings[key])
            row.blockSignals(False)
        self.update_color_range_visibility()
        self.blockSignals(signals_were_blocked)


class ControlsDialog(QtWidgets.QWidget):
    settings_changed = QtCore.pyqtSignal()
    save_requested = QtCore.pyqtSignal()
    reload_requested = QtCore.pyqtSignal()

    def __init__(self, settings, settings_path, *, parent=None, display_settings=None):
        super().__init__(parent)
        self.shared_rows = {}
        self.enabled_checkboxes = {}
        self.mask_blends = {}
        self.mask_blend_values = {}
        self.mask_group_controls_by_color = {}
        self.group_count_inputs_by_color = {}
        layout = QtWidgets.QVBoxLayout(self)
        instructions = QtWidgets.QLabel(
            "Per-color Mask: 0% hides its mask, 100% shows it white; overlays stay visible.\n"
            "Set all enabled masks to 0% to show the original image.\n"
            "Enabled: detect this color and display its selected overlays.\n"
            "Green: contours | Cyan: mirror axis | Yellow: bounds\n"
            "Magenta edge: heavier half (base) | Grey line: height midpoint\n"
            "White dot: detected base center | Larger colored ring: tracked base center\n"
            "Enable 1–4 mask groups per color; enabled groups are combined with OR.\n"
            "Color ranges and contour filters are independent for each group.\n"
            "Mask cleanup, mirror axis, base center and tracking settings apply to all four colors."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        display_group = QtWidgets.QGroupBox("Piece display")
        self.display_layout = QtWidgets.QVBoxLayout(display_group)
        checkboxes = QtWidgets.QGridLayout()
        self.display_checkboxes = {}
        for index, (key, label) in enumerate(DISPLAY_ELEMENTS):
            checkbox = QtWidgets.QCheckBox(label)
            checkbox.toggled.connect(lambda _checked: self.settings_changed.emit())
            self.display_checkboxes[key] = checkbox
            checkboxes.addWidget(checkbox, index // 2, index % 2)
        self.display_layout.addLayout(checkboxes)
        self.display_layout.addStretch()
        settings_tabs = QtWidgets.QTabWidget()
        layout.addWidget(settings_tabs, 1)
        self.tabs = QtWidgets.QTabWidget()
        settings_tabs.addTab(self.tabs, "Colors")
        for color in COLORS:
            tab = QtWidgets.QWidget()
            tab_layout = QtWidgets.QVBoxLayout(tab)
            checkbox = QtWidgets.QCheckBox("enabled")
            checkbox.toggled.connect(lambda _checked: self.settings_changed.emit())
            self.enabled_checkboxes[color] = checkbox
            tab_layout.addWidget(checkbox)
            blend_controls = QtWidgets.QHBoxLayout()
            blend_controls.addWidget(QtWidgets.QLabel("Mask"))
            slider = BlendSlider()
            self.mask_blends[color] = slider
            blend_controls.addWidget(slider, 1)
            value_label = QtWidgets.QLabel()
            self.mask_blend_values[color] = value_label
            blend_controls.addWidget(value_label)
            slider.valueChanged.connect(lambda percent, c=color: self._mask_blend_changed(c, percent))
            tab_layout.addLayout(blend_controls)
            group_count_layout = QtWidgets.QHBoxLayout()
            group_count_layout.addWidget(QtWidgets.QLabel("Mask groups"))
            group_count_input = QtWidgets.QSpinBox()
            group_count_input.setRange(1, MAX_GROUP_COUNT)
            group_count_input.setValue(DEFAULT_GROUP_COUNT)
            group_count_input.setToolTip("Number of mask groups. Hidden groups keep their settings.")
            self.group_count_inputs_by_color[color] = group_count_input
            group_count_layout.addWidget(group_count_input)
            group_count_layout.addStretch()
            tab_layout.addLayout(group_count_layout)
            self.mask_group_controls_by_color[color] = []
            for group_index in range(MAX_GROUP_COUNT):
                mask_group_controls = ColorMaskGroupControls(group_index)
                mask_group_controls.settings_changed.connect(self.settings_changed.emit)
                mask_group_controls.copy_from_menu.aboutToShow.connect(
                    lambda selected_color=color, selected_group_index=group_index:
                    self.populate_group_copy_menu(selected_color, selected_group_index))
                self.mask_group_controls_by_color[color].append(mask_group_controls)
                tab_layout.addWidget(mask_group_controls)
            group_count_input.valueChanged.connect(lambda _count, c=color: self._group_count_changed(c))
            tab_layout.addStretch()
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(tab)
            self.tabs.addTab(scroll, color.title())
        self.tabs.currentChanged.connect(lambda _: self.settings_changed.emit())

        shared_controls = QtWidgets.QGroupBox("All piece colors")
        shared_layout = QtWidgets.QVBoxLayout(shared_controls)
        for title, specs in SHARED_SLIDER_GROUPS:
            shared_layout.addWidget(self.create_shared_slider_group(title, specs))
        shared_layout.addStretch()
        shared_scroll = QtWidgets.QScrollArea()
        shared_scroll.setWidgetResizable(True)
        shared_scroll.setWidget(shared_controls)
        settings_tabs.addTab(shared_scroll, "All piece colors")
        settings_tabs.addTab(display_group, "Display")

        buttons = QtWidgets.QHBoxLayout()
        for label, signal in (("Save (S)", self.save_requested), ("Reload (R)", self.reload_requested)):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(lambda _checked=False, signal=signal: signal.emit())
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        path_label = QtWidgets.QLabel(f"Settings: {settings_path}")
        path_label.setWordWrap(True)
        path_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(path_label)
        self.apply_settings(settings)
        self.apply_display_settings(display_settings or {})

    def populate_group_copy_menu(self, destination_color, destination_group_index):
        copy_menu = self.mask_group_controls_by_color[destination_color][destination_group_index].copy_from_menu
        copy_menu.clear()
        for source_color in COLORS:
            for source_group_index in range(self.group_count_inputs_by_color[source_color].value()):
                if (source_color, source_group_index) != (destination_color, destination_group_index):
                    copy_action = copy_menu.addAction(f"{source_color.title()} / Group {source_group_index + 1}")
                    copy_action.triggered.connect(
                        lambda _checked=False, selected_color=source_color, selected_group_index=source_group_index:
                        self.copy_group_settings(destination_color, destination_group_index,
                                                 selected_color, selected_group_index))

    def copy_group_settings(self, destination_color, destination_group_index, source_color, source_group_index):
        source_group = self.mask_group_controls_by_color[source_color][source_group_index]
        destination_group = self.mask_group_controls_by_color[destination_color][destination_group_index]
        copied_settings = source_group.settings()
        copied_settings["enabled"] = destination_group.isChecked()
        destination_group.apply_settings(copied_settings)
        self.status.setText(
            f"Copied {source_color.title()} Group {source_group_index + 1} to "
            f"{destination_color.title()} Group {destination_group_index + 1}. Use Save to keep these settings.")
        self.settings_changed.emit()

    def create_shared_slider_group(self, title, specs):
        box = QtWidgets.QGroupBox(title)
        group_layout = QtWidgets.QVBoxLayout(box)
        for spec in specs:
            slider_row = SliderRow(spec)
            slider_row.changed.connect(self.settings_changed.emit)
            self.shared_rows[spec.key] = slider_row
            group_layout.addWidget(slider_row)
        return box

    def _group_count_changed(self, color):
        group_count = self.group_count_inputs_by_color[color].value()
        for group_index, group_controls in enumerate(self.mask_group_controls_by_color[color]):
            group_controls.setVisible(group_index < group_count)
        self.settings_changed.emit()

    def _mask_blend_changed(self, color, percent):
        self.mask_blend_values[color].setText(f"{percent}%")
        self.settings_changed.emit()

    def settings(self):
        return {
            "version": 2,
            "colors": {
                color: {"group_count": self.group_count_inputs_by_color[color].value(),
                        "groups": [group.settings() for group in self.mask_group_controls_by_color[color]],
                        **{key: row.value() for key, row in self.shared_rows.items()}}
                for color in COLORS
            },
        }

    def display_settings(self):
        return {
            "active_color": COLORS[self.tabs.currentIndex()],
            "enabled_colors": {color: checkbox.isChecked()
                               for color, checkbox in self.enabled_checkboxes.items()},
            "blend_percents": {color: slider.value() for color, slider in self.mask_blends.items()},
            "display_elements": {key: checkbox.isChecked()
                                 for key, checkbox in self.display_checkboxes.items()},
        }

    def apply_display_settings(self, settings):
        settings = normalize_display_settings(settings)
        for key, checkbox in self.display_checkboxes.items():
            checkbox.blockSignals(True)
            checkbox.setChecked(settings["display_elements"][key])
            checkbox.blockSignals(False)
        self.tabs.setCurrentIndex(COLORS.index(settings["active_color"]))
        for color, checkbox in self.enabled_checkboxes.items():
            checkbox.blockSignals(True)
            checkbox.setChecked(settings["enabled_colors"][color])
            checkbox.blockSignals(False)
        for color, slider in self.mask_blends.items():
            percent = settings["blend_percents"][color]
            slider.blockSignals(True)
            slider.setValue(percent)
            slider.blockSignals(False)
            self.mask_blend_values[color].setText(f"{percent}%")
        self.settings_changed.emit()

    def apply_settings(self, settings):
        settings = validate_settings(settings)
        # Do not let intermediate slider signals enforce old bounds during reload.
        signals_were_blocked = self.blockSignals(True)
        for color in COLORS:
            color_settings = settings["colors"][color]
            group_count_input = self.group_count_inputs_by_color[color]
            group_count_input.blockSignals(True)
            group_count_input.setValue(color_settings["group_count"])
            group_count_input.blockSignals(False)
            for group_controls, group_settings in zip(self.mask_group_controls_by_color[color], color_settings["groups"]):
                group_controls.apply_settings(group_settings)
            self._group_count_changed(color)
        for key, row in self.shared_rows.items():
            row.blockSignals(True)
            row.set_value(settings["colors"][COLORS[0]][key])
            row.blockSignals(False)
        self.blockSignals(signals_were_blocked)
        self.settings_changed.emit()
