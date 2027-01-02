"""Piece detection and calibration data for the game."""

import copy
import json
import math
import dataclasses
import pathlib
import sys

import cv2
import numpy

import helpers
from helpers import has_value

try:
    import cpp._piece_symmetry
except ImportError as error:
    raise ImportError(
        "Build the native symmetry helper from the workspace root: "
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


SETTINGS_FILE = pathlib.Path(__file__).resolve().parents[1] / "config" / "pieces_colors.json"
DEFAULT_TRACKING_DISAPPEAR_TIME_MS = 250
DEFAULT_NEARBY_PIECE_DISTANCE = 0.005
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


MEASUREMENT_LABELS_BY_NAME = {"aruco_mean_red": "ArUco red (R)",
                              "aruco_mean_green": "ArUco green (G)",
                              "aruco_mean_blue": "ArUco blue (B)"}


@dataclasses.dataclass(frozen=True)
class ParameterConnection:
    measurement_name: str
    piece_color: str | None
    parameter_name: str
    interpolation_range: tuple[float, float, float, float]
    connection_enabled: bool = True

    def __post_init__(self):
        if not isinstance(self.connection_enabled, bool):
            raise ValueError("connection_enabled must be true or false.")
        if self.measurement_name not in MEASUREMENT_LABELS_BY_NAME:
            raise ValueError(f"Unsupported measurement_name: {self.measurement_name!r}.")
        if has_value(self.piece_color) and (not isinstance(self.piece_color, str) or not self.piece_color.strip()):
            raise ValueError("piece_color must be a nonempty string or null for a shared parameter.")
        if not isinstance(self.parameter_name, str) or not self.parameter_name.strip():
            raise ValueError("parameter_name must be a nonempty string.")
        if not isinstance(self.interpolation_range, tuple) or len(self.interpolation_range) != 4:
            raise ValueError("interpolation_range must be a tuple of four finite numbers.")
        for endpoint_index, endpoint in enumerate(self.interpolation_range):
            if isinstance(endpoint, bool) or not isinstance(endpoint, (int, float)):
                raise ValueError(f"interpolation_range[{endpoint_index}] must be a finite number.")
            try:
                endpoint_is_finite = math.isfinite(endpoint)
            except OverflowError:
                endpoint_is_finite = False
            if not endpoint_is_finite:
                raise ValueError(f"interpolation_range[{endpoint_index}] must be a finite number.")
        if self.interpolation_range[0] >= self.interpolation_range[1]:
            raise ValueError("interpolation_range input lower bound must be less than its upper bound.")

    @classmethod
    def from_settings(cls, settings):
        if not isinstance(settings, dict):
            raise ValueError("A parameter connection must be a settings object.")
        expected_fields = {"measurement_name", "piece_color", "parameter_name", "interpolation_range"}
        missing_fields = expected_fields - settings.keys()
        if missing_fields:
            raise ValueError("Missing parameter connection fields: " + ", ".join(sorted(missing_fields)) + ".")
        unexpected_fields = settings.keys() - (expected_fields | {"connection_enabled"})
        if unexpected_fields:
            raise ValueError("Unexpected parameter connection fields: "
                             + ", ".join(sorted(str(field_name) for field_name in unexpected_fields)) + ".")
        interpolation_range = settings["interpolation_range"]
        if not isinstance(interpolation_range, (list, tuple)):
            raise ValueError("interpolation_range must contain four finite numbers.")
        return cls(measurement_name=settings["measurement_name"], piece_color=settings["piece_color"],
                   parameter_name=settings["parameter_name"], interpolation_range=tuple(interpolation_range),
                   connection_enabled=settings.get("connection_enabled", True))

    def settings(self):
        return {"measurement_name": self.measurement_name, "piece_color": self.piece_color,
                "parameter_name": self.parameter_name, "interpolation_range": list(self.interpolation_range),
                "connection_enabled": self.connection_enabled}

    def evaluate(self, measurement_value: float | None) -> float | None:
        if self.connection_enabled and has_value(measurement_value) and math.isfinite(measurement_value):
            input_lower, input_upper, output_lower, output_upper = self.interpolation_range
            interpolation_fraction = min(1.0, max(0.0, (measurement_value - input_lower) / (input_upper - input_lower)))
            parameter_value = float(output_lower + interpolation_fraction * (output_upper - output_lower))
        else:  # Manual mode or unavailable measurements leave the calibrated parameter unchanged.
            parameter_value = None
        return parameter_value


@dataclasses.dataclass(frozen=True)
class ParameterSpec:
    key: str
    label: str
    minimum: int
    maximum: int
    scale: int = 1
    step: int = 1
    tooltip: str = ""


COLOR_SPACES = {"hsv": "HSV", "lab": "Lab", "hsv*lab": "HSV*LAB"}
COLOR_RANGE_SECTIONS = {
    "hsv": ("HSV range (H min > H max wraps around red)", (
        ParameterSpec("h_min", "H min", 0, 179),
        ParameterSpec("h_max", "H max", 0, 179),
        ParameterSpec("s_min", "S min", 0, 255),
        ParameterSpec("s_max", "S max", 0, 255),
        ParameterSpec("v_min", "V min", 0, 255),
        ParameterSpec("v_max", "V max", 0, 255),
    )),
    "lab": ("Lab range (8-bit channels: 0–255)", (
        ParameterSpec("l_min", "L min", 0, 255),
        ParameterSpec("l_max", "L max", 0, 255),
        ParameterSpec("a_min", "a(g->r) min", 0, 255),
        ParameterSpec("a_max", "a(g->r) max", 0, 255),
        ParameterSpec("b_min", "b(b-y) min", 0, 255),
        ParameterSpec("b_max", "b(b-y) max", 0, 255),
    )),
}
LAB_DEFAULTS = {"l_min": 0, "l_max": 255, "a_min": 0, "a_max": 255, "b_min": 0, "b_max": 255}
SHARED_PARAMETER_SECTIONS = (
    ("Contour filters", (
        ParameterSpec("min_area", "Minimum area (px squared)", 0, 20000, tooltip=(
            "Smallest accepted contour area, measured in full-resolution square pixels.\n"
            "Increase to reject small specks and noise."
        )),
        ParameterSpec("max_area", "Maximum area (px squared)", 1, 20000, tooltip=(
            "Largest accepted contour area, measured in full-resolution square pixels.\n"
            "Decrease to reject large background regions or merged pieces."
        )),
        ParameterSpec("min_circularity", "Minimum circularity", 0, 100, scale=100, tooltip=(
            "Roundness: 4 * pi * area / perimeter squared.\n"
            "1 is a perfect circle; irregular or elongated shapes have lower values.\n"
            "Increase to require rounder shapes; lower for pieces viewed from the side.\n"
            "Set to 0 to disable this filter."
        )),
    )),
    ("Mask cleanup (radius 0 disables opening/closing)", (
        ParameterSpec("opening_radius", "Opening radius (px)", 0, 10),
        ParameterSpec("closing_radius", "Closing radius (px)", 0, 10),
        ParameterSpec("blur_kernel", "Median blur kernel (px)", 1, 31, step=2),
    )),
    ("Mirror axis", (
        ParameterSpec("axis_angle_step", "Angle search step (degrees)", 1, 15, tooltip=(
            "Search possible mirror-line directions at this spacing, then refine the best to 1 degree.\n"
            "Lower values search more thoroughly but take longer."
        )),
        ParameterSpec("axis_offset_percent", "Maximum axis offset (%)", 0, 20, tooltip=(
            "How far the mirror line may move sideways from the silhouette centroid,\n"
            "as a percentage of the piece's longest bounding-box dimension.\n"
            "Allows for segmentation noise or missing pixels on one side."
        )),
        ParameterSpec("axis_profile_weight", "Pawn profile influence", 0, 100, scale=100, tooltip=(
            "Prefer a width profile with a broad base, a narrower neck, and a rounded head.\n"
            "Helps distinguish competing mirror axes. Set to 0 to use symmetry alone."
        )),
    )),
    ("Base center", (
        ParameterSpec("base_offset_percent", "Base center position (%)", 0, 100, tooltip=(
            "Position along the symmetry line towards the base-side endpoint.\n"
            "0% = midpoint; 50% = halfway to the base; 100% = base-side endpoint.\n"
            "The percentage applies directly, regardless of the height/width ratio.\n"
            "If the base side is ambiguous, use the midpoint. Default: 50%."
        )),
    )),
    ("Base center tracking", (
        ParameterSpec("tracking_disappear_time_ms", "Disappear time (ms)", 0, 2000, step=10, tooltip=(
            "Keep a tracked piece at its last detected base center for this long after it disappears.\n"
            "The game continues to receive that tracked position during this interval.\n"
            "Set to 0 to remove missing pieces immediately. Default: 250 ms."
        )),
    )),
    ("Nearby piece filtering", (
        ParameterSpec("nearby_piece_distance", "Nearby piece threshold (m)", 0, 50, scale=1000, tooltip=(
            "Different-color base centers closer than this distance are considered duplicate detections\n"
            "only when at least one color has more than four pieces.\n"
            "Uses world XY distance in metres, not image pixels.\n"
            "Set to 0 to disable nearby piece filtering. Default: 0.005 m (5 mm)."
        )),
    )),
)
COLOR_RANGE_SPECS = {spec.key: spec for _, section in COLOR_RANGE_SECTIONS.values() for spec in section}
SHARED_SPECS = {spec.key: spec for _, group in SHARED_PARAMETER_SECTIONS for spec in group}
COLOR_PARAMETER_PAIRS = (("s_min", "s_max"), ("v_min", "v_max"),
                         ("l_min", "l_max"), ("a_min", "a_max"), ("b_min", "b_max"))
SHARED_PARAMETER_PAIRS = (("min_area", "max_area"),)


def default_settings():
    settings = {
        "version": 7,
        "shared": {
            "min_area": 75, "max_area": 3000, "min_circularity": 0,
            "opening_radius": 1, "closing_radius": 1, "blur_kernel": 5,
            "axis_angle_step": 5, "axis_offset_percent": 8, "axis_profile_weight": 0.25,
            "base_offset_percent": 50,
            "tracking_disappear_time_ms": DEFAULT_TRACKING_DISAPPEAR_TIME_MS,
            "nearby_piece_distance": DEFAULT_NEARBY_PIECE_DISTANCE,
        },
        "colors": {},
        "overrides": [],
    }
    hsv_ranges = {
        "yellow": (20, 40, 80, 255, 70, 255),
        "blue": (95, 130, 70, 255, 50, 255),
        "green": (45, 85, 70, 255, 50, 255),
        "red": (170, 10, 100, 255, 70, 255),
    }
    for color, bounds in hsv_ranges.items():
        color_values = dict(
            zip(("h_min", "h_max", "s_min", "s_max", "v_min", "v_max"), bounds)
        )
        color_values.update(color_space="hsv", **LAB_DEFAULTS)
        settings["colors"][color] = color_values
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


def validate_parameter_values(values, specs, settings_location):
    """Validate parameter limits and retain only their canonical settings keys."""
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
            raise ValueError(f"{settings_location}.{key} is outside its parameter range or step.")
        normalized_values[key] = value
    return normalized_values


def validate_color_settings(color_values, settings_location):
    """Validate one color's HSV and Lab ranges."""
    if not isinstance(color_values, dict):
        raise ValueError(f"{settings_location} must be a settings object.")
    color_space = color_values.get("color_space")
    if not isinstance(color_space, str) or color_space not in COLOR_SPACES:
        raise ValueError(f"{settings_location}.color_space must be hsv, lab or hsv*lab.")
    normalized_values = validate_parameter_values(color_values, COLOR_RANGE_SPECS, settings_location)
    for lower, upper in COLOR_PARAMETER_PAIRS:
        if normalized_values[lower] > normalized_values[upper]:
            raise ValueError(f"{settings_location}.{lower} must not exceed {upper}.")
    return {"color_space": color_space, **normalized_values}


def parse_parameter_connections(settings):
    """Validate automatic targets against their saved ranges and parameter limits."""
    saved_connections = settings.get("overrides", [])
    if not isinstance(saved_connections, list):
        raise ValueError("overrides must be a list.")
    parameter_connections = []
    connections_by_target = {}
    for connection_index, saved_connection in enumerate(saved_connections):
        parameter_connection = ParameterConnection.from_settings(saved_connection)
        piece_color = parameter_connection.piece_color
        parameter_name = parameter_connection.parameter_name
        if piece_color is None:
            parameter_specs = SHARED_SPECS
        elif piece_color in COLORS:
            parameter_specs = COLOR_RANGE_SPECS
        else:  # Targets must identify a known piece color or the shared calibration.
            raise ValueError(f"overrides[{connection_index}].piece_color is unknown: {piece_color!r}.")
        if parameter_name not in parameter_specs:
            raise ValueError(f"overrides[{connection_index}].parameter_name is unknown: {parameter_name!r}.")
        connection_target = (piece_color, parameter_name)
        if connection_target in connections_by_target:
            raise ValueError(f"Duplicate parameter connection for {piece_color}.{parameter_name}.")
        for endpoint in parameter_connection.interpolation_range[2:]:
            validate_parameter_values({parameter_name: endpoint}, {parameter_name: parameter_specs[parameter_name]},
                                   f"overrides[{connection_index}]")
        parameter_connections.append(parameter_connection)
        connections_by_target[connection_target] = parameter_connection
    calibration_targets = [(None, settings["shared"], SHARED_PARAMETER_PAIRS)]
    calibration_targets.extend((piece_color, settings["colors"][piece_color], COLOR_PARAMETER_PAIRS)
                               for piece_color in COLORS)
    for piece_color, parameter_values, parameter_pairs in calibration_targets:
        for lower_parameter, upper_parameter in parameter_pairs:
            lower_values = [parameter_values[lower_parameter]]
            upper_values = [parameter_values[upper_parameter]]
            lower_connection = connections_by_target.get((piece_color, lower_parameter))
            upper_connection = connections_by_target.get((piece_color, upper_parameter))
            if lower_connection is not None and lower_connection.connection_enabled:
                lower_values.extend(lower_connection.interpolation_range[2:])
            if upper_connection is not None and upper_connection.connection_enabled:
                upper_values.extend(upper_connection.interpolation_range[2:])
            if max(lower_values) > min(upper_values):
                target_label = "shared" if piece_color is None else piece_color
                raise ValueError(f"Connection outputs and saved values for {target_label}.{lower_parameter} "
                                 f"must not exceed {upper_parameter}.")
    return tuple(parameter_connections)


def quantize_parameter_value(parameter_value, parameter_spec):
    scaled_parameter_value = parameter_spec.minimum + round(
        (parameter_value * parameter_spec.scale - parameter_spec.minimum) / parameter_spec.step) * parameter_spec.step
    scaled_parameter_value = max(parameter_spec.minimum, min(parameter_spec.maximum, scaled_parameter_value))
    return scaled_parameter_value / parameter_spec.scale if parameter_spec.scale != 1 else scaled_parameter_value


def apply_parameter_connections(settings, measurements):
    """Apply current automatic values to a copy while retaining saved calibration."""
    effective_settings = copy.deepcopy(settings)
    for parameter_connection in parse_parameter_connections(settings):
        parameter_value = parameter_connection.evaluate(measurements.get(parameter_connection.measurement_name))
        if parameter_value is not None:
            parameter_name = parameter_connection.parameter_name
            if parameter_connection.piece_color is None:
                parameter_settings = effective_settings["shared"]
                parameter_specs = SHARED_SPECS
            else:  # Per-color connections change only their selected color range.
                parameter_settings = effective_settings["colors"][parameter_connection.piece_color]
                parameter_specs = COLOR_RANGE_SPECS
            parameter_settings[parameter_name] = quantize_parameter_value(parameter_value, parameter_specs[parameter_name])
    return effective_settings


def validate_settings(settings):
    """Validate version 7 calibrations before changing controls."""
    if not isinstance(settings, dict) or settings.get("version") != 7:
        raise ValueError("Expected a settings object with version 7.")
    color_settings = settings.get("colors")
    if not isinstance(color_settings, dict):
        raise ValueError("Missing color settings.")
    saved_shared_values = settings.get("shared")
    if not isinstance(saved_shared_values, dict):
        raise ValueError("Missing shared settings.")
    shared_values_with_defaults = {"nearby_piece_distance": DEFAULT_NEARBY_PIECE_DISTANCE, **saved_shared_values}
    shared_values = validate_parameter_values(shared_values_with_defaults, SHARED_SPECS, "shared")
    colors = {}
    for color in COLORS:
        colors[color] = validate_color_settings(color_settings.get(color), f"colors.{color}")
    if shared_values["min_area"] > shared_values["max_area"]:
        raise ValueError("shared.min_area must not exceed max_area.")
    normalized_settings = {"version": 7, "shared": shared_values, "colors": colors,
                           "overrides": copy.deepcopy(settings.get("overrides", []))}
    parameter_connections = parse_parameter_connections(normalized_settings)
    normalized_settings["overrides"] = [parameter_connection.settings() for parameter_connection in parameter_connections]
    return normalized_settings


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


def create_color_mask(frame, values):
    """Threshold one color's HSV and Lab ranges."""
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

    return mask


def detect_pieces(frame, values, *, region=None):
    """Clean and filter one color's threshold mask."""
    mask = create_color_mask(frame, values)

    if region is not None:
        mask = cv2.bitwise_and(mask, region)
    for key, operation in (
        ("opening_radius", cv2.MORPH_OPEN), ("closing_radius", cv2.MORPH_CLOSE),
    ):
        radius = values[key]
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            mask = cv2.morphologyEx(mask, operation, kernel)
    mask = cv2.medianBlur(mask, values["blur_kernel"])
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
        values["axis_profile_weight"],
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
    """Position directly between the axis midpoint and base endpoint, falling back to the midpoint."""
    axis_start_px = numpy.asarray(axis.start, dtype=float)
    axis_end_px = numpy.asarray(axis.end, dtype=float)
    axis_midpoint_px = (axis_start_px + axis_end_px) / 2
    if offset_percent > 0 and measurement.base_edge is not None:
        base_midpoint_px = measurement.base_edge.mean(axis=0)
        base_direction_projection = float((base_midpoint_px - axis_midpoint_px) @ (axis_end_px - axis_start_px))
        if abs(base_direction_projection) > 1e-06:
            base_endpoint_px = axis_end_px if base_direction_projection > 0 else axis_start_px
            base_center_px = axis_midpoint_px + offset_percent / 100.0 * (base_endpoint_px - axis_midpoint_px)
        else:  # The measured base edge does not identify a usable axis direction.
            base_center_px = axis_midpoint_px
    else:  # Zero offset or an ambiguous base side keeps a valid piece at the midpoint.
        base_center_px = axis_midpoint_px
    return base_center_px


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


def detection_preview(frame, colors, *, shared_settings, region=None, display_elements=None,
                      enabled_colors=None, blend_percents=None, field_centers_px=(), filter_detections=None):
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
    for color, color_values in active_colors.items():
        values = {**color_values, **shared_settings}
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
            # An accepted contour may already identify this field as a normal piece.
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
    for detection in detections:
        if detection.center is not None:
            if display["detected_base_centers"]:
                point = tuple(int(round(coordinate)) for coordinate in detection.center)
                cv2.circle(annotated_frame, point, 6, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(annotated_frame, point, 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(annotated_frame, point, 2, COLOR_BGR[detection.color], -1, cv2.LINE_AA)
    if filter_detections is not None:
        detections = filter_detections(detections)
    pieces = [(detection.color, detection.contour, detection.center)
              for detection in detections if detection.center is not None]
    return annotated_frame, pieces, len(diagnostic_contours), axis_count
