"""Tune HSV contours and pawn symmetry axes: Q quits, S saves, R reloads, Space pauses."""

import copy
import json
import math
import os
import sys
import dataclasses
import pathlib
import time

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import iphone_camera


SETTINGS_FILE = pathlib.Path(__file__).resolve().with_name("pieces_colors.json")
PREVIEW_SETTINGS_FILE = pathlib.Path(__file__).resolve().parents[1] / "_game_preview.json"
PREVIEW_WINDOW = "Pieces (symmetry) - Original / detection blend"
COLORS = ("yellow", "blue", "green", "red")
DISPLAY_ELEMENTS = (
    ("contours", "Contours"),
    ("axes", "Symmetry axes"),
    ("bounds", "Bounding rectangles"),
    ("base_edges", "Base edges"),
    ("midpoints", "Height midpoints"),
    ("dimensions", "Width / height / ratio"),
    ("base_centers", "Base centers"),
)


def create_application():
    # Linux OpenCV wheels set this path to their own, incompatible Qt plugin.
    # Use PyQt's plugin for the UI and restore the environment afterwards.
    # OpenCV handles capture and processing; all windows belong to PyQt.
    plugin_path = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath)
    try:
        return QtWidgets.QApplication([])
    finally:
        if plugin_path is None:
            os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        else:
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = plugin_path


@dataclasses.dataclass(frozen=True)
class SliderSpec:
    key: str
    label: str
    minimum: int
    maximum: int
    scale: int = 1
    step: int = 1
    tooltip: str = ""


SLIDER_GROUPS = (
    ("HSV range (H min > H max wraps around red)", (
        SliderSpec("h_min", "H min", 0, 179),
        SliderSpec("h_max", "H max", 0, 179),
        SliderSpec("s_min", "S min", 0, 255),
        SliderSpec("s_max", "S max", 0, 255),
        SliderSpec("v_min", "V min", 0, 255),
        SliderSpec("v_max", "V max", 0, 255),
    )),
    ("Mask cleanup (radius 0 disables opening/closing)", (
        SliderSpec("opening_radius", "Opening radius (px)", 0, 10),
        SliderSpec("closing_radius", "Closing radius (px)", 0, 10),
        SliderSpec("blur_kernel", "Median blur kernel (px)", 1, 31, step=2),
    )),
    ("Contour filters", (
        SliderSpec("min_area", "Minimum area (px squared)", 0, 100000, tooltip=(
            "Smallest accepted contour area, measured in full-resolution square pixels.\n"
            "Increase to reject small specks and noise."
        )),
        SliderSpec("max_area", "Maximum area (px squared)", 1, 100000, tooltip=(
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
        SliderSpec("axis_min_symmetry", "Minimum mirror overlap", 0, 100, scale=100, tooltip=(
            "Required intersection-over-union between the silhouette and its reflection.\n"
            "1 means a perfect mirror match. Lower to tolerate imperfect segmentation."
        )),
        SliderSpec("axis_min_confidence", "Minimum direction confidence", 0, 100, scale=100, tooltip=(
            "Require the best direction to score better than substantially different directions.\n"
            "Suppresses arbitrary axes on nearly circular silhouettes. This is a heuristic score,\n"
            "not a probability. Set to 0 to display the best line even when ambiguous."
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
)
SPECS = {spec.key: spec for _, group in SLIDER_GROUPS for spec in group}


def default_settings():
    settings = {"version": 1, "colors": {}}
    hsv_ranges = {
        "yellow": (20, 40, 80, 255, 70, 255),
        "blue": (95, 130, 70, 255, 50, 255),
        "green": (45, 85, 70, 255, 50, 255),
        "red": (170, 10, 100, 255, 70, 255),
    }
    for color, bounds in hsv_ranges.items():
        settings["colors"][color] = dict(
            zip(("h_min", "h_max", "s_min", "s_max", "v_min", "v_max"), bounds)
        )
        settings["colors"][color].update(
            opening_radius=1, closing_radius=1, blur_kernel=5,
            min_area=75, max_area=3000, min_circularity=0,
            axis_angle_step=5, axis_offset_percent=8, axis_profile_weight=0.25,
            axis_min_symmetry=0.7, axis_min_confidence=0.15,
            base_offset_percent=50,
        )
    return settings


def validate_settings(settings):
    """Reject invalid files before changing any live controls."""
    if not isinstance(settings, dict) or settings.get("version") != 1:
        raise ValueError("Expected a settings object with version 1.")
    groups = settings.get("colors")
    if not isinstance(groups, dict):
        raise ValueError("Missing color settings.")
    for color in COLORS:
        values = groups.get(color)
        if not isinstance(values, dict):
            raise ValueError(f"Missing {color} settings.")
        for key, spec in SPECS.items():
            value = values.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{color}.{key} must be numeric.")
            scaled = value * spec.scale
            if (
                not math.isfinite(scaled)
                or not spec.minimum <= scaled <= spec.maximum
                or not math.isclose(scaled, round(scaled), abs_tol=1e-8)
                or (round(scaled) - spec.minimum) % spec.step
            ):
                raise ValueError(f"{color}.{key} is outside its slider range or step.")
        for lower, upper in (
            ("s_min", "s_max"), ("v_min", "v_max"), ("min_area", "max_area"),
        ):
            if values[lower] > values[upper]:
                raise ValueError(f"{color}.{lower} must not exceed {upper}.")
    # Older files also stored display preferences; only calibration belongs here.
    return {"version": 1, "colors": groups}


def load_settings(path):
    with pathlib.Path(path).open("r", encoding="utf-8") as file:
        settings = json.load(file)
    # Existing saves predate the base-center slider; retain all their tuned values.
    if isinstance(settings, dict) and isinstance(settings.get("colors"), dict):
        for values in settings["colors"].values():
            if isinstance(values, dict):
                values.setdefault("base_offset_percent", 50)
    return validate_settings(settings)


def save_settings(path, settings):
    settings = validate_settings(settings)
    path = pathlib.Path(path)
    # Replacing a completed temporary file preserves the previous save on failure.
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_preview_settings():
    settings = json.loads(PREVIEW_SETTINGS_FILE.read_text(encoding="utf-8")) if PREVIEW_SETTINGS_FILE.exists() else {}
    if not isinstance(settings, dict) or not isinstance(settings.get("display_state", {}), dict):
        raise ValueError("Expected preview settings with a display_state object.")
    return settings


def save_display_settings(display_settings):
    settings = load_preview_settings()
    settings.setdefault("display_state", {}).update(display_settings)
    temporary = PREVIEW_SETTINGS_FILE.with_suffix(".json.tmp")
    try:
        temporary.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        temporary.replace(PREVIEW_SETTINGS_FILE)
    finally:
        temporary.unlink(missing_ok=True)


def detect_pieces(frame, values, *, region=None):
    """Return the cleaned HSV mask and accepted external contours."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = (values["h_min"], values["s_min"], values["v_min"])
    upper = (values["h_max"], values["s_max"], values["v_max"])
    if lower[0] <= upper[0]:
        mask = cv2.inRange(hsv, lower, upper)
    else:
        low_red = cv2.inRange(hsv, (0, *lower[1:]), upper)
        high_red = cv2.inRange(hsv, lower, (179, *upper[1:]))
        mask = cv2.bitwise_or(low_red, high_red)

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
    accepted = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area <= 0 or not values["min_area"] <= area <= values["max_area"]:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        circularity = min(1.0, 4.0 * math.pi * area / (perimeter * perimeter))
        if circularity >= values["min_circularity"]:
            accepted.append(contour)
    return mask, accepted


@dataclasses.dataclass(frozen=True)
class SymmetryAxis:
    start: tuple[int, int]
    end: tuple[int, int]
    mirror_score: float
    profile_score: float
    confidence: float


@dataclasses.dataclass(frozen=True)
class AxisCandidate:
    angle: int
    offset: int
    mirror_score: float
    profile_score: float
    score: float
    start: tuple[int, int]
    end: tuple[int, int]


def pawn_profile_score(widths):
    """Score two broad lobes separated by a neck, allowing either head/base order."""
    if len(widths) < 8 or max(widths) <= 0:
        return 0.0
    profile = numpy.interp(numpy.linspace(0, len(widths) - 1, 64), numpy.arange(len(widths)), widths)
    profile = numpy.convolve(numpy.pad(profile, (2, 2), mode="edge"), numpy.ones(5) / 5, mode="valid")
    profile /= profile.max()
    best = 0.0
    for oriented in (profile, profile[::-1]):
        # Head and base should be at opposite ends with a narrower neck between.
        head = 4 + int(numpy.argmax(oriented[4:26]))
        base = 39 + int(numpy.argmax(oriented[39:60]))
        neck_values = oriented[head + 3:base - 2]
        if len(neck_values) == 0:
            continue
        head_width, base_width = oriented[head], oriented[base]
        if base_width < 0.8 * head_width:
            continue
        neck = head + 3 + int(numpy.argmin(neck_values))
        contrast = max(0.0, min(head_width, base_width) - oriented[neck])
        # Reward a body that widens from the neck towards the base.
        body = oriented[neck:base + 1]
        backwards = numpy.maximum(0.0, -numpy.diff(body)).sum()
        taper_score = 1.0 / (1.0 + 4.0 * backwards)
        best = max(best, contrast * taper_score)
    return float(best)


def fit_symmetry_axis(contour, values):
    """Search mirror overlap and pawn width profiles in an isolated, bounded-size ROI."""
    x, y, width, height = cv2.boundingRect(contour)
    if min(width, height) < 3:
        return None
    # Bound work per piece without discarding the original full-resolution coordinates.
    scale = min(1.0, 96.0 / max(width, height))
    points = (contour.reshape(-1, 2).astype(numpy.float32) - (x, y)) * scale + 1
    silhouette = numpy.zeros((math.ceil((height - 1) * scale) + 3,
                           math.ceil((width - 1) * scale) + 3), numpy.uint8)
    cv2.fillPoly(silhouette, [points.round().astype(numpy.int32)], 255)
    moments = cv2.moments(silhouette, binaryImage=True)
    if moments["m00"] < 9:
        return None
    center = numpy.array((moments["m10"], moments["m01"])) / moments["m00"]
    radius = float(numpy.linalg.norm(points - center, axis=1).max())
    side = 2 * math.ceil(radius) + 5
    middle = (side - 1) / 2.0
    offset_limit = round(values["axis_offset_percent"] / 100.0 * max(width, height) * scale)
    original_points = contour.reshape(-1, 2)
    origin = (center - 1) / scale + (x, y)

    def evaluate(angle):
        radians = math.radians(angle)
        direction = numpy.array((math.cos(radians), math.sin(radians)))
        normal = numpy.array((-direction[1], direction[0]))
        offsets = numpy.arange(-offset_limit, offset_limit + 1)
        along = (original_points - origin) @ direction
        axes = []
        for offset in offsets:
            anchor = origin + offset / scale * normal
            start = tuple(int(round(value)) for value in anchor + along.min() * direction)
            end = tuple(int(round(value)) for value in anchor + along.max() * direction)
            axis = SymmetryAxis(start, end, 0, 0, 0)
            # Check the same rounded line and centered bounds that will be drawn.
            axes.append(axis if fit_symmetry_rectangle(contour, axis) is not None else None)
        valid = numpy.array([axis is not None for axis in axes])
        if not valid.any():
            return None
        # Put the candidate direction vertically, then reflect around nearby columns.
        transform = numpy.float32([
            [*normal, middle - normal @ center],
            [*direction, middle - direction @ center],
        ])
        aligned = cv2.warpAffine(silhouette, transform, (side, side), flags=cv2.INTER_NEAREST) != 0
        rows = numpy.flatnonzero(aligned.any(axis=1))
        occupied = aligned[rows]
        widths = side - numpy.argmax(occupied[:, ::-1], axis=1) - numpy.argmax(occupied, axis=1)
        profile_score = pawn_profile_score(widths)
        elongation = min(1.0, max(0.0, (len(rows) / max(widths) - 1.0) / 2.0))
        area = int(numpy.count_nonzero(aligned))
        reflected = aligned[:, ::-1].copy()
        overlaps = []
        for offset in offsets:
            shift = 2 * int(offset)
            if shift > 0:
                overlap = numpy.count_nonzero(aligned[:, shift:] & reflected[:, :-shift])
            elif shift < 0:
                overlap = numpy.count_nonzero(aligned[:, :shift] & reflected[:, -shift:])
            else:
                overlap = numpy.count_nonzero(aligned & reflected)
            overlaps.append(overlap)
        overlaps = numpy.asarray(overlaps, dtype=numpy.float64)
        # Count all reflected area, including anything outside the output image.
        mirror_scores = overlaps / (2 * area - overlaps)
        scores = mirror_scores + values["axis_profile_weight"] * profile_score
        # A small tie-break favours the long axis of a featureless elongated blob.
        scores += 0.02 * elongation - 0.002 * numpy.abs(offsets) / max(1, offset_limit)
        scores[~valid] = -numpy.inf
        index = int(numpy.argmax(scores))
        return AxisCandidate(angle, int(offsets[index]), float(mirror_scores[index]),
                             profile_score, float(scores[index]), axes[index].start, axes[index].end)

    step = values["axis_angle_step"]
    candidates = {}
    for angle in range(0, 180, step):
        candidate = evaluate(angle)
        if candidate is not None:
            candidates[angle] = candidate
    if not candidates:
        return None
    best = max(candidates.values(), key=lambda candidate: candidate.score)
    for delta in range(1 - step, step):
        angle = (best.angle + delta) % 180
        if angle not in candidates:
            candidate = evaluate(angle)
            if candidate is not None:
                candidates[angle] = candidate
    best = max(candidates.values(), key=lambda candidate: candidate.score)
    alternatives = [
        candidate.score for candidate in candidates.values()
        if min(abs(candidate.angle - best.angle), 180 - abs(candidate.angle - best.angle)) >= 20
    ]
    separation = max(0.0, best.score - max(alternatives, default=best.score))
    confidence = min(1.0, separation / 0.08) * best.mirror_score
    if best.mirror_score < values["axis_min_symmetry"] or confidence < values["axis_min_confidence"]:
        return None

    return SymmetryAxis(best.start, best.end, best.mirror_score, best.profile_score, confidence)


def fit_symmetry_rectangle(contour, axis):
    """Enclose the contour with a rectangle centered on its fitted mirror line."""
    origin = numpy.asarray(axis.start, dtype=numpy.float64)
    direction = numpy.asarray(axis.end, dtype=numpy.float64) - origin
    length = numpy.linalg.norm(direction)
    if length == 0:
        return None
    direction /= length
    normal = numpy.array((-direction[1], direction[0]))
    relative = contour.reshape(-1, 2) - origin
    along = relative @ direction
    # Use equal margins so the symmetry line bisects the rectangle even when
    # segmentation leaves one side of the silhouette slightly wider than the other.
    half_width = float(numpy.abs(relative @ normal).max())
    if along.max() - along.min() + 1e-6 < 2 * half_width:
        return None
    return numpy.array([
        origin + along.min() * direction - half_width * normal,
        origin + along.max() * direction - half_width * normal,
        origin + along.max() * direction + half_width * normal,
        origin + along.min() * direction + half_width * normal,
    ])


@dataclasses.dataclass(frozen=True)
class RectangleMeasurement:
    width: float
    height: float
    first_area: float
    second_area: float
    divider: numpy.ndarray
    base_edge: numpy.ndarray | None


def measure_rectangle(rectangle, contour, mask):
    """Split along the longer side and compare this piece's actual white mask pixels."""
    corners = numpy.asarray(rectangle, dtype=numpy.float64)
    first_length = numpy.linalg.norm(corners[1] - corners[0])
    second_length = numpy.linalg.norm(corners[3] - corners[0])
    # Height must follow the mirror axis; never silently rotate the base split.
    if second_length > first_length + 1e-6:
        return None
    height, width = float(first_length), float(second_length)
    if width <= 0 or height <= 0:
        return None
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
    return RectangleMeasurement(width, height, first_area, second_area, divider, base_edge)


def estimate_base_center(axis, measurement, offset_percent):
    """Interpolate on the mirror line using the rectangle's height/width ratio."""
    start, end = numpy.asarray(axis.start, dtype=float), numpy.asarray(axis.end, dtype=float)
    center = (start + end) / 2
    ratio = measurement.height / measurement.width
    blend = float(numpy.clip((ratio - 1.05) / (1.75 - 1.05), 0, 1))
    t = blend * offset_percent / 100.0
    if t == 0:
        return center
    if measurement.base_edge is None:
        return None
    # Use the endpoint towards the heavier half, keeping the point on the mirror line.
    base_midpoint = measurement.base_edge.mean(axis=0)
    towards_base = float((base_midpoint - center) @ (end - start))
    if abs(towards_base) <= 1e-6:
        return None
    base = end if towards_base > 0 else start
    return center + t * (base - center)


def draw_rectangle_measurements(image, rectangle, measurement, *,
                                show_midpoint=True, show_base_edge=True, show_dimensions=True):
    if show_midpoint:
        divider = measurement.divider.round().astype(numpy.int32)
        cv2.line(image, tuple(divider[0]), tuple(divider[1]), (180, 180, 180), 1, cv2.LINE_AA)
    if show_base_edge and measurement.base_edge is not None:
        edge = measurement.base_edge.round().astype(numpy.int32)
        cv2.line(image, tuple(edge[0]), tuple(edge[1]), (255, 0, 255), 5, cv2.LINE_AA)
    if not show_dimensions:
        return
    label = (f"W:{measurement.width:.0f} H:{measurement.height:.0f} "
             f"ratio:{measurement.height / measurement.width:.2f}")
    if measurement.base_edge is None:
        label += " tie"
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.4
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
    x = max(0, min(round(float(rectangle[:, 0].min())), image.shape[1] - text_width - 1))
    y = max(text_height + 1, min(round(float(rectangle[:, 1].min())) - 6,
                                image.shape[0] - baseline - 1))
    cv2.putText(image, label, (x, y), font, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, label, (x, y), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def detection_preview(frame, values, *, region=None, display_elements=None, blend_percent=100):
    """Draw each available detection stage, retaining contours without a valid axis."""
    display = {key: True for key, _label in DISPLAY_ELEMENTS}
    if display_elements is not None:
        display.update(display_elements)
    mask, contours = detect_pieces(frame, values, region=region)
    alpha = blend_percent / 100.0
    result = cv2.addWeighted(frame, 1.0 - alpha, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), alpha, 0)
    if display["contours"]:
        cv2.drawContours(result, contours, -1, (0, 255, 0), 2)
    pieces = []
    axis_count = 0
    for contour in contours:
        base_center = None
        axis = fit_symmetry_axis(contour, values)
        if axis is not None:
            rectangle = fit_symmetry_rectangle(contour, axis)
            if rectangle is not None:
                corners = rectangle.round().astype(numpy.int32)
                measurement = measure_rectangle(rectangle, contour, mask)
                if measurement is not None:
                    draw_rectangle_measurements(
                        result, rectangle, measurement, show_midpoint=display["midpoints"],
                        show_base_edge=display["base_edges"], show_dimensions=display["dimensions"])
                    base_center = estimate_base_center(axis, measurement, values["base_offset_percent"])
                if display["bounds"]:
                    cv2.polylines(result, [corners], True, (0, 255, 255), 2, cv2.LINE_AA)
            if display["axes"]:
                cv2.line(result, axis.start, axis.end, (255, 255, 0), 2, cv2.LINE_AA)
            if base_center is not None:
                if display["base_centers"]:
                    point = tuple(int(round(coordinate)) for coordinate in base_center)
                    cv2.circle(result, point, 6, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(result, point, 4, (255, 255, 255), -1, cv2.LINE_AA)
                pieces.append((contour, base_center))
            axis_count += 1
    return result, pieces, len(contours), axis_count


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
        self.setToolTip("0% original, 100% detection mask. Selected overlays stay fully visible.")

    def _move_to(self, event):
        percent = round(100 * event.pos().x() / max(1, self.width() - 1))
        self.setValue(max(0, min(100, percent)))
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.setSliderDown(True)
            self._move_to(event)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self._move_to(event)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self.isSliderDown():
            self._move_to(event)
            self.setSliderDown(False)
        else:
            super().mouseReleaseEvent(event)


class ImagePreview(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.image = QtGui.QPixmap()
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(160, 90)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setStyleSheet("background: black;")

    def show_frame(self, frame):
        height, width = frame.shape[:2]
        image = QtGui.QImage(frame.data, width, height, frame.strides[0], QtGui.QImage.Format_BGR888)
        self.image = QtGui.QPixmap.fromImage(image.copy())
        self._rescale()

    def _rescale(self):
        if not self.image.isNull():
            self.setPixmap(self.image.scaled(self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()


class PreviewWindow(QtWidgets.QWidget):
    closed = QtCore.pyqtSignal()

    def __init__(self, blend_percent):
        super().__init__()
        self.setWindowTitle(PREVIEW_WINDOW)
        self.resize(960, 590)
        layout = QtWidgets.QVBoxLayout(self)
        self.image = ImagePreview()
        layout.addWidget(self.image, 1)
        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel("Mask"))
        self.blend_slider = BlendSlider()
        self.blend_slider.setValue(blend_percent)
        controls.addWidget(self.blend_slider, 1)
        self.blend_value = QtWidgets.QLabel(f"{blend_percent}%")
        self.blend_value.setMinimumWidth(45)
        self.blend_slider.valueChanged.connect(lambda value: self.blend_value.setText(f"{value}%"))
        controls.addWidget(self.blend_value)
        layout.addLayout(controls)

    def closeEvent(self, event):
        self.closed.emit()
        super().closeEvent(event)


class ControlsDialog(QtWidgets.QDialog):
    settings_changed = QtCore.pyqtSignal()
    save_requested = QtCore.pyqtSignal()
    reload_requested = QtCore.pyqtSignal()
    pause_requested = QtCore.pyqtSignal()

    def __init__(self, settings, settings_path, *, parent=None, shortcuts=True, display_settings=None):
        super().__init__(parent)
        self.setWindowTitle("Piece detection settings - symmetry")
        self.resize(640, 790)
        self.rows = {}
        layout = QtWidgets.QVBoxLayout(self)
        instructions = QtWidgets.QLabel(
            "Q: quit   |   S: save   |   R: reload saved   |   Space: pause/resume\n"
            "Preview slider: 0% original, 100% detection mask; overlays stay visible.\n"
            "The selected tab controls which color is detected.\n"
            "Green: contours | Cyan: mirror axis | Yellow: bounds\n"
            "Magenta edge: heavier half (base) | Grey line: height midpoint\n"
            "White dot: estimated base center\n"
            "Ambiguous axes are hidden; lower Minimum direction confidence to show them."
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
        layout.addWidget(display_group)
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs)
        for color in COLORS:
            tab = QtWidgets.QWidget()
            tab_layout = QtWidgets.QVBoxLayout(tab)
            self.rows[color] = {}
            for title, specs in SLIDER_GROUPS:
                box = QtWidgets.QGroupBox(title)
                group_layout = QtWidgets.QVBoxLayout(box)
                for spec in specs:
                    row = SliderRow(spec)
                    row.changed.connect(lambda c=color, k=spec.key: self._value_changed(c, k))
                    self.rows[color][spec.key] = row
                    group_layout.addWidget(row)
                tab_layout.addWidget(box)
            tab_layout.addStretch()
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(tab)
            self.tabs.addTab(scroll, color.title())
        self.tabs.currentChanged.connect(lambda _: self.settings_changed.emit())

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
        # One shortcut per action works in both the settings and preview windows.
        self.shortcuts = []
        for key, callback in (
            ("Q", self.reject), ("S", self.save_requested.emit),
            ("R", self.reload_requested.emit), ("Space", self.pause_requested.emit),
        ):
            if not shortcuts:
                continue
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.setContext(QtCore.Qt.ApplicationShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)
        self.apply_settings(settings)
        self.apply_display_settings(display_settings or {})

    def _value_changed(self, color, key):
        # Keep ordinary min/max pairs ordered; hue intentionally allows wrapping.
        pairs = (("s_min", "s_max"), ("v_min", "v_max"), ("min_area", "max_area"))
        rows = self.rows[color]
        for lower, upper in pairs:
            if key in (lower, upper) and rows[lower].value() > rows[upper].value():
                other = upper if key == lower else lower
                rows[other].set_value(rows[key].value())
        self.settings_changed.emit()

    def settings(self):
        return {
            "version": 1,
            "colors": {
                color: {key: row.value() for key, row in rows.items()}
                for color, rows in self.rows.items()
            },
        }

    def display_settings(self):
        return {
            "active_color": COLORS[self.tabs.currentIndex()],
            "display_elements": {key: checkbox.isChecked()
                                 for key, checkbox in self.display_checkboxes.items()},
        }

    def apply_display_settings(self, settings):
        display = settings.get("display_elements", {})
        if not isinstance(display, dict):
            display = {}
        for key, checkbox in self.display_checkboxes.items():
            value = display.get(key, True)
            checkbox.blockSignals(True)
            checkbox.setChecked(value if isinstance(value, bool) else True)
            checkbox.blockSignals(False)
        active_color = settings.get("active_color", COLORS[0])
        if active_color in COLORS:
            self.tabs.setCurrentIndex(COLORS.index(active_color))
        self.settings_changed.emit()

    def apply_settings(self, settings):
        settings = validate_settings(copy.deepcopy(settings))
        # Do not let intermediate slider signals enforce old bounds during reload.
        for color, rows in self.rows.items():
            for key, row in rows.items():
                row.blockSignals(True)
                row.set_value(settings["colors"][color][key])
                row.blockSignals(False)
        self.settings_changed.emit()


class CameraPreview(QtCore.QObject):
    def __init__(self, app, source, dialog, settings_path, blend_percent=100):
        super().__init__()
        self.app = app
        self.source = source
        self.dialog = dialog
        self.settings_path = settings_path
        self.frame = None
        self.sequence = 0
        self.startup_deadline = time.monotonic() + iphone_camera.STARTUP_TIMEOUT
        self.result = None
        self.paused = False
        self.blend_percent = blend_percent
        self.window = PreviewWindow(blend_percent)
        self.window.blend_slider.valueChanged.connect(self.set_blend)
        self.window.closed.connect(app.quit)
        self.dirty = True
        self.display_dirty = True
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.tick)
        self.dialog.settings_changed.connect(self.invalidate)
        self.dialog.save_requested.connect(self.save)
        self.dialog.reload_requested.connect(self.reload)
        self.dialog.pause_requested.connect(self.toggle_pause)
        self.dialog.finished.connect(app.quit)
        app.aboutToQuit.connect(self.timer.stop)

    def invalidate(self):
        self.dirty = True
        self.display_dirty = True

    def toggle_pause(self):
        self.paused = not self.paused
        self.invalidate()

    def set_blend(self, percent):
        self.blend_percent = percent
        self.invalidate()

    def save(self):
        try:
            save_settings(self.settings_path, self.dialog.settings())
        except (OSError, ValueError) as error:
            self.dialog.status.setText(f"Could not save settings: {error}")
        else:
            self.dialog.status.setText("Saved color and algorithm settings for all four colors.")

    def save_display(self):
        settings = self.dialog.display_settings()
        settings["blend_percent"] = self.blend_percent
        try:
            save_display_settings(settings)
        except (OSError, ValueError) as error:
            print(f"Could not save display settings: {error}", file=sys.stderr)

    def reload(self):
        try:
            settings = load_settings(self.settings_path)
        except (OSError, ValueError) as error:
            self.dialog.status.setText(f"Could not reload settings: {error}")
        else:
            self.dialog.apply_settings(settings)
            self.dialog.status.setText("Reloaded color and algorithm settings for all four colors.")

    def tick(self):
        try:
            if not self.paused or self.frame is None:
                sample = self.source.latest(after_sequence=self.sequence)
                if sample is None:
                    error = self.source.stats()["last_error"]
                    if error == "HTTP 401":
                        raise RuntimeError("HTTP 401: check credentials in iphone_camera.py")
                    if self.frame is None:
                        if time.monotonic() >= self.startup_deadline:
                            raise RuntimeError(f"No GuardianEyeWebCamera frame: {error or 'stream stalled'}")
                        return
                else:
                    self.sequence, self.frame = sample.sequence, sample.image
                    self.dirty = True
            if self.dirty:
                settings = self.dialog.settings()
                display = self.dialog.display_settings()
                color = display["active_color"]
                self.result, _pieces, contour_count, axis_count = detection_preview(
                    self.frame, settings["colors"][color], display_elements=display["display_elements"],
                    blend_percent=self.blend_percent)
                status = (f"{color.title()} | {'PAUSED' if self.paused else 'LIVE'} | "
                          f"{contour_count} contours | {axis_count} axes")
                cv2.putText(self.result, status, (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(self.result, status, (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 1, cv2.LINE_AA)
                self.dirty = False
                self.display_dirty = True
            if self.display_dirty:
                self.window.image.show_frame(self.result)
                self.display_dirty = False
        except (cv2.error, RuntimeError) as error:
            print(f"Camera preview stopped: {error}", file=sys.stderr)
            self.app.exit(1)


def main():
    settings = default_settings()
    message = "Using defaults. Press S to save them."
    if SETTINGS_FILE.exists():
        try:
            settings = load_settings(SETTINGS_FILE)
            message = "Loaded saved settings."
        except (OSError, ValueError) as error:
            message = f"Could not load saved settings; using defaults: {error}"
            print(message, file=sys.stderr)

    display_settings = {}
    try:
        display_settings = load_preview_settings().get("display_state", {})
    except (OSError, ValueError) as error:
        print(f"Could not load display settings: {error}", file=sys.stderr)
    blend_percent = display_settings.get("blend_percent", 100)
    if type(blend_percent) is not int or not 0 <= blend_percent <= 100:
        blend_percent = 100

    source = iphone_camera.IPhoneCamera()
    try:
        source.start()
        app = create_application()
        dialog = ControlsDialog(settings, SETTINGS_FILE, display_settings=display_settings)
        dialog.status.setText(message)
        preview = CameraPreview(app, source, dialog, SETTINGS_FILE, blend_percent)
        app.aboutToQuit.connect(preview.save_display)
        preview.window.show()
        dialog.show()
        preview.timer.start()
        return app.exec_()
    finally:
        source.release()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, cv2.error, RuntimeError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
