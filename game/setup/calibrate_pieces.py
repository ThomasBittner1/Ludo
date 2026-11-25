"""Piece detection, calibration settings, and controls embedded in the game."""

import json
import math
import dataclasses
import pathlib

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtWidgets


SETTINGS_FILE = pathlib.Path(__file__).resolve().with_name("pieces_colors.json")
COLORS = ("yellow", "blue", "green", "red")
COLOR_BGR = {"yellow": (0, 255, 255), "blue": (255, 0, 0),
             "green": (0, 255, 0), "red": (0, 0, 255)}
DISPLAY_ELEMENTS = (
    ("contours", "Contours"),
    ("lines", "lines"),
    ("midpoints", "Height midpoints"),
    ("labels", "labels"),
    ("base_centers", "Base centers"),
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
SLIDER_GROUPS = (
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
SPECS = {spec.key: spec for _, group in (*COLOR_RANGE_GROUPS.values(), *SLIDER_GROUPS) for spec in group}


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
            color_space="hsv", **LAB_DEFAULTS,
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
    colors = {}
    for color in COLORS:
        values = groups.get(color)
        if not isinstance(values, dict):
            raise ValueError(f"Missing {color} settings.")
        # Existing HSV calibrations retain their ranges and gain independent Lab ranges.
        values = {"color_space": "hsv", **LAB_DEFAULTS, **values}
        color_space = values["color_space"]
        if not isinstance(color_space, str) or color_space not in COLOR_SPACES:
            raise ValueError(f"{color}.color_space must be hsv, lab or hsv*lab.")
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
            ("l_min", "l_max"), ("a_min", "a_max"), ("b_min", "b_max"),
        ):
            if values[lower] > values[upper]:
                raise ValueError(f"{color}.{lower} must not exceed {upper}.")
        colors[color] = {"color_space": color_space, **{key: values[key] for key in SPECS}}
    # Older files also stored display preferences; only calibration belongs here.
    return {"version": 1, "colors": colors}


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


def detect_pieces(frame, values, *, region=None):
    """Return the cleaned mask and contours using the selected color space."""
    color_space = values.get("color_space", "hsv")
    if color_space not in COLOR_SPACES:
        raise ValueError(f"Unknown color space: {color_space}")
    if color_space in ("hsv", "hsv*lab"):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = (values["h_min"], values["s_min"], values["v_min"])
        upper = (values["h_max"], values["s_max"], values["v_max"])
        if lower[0] <= upper[0]:
            mask = cv2.inRange(hsv, lower, upper)
        else:
            low_red = cv2.inRange(hsv, (0, *lower[1:]), upper)
            high_red = cv2.inRange(hsv, lower, (179, *upper[1:]))
            mask = cv2.bitwise_or(low_red, high_red)
    if color_space in ("lab", "hsv*lab"):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lower = (values["l_min"], values["a_min"], values["b_min"])
        upper = (values["l_max"], values["a_max"], values["b_max"])
        lab_mask = cv2.inRange(lab, lower, upper)
        # Normalize the product so matching pixels stay 255 rather than overflowing.
        mask = cv2.multiply(mask, lab_mask, scale=1 / 255) if color_space == "hsv*lab" else lab_mask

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


@dataclasses.dataclass(frozen=True)
class AxisCandidate:
    angle: int
    mirror_score: float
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
            axis = SymmetryAxis(start, end)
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
        return AxisCandidate(angle, float(mirror_scores[index]), float(scores[index]),
                             axes[index].start, axes[index].end)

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

    return SymmetryAxis(best.start, best.end)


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
    return RectangleMeasurement(width, height, divider, base_edge)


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
                                show_midpoint=True, show_base_edge=True, show_labels=True):
    if show_midpoint:
        divider = measurement.divider.round().astype(numpy.int32)
        cv2.line(image, tuple(divider[0]), tuple(divider[1]), (180, 180, 180), 1, cv2.LINE_AA)
    if show_base_edge and measurement.base_edge is not None:
        edge = measurement.base_edge.round().astype(numpy.int32)
        cv2.line(image, tuple(edge[0]), tuple(edge[1]), (255, 0, 255), 5, cv2.LINE_AA)
    if not show_labels:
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


@dataclasses.dataclass(frozen=True)
class DetectedContour:
    color: str
    contour: numpy.ndarray
    axis: SymmetryAxis | None
    rectangle: numpy.ndarray | None
    measurement: RectangleMeasurement | None
    center: numpy.ndarray | None


def detection_preview(frame, colors, *, region=None, display_elements=None,
                      enabled_colors=None, blend_percents=None):
    """Check enabled colors and draw their selected diagnostics and base centers."""
    display = {key: True for key, _label in DISPLAY_ELEMENTS}
    if display_elements is not None:
        display.update(display_elements)
    enabled_colors = enabled_colors if enabled_colors is not None else {}
    blend_percents = blend_percents if blend_percents is not None else {}
    active_colors = {color: values for color, values in colors.items() if enabled_colors.get(color, True)}
    combined_mask = numpy.zeros(frame.shape[:2], dtype=numpy.float32)
    background_alpha = 0.0
    detections = []
    axis_count = 0
    for color, values in active_colors.items():
        mask, contours = detect_pieces(frame, values, region=region)
        alpha = blend_percents.get(color, 100) / 100.0
        # A weighted union keeps mask visibility independent of color iteration order.
        numpy.maximum(combined_mask, mask * alpha, out=combined_mask)
        background_alpha = max(background_alpha, alpha)
        for contour in contours:
            rectangle = measurement = center = None
            axis = fit_symmetry_axis(contour, values)
            if axis is not None:
                axis_count += 1
                rectangle = fit_symmetry_rectangle(contour, axis)
                if rectangle is not None:
                    measurement = measure_rectangle(rectangle, contour, mask)
                    if measurement is not None:
                        center = estimate_base_center(axis, measurement, values["base_offset_percent"])
            else:
                # Use the shape's area centroid when no reliable symmetry axis exists.
                moments = cv2.moments(contour)
                if moments["m00"] > 0:
                    center = numpy.array([moments["m10"], moments["m01"]]) / moments["m00"]
            detections.append(DetectedContour(color, contour, axis, rectangle, measurement, center))

    result = frame.copy()
    if active_colors:
        result = cv2.addWeighted(frame, 1.0 - background_alpha,
                                 cv2.cvtColor(combined_mask, cv2.COLOR_GRAY2BGR), 1, 0, dtype=cv2.CV_8U)
    if display["contours"]:
        contours = [detection.contour for detection in detections]
        cv2.drawContours(result, contours, -1, (0, 255, 0), 1)
    for detection in detections:
        if detection.rectangle is not None:
            if detection.measurement is not None:
                draw_rectangle_measurements(
                    result, detection.rectangle, detection.measurement, show_midpoint=display["midpoints"],
                    show_base_edge=display["lines"], show_labels=display["labels"])
            if display["lines"]:
                corners = detection.rectangle.round().astype(numpy.int32)
                cv2.polylines(result, [corners], True, (0, 255, 255), 2, cv2.LINE_AA)
        if display["lines"] and detection.axis is not None:
            cv2.line(result, detection.axis.start, detection.axis.end, (255, 255, 0), 2, cv2.LINE_AA)
    pieces = []
    for detection in detections:
        if detection.center is not None:
            if display["base_centers"]:
                point = tuple(int(round(coordinate)) for coordinate in detection.center)
                cv2.circle(result, point, 6, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(result, point, 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(result, point, 2, COLOR_BGR[detection.color], -1, cv2.LINE_AA)
            pieces.append((detection.color, detection.contour, detection.center))
    return result, pieces, len(detections), axis_count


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


class ControlsDialog(QtWidgets.QWidget):
    settings_changed = QtCore.pyqtSignal()
    save_requested = QtCore.pyqtSignal()
    reload_requested = QtCore.pyqtSignal()

    def __init__(self, settings, settings_path, *, parent=None, display_settings=None):
        super().__init__(parent)
        self.rows = {}
        self.enabled_checkboxes = {}
        self.mask_blends = {}
        self.mask_blend_values = {}
        self.color_space_combos = {}
        self.color_range_groups = {}
        layout = QtWidgets.QVBoxLayout(self)
        instructions = QtWidgets.QLabel(
            "Q: quit   |   S: save   |   R: reload saved   |   Space: pause/resume\n"
            "Per-color Mask: 0% hides its mask, 100% shows it white; overlays stay visible.\n"
            "Set all enabled masks to 0% to show the original image.\n"
            "Enabled: detect this color and display its selected overlays.\n"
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
            color_space_controls = QtWidgets.QHBoxLayout()
            color_space_controls.addWidget(QtWidgets.QLabel("Color space"))
            combo = QtWidgets.QComboBox()
            for key, label in COLOR_SPACES.items():
                combo.addItem(label, key)
            self.color_space_combos[color] = combo
            color_space_controls.addWidget(combo, 1)
            tab_layout.addLayout(color_space_controls)
            self.rows[color] = {}
            self.color_range_groups[color] = {}
            for key, (title, specs) in COLOR_RANGE_GROUPS.items():
                group = self.create_slider_group(color, title, specs)
                self.color_range_groups[color][key] = group
                tab_layout.addWidget(group)
            combo.currentIndexChanged.connect(lambda _index, c=color: self._color_space_changed(c))
            for title, specs in SLIDER_GROUPS:
                tab_layout.addWidget(self.create_slider_group(color, title, specs))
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
        self.apply_settings(settings)
        self.apply_display_settings(display_settings or {})

    def create_slider_group(self, color, title, specs):
        box = QtWidgets.QGroupBox(title)
        group_layout = QtWidgets.QVBoxLayout(box)
        for spec in specs:
            row = SliderRow(spec)
            row.changed.connect(lambda c=color, k=spec.key: self._value_changed(c, k))
            self.rows[color][spec.key] = row
            group_layout.addWidget(row)
        return box

    def _update_color_range_visibility(self, color):
        color_space = self.color_space_combos[color].currentData()
        for key, group in self.color_range_groups[color].items():
            group.setVisible(color_space in (key, "hsv*lab"))

    def _color_space_changed(self, color):
        self._update_color_range_visibility(color)
        self.settings_changed.emit()

    def _mask_blend_changed(self, color, percent):
        self.mask_blend_values[color].setText(f"{percent}%")
        self.settings_changed.emit()

    def _value_changed(self, color, key):
        # Keep ordinary min/max pairs ordered; hue intentionally allows wrapping.
        pairs = (("s_min", "s_max"), ("v_min", "v_max"), ("min_area", "max_area"),
                 ("l_min", "l_max"), ("a_min", "a_max"), ("b_min", "b_max"))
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
                color: {"color_space": self.color_space_combos[color].currentData(),
                        **{key: row.value() for key, row in rows.items()}}
                for color, rows in self.rows.items()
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
        display = settings.get("display_elements", {})
        if not isinstance(display, dict):
            display = {}
        display = dict(display)
        display.setdefault("lines", any(display.get(key, True) for key in ("axes", "bounds", "base_edges")))
        display.setdefault("labels", display.get("dimensions", True))
        for key, checkbox in self.display_checkboxes.items():
            value = display.get(key, True)
            checkbox.blockSignals(True)
            checkbox.setChecked(value if isinstance(value, bool) else True)
            checkbox.blockSignals(False)
        active_color = settings.get("active_color", COLORS[0])
        if active_color not in COLORS:
            active_color = COLORS[0]
        self.tabs.setCurrentIndex(COLORS.index(active_color))
        enabled_colors = settings.get("enabled_colors", {})
        if not isinstance(enabled_colors, dict):
            enabled_colors = {}
        for color, checkbox in self.enabled_checkboxes.items():
            value = enabled_colors.get(color, True)
            checkbox.blockSignals(True)
            checkbox.setChecked(value if isinstance(value, bool) else True)
            checkbox.blockSignals(False)
        blend_percents = settings.get("blend_percents", {})
        if not isinstance(blend_percents, dict):
            blend_percents = {}
        for color, slider in self.mask_blends.items():
            # Migrate the previous shared slider to each color on first load.
            value = blend_percents.get(color, settings.get("blend_percent", 100))
            percent = value if type(value) is int and 0 <= value <= 100 else 100
            slider.blockSignals(True)
            slider.setValue(percent)
            slider.blockSignals(False)
            self.mask_blend_values[color].setText(f"{percent}%")
        self.settings_changed.emit()

    def apply_settings(self, settings):
        settings = validate_settings(settings)
        # Do not let intermediate slider signals enforce old bounds during reload.
        for color, rows in self.rows.items():
            combo = self.color_space_combos[color]
            combo.blockSignals(True)
            combo.setCurrentIndex(combo.findData(settings["colors"][color]["color_space"]))
            combo.blockSignals(False)
            self._update_color_range_visibility(color)
            for key, row in rows.items():
                row.blockSignals(True)
                row.set_value(settings["colors"][color][key])
                row.blockSignals(False)
        self.settings_changed.emit()
