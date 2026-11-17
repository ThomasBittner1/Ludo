"""Detect colored pieces and their base centres using the calibrated piece settings."""

import json
import math
import dataclasses
import pathlib

import cv2
import numpy


COLOR_SETTINGS = json.loads(
    pathlib.Path(__file__).resolve().parent.joinpath("setup", "pieces_colors.json").read_text(encoding="utf-8")
)["colors"]


def _color_contours(hsv, values, region):
    """Return the cleaned HSV mask and accepted external contours."""
    lower = (values["h_min"], values["s_min"], values["v_min"])
    upper = (values["h_max"], values["s_max"], values["v_max"])
    if lower[0] <= upper[0]:
        mask = cv2.inRange(hsv, lower, upper)
    else:
        low_red = cv2.inRange(hsv, (0, *lower[1:]), upper)
        high_red = cv2.inRange(hsv, lower, (179, *upper[1:]))
        mask = cv2.bitwise_or(low_red, high_red)

    for key, operation in (
        ("opening_radius", cv2.MORPH_OPEN), ("closing_radius", cv2.MORPH_CLOSE),
    ):
        radius = values[key]
        if radius:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            mask = cv2.morphologyEx(mask, operation, kernel)
    mask = cv2.medianBlur(mask, values["blur_kernel"])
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
    return RectangleMeasurement(width, height, base_edge)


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


@dataclasses.dataclass(frozen=True)
class Piece:
    color: str
    contour: numpy.ndarray
    center: numpy.ndarray


def detect_pieces(frame, rectangle, colors):
    """Return pieces of the requested colors, in original camera-frame coordinates."""
    if rectangle is None:
        return []
    region = numpy.zeros(frame.shape[:2], numpy.uint8)
    cv2.fillConvexPoly(region, numpy.asarray(rectangle).round().astype(numpy.int32), 255)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    pieces = []
    for color in colors:
        values = COLOR_SETTINGS[color]
        mask, contours = _color_contours(hsv, values, region)
        for contour in contours:
            axis = fit_symmetry_axis(contour, values)
            if axis is None:
                continue
            bounds = fit_symmetry_rectangle(contour, axis)
            if bounds is None:
                continue
            measurement = measure_rectangle(bounds, contour, mask)
            if measurement is None:
                continue
            center = estimate_base_center(axis, measurement, values["base_offset_percent"])
            if center is not None:
                pieces.append(Piece(color, contour, center))
    return pieces
