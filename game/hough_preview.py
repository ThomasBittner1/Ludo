"""Detect dice pips in the selected bowl region, with optional calibration controls."""

import dataclasses
import time

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets


# A camera stall must not count toward continuous visibility.
MAX_FRAME_GAP_SECONDS = 0.5


@dataclasses.dataclass
class _DotTrack:
    circle: numpy.ndarray
    image_center: numpy.ndarray
    first_seen_seconds: float
    last_seen_seconds: float
    confirmed: bool = False
    visible: bool = True


class _PreviewImage(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.source = QtGui.QPixmap()
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(1, 1)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setStyleSheet("background: black;")

    def show_image(self, image):
        height, width = image.shape[:2]
        image_format = QtGui.QImage.Format_Grayscale8 if image.ndim == 2 else QtGui.QImage.Format_BGR888
        qimage = QtGui.QImage(image.data, width, height, image.strides[0], image_format)
        self.source = QtGui.QPixmap.fromImage(qimage.copy())
        self.update_pixmap()

    def update_pixmap(self):
        if not self.source.isNull():
            self.setPixmap(self.source.scaled(self.size(), QtCore.Qt.KeepAspectRatio,
                                             QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_pixmap()


class _PreviewWindow(QtWidgets.QWidget):
    def __init__(self, title, parent=None, *, show_preview=True):
        super().__init__(parent, QtCore.Qt.Window)
        self.setAttribute(QtCore.Qt.WA_QuitOnClose, False)
        self.setWindowTitle(title)
        self.resize(600, 500)
        layout = QtWidgets.QVBoxLayout(self)
        self.controls = QtWidgets.QFormLayout()
        layout.addLayout(self.controls)
        self.image = _PreviewImage()
        layout.addWidget(self.image, 1)
        if show_preview:
            self.show()

    def add_slider(self, label, value, maximum, callback):
        row = QtWidgets.QHBoxLayout()
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setRange(0, maximum)
        slider.setValue(value)
        number = QtWidgets.QSpinBox()
        number.setRange(0, maximum)
        number.setValue(value)
        slider.valueChanged.connect(number.setValue)
        number.valueChanged.connect(slider.setValue)
        slider.valueChanged.connect(callback)
        row.addWidget(slider, 1)
        row.addWidget(number)
        self.controls.addRow(label, row)
        return slider

    def show_image(self, image):
        self.image.show_image(image)


def crop_rectangle(frame, points, reference_size, mask_points=None):
    """Return a masked color crop, its mask, and the frame-to-crop transform."""
    if len(points) != 4:
        return None
    scale = (numpy.asarray(frame.shape[1::-1], dtype=numpy.float32)
             / numpy.asarray(reference_size, dtype=numpy.float32))
    corners = (numpy.asarray(points, dtype=numpy.float32) + 0.5) * scale - 0.5
    if not numpy.isfinite(corners).all() or not cv2.isContourConvex(corners) or cv2.contourArea(corners) < 4:
        return None
    width = round(max(numpy.linalg.norm(corners[1] - corners[0]), numpy.linalg.norm(corners[2] - corners[3]))) + 1
    height = round(max(numpy.linalg.norm(corners[3] - corners[0]), numpy.linalg.norm(corners[2] - corners[1]))) + 1
    if min(width, height) < 2:
        return None
    target = numpy.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=numpy.float32)
    transform = cv2.getPerspectiveTransform(corners, target)
    mask = numpy.full((height, width), 255, dtype=numpy.uint8)
    if mask_points is not None:
        boundary = numpy.asarray(mask_points, dtype=numpy.float32)
        if (boundary.ndim != 2 or boundary.shape[1] != 2 or len(boundary) < 3
                or not numpy.isfinite(boundary).all()):
            return None
        boundary = (boundary + 0.5) * scale - 0.5
        boundary = cv2.perspectiveTransform(boundary.reshape(-1, 1, 2), transform)
        if not numpy.isfinite(boundary).all() or cv2.contourArea(boundary) < 1:
            return None
        mask.fill(0)
        cv2.fillPoly(mask, [boundary.round().astype(numpy.int32)], 255)
        if not mask.any():
            return None
    crop = cv2.warpPerspective(frame, transform, (width, height))
    return cv2.bitwise_and(crop, crop, mask=mask), mask, transform


def detect_circles(crop, blur, distance, edge, votes, min_radius, max_radius, mask=None):
    if mask is not None:
        crop = cv2.bitwise_and(crop, crop, mask=mask)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if blur:
        kernel = 2 * blur + 1
        gray = cv2.GaussianBlur(gray, (kernel, kernel), 0)
    if mask is not None:
        gray = cv2.bitwise_and(gray, gray, mask=mask)
    minimum, maximum = sorted((max(1, min_radius), max(1, max_radius)))
    # Hough performs edge detection internally on the grayscale image.
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1, minDist=max(1, distance),
        param1=max(1, edge), param2=max(1, votes),
        minRadius=minimum, maxRadius=max(minimum + 1, maximum))
    return gray, numpy.empty((0, 3), dtype=float) if circles is None else circles[0]


def filter_circles_hsv(crop, circles, min_h, max_h, min_s, max_s, min_v, max_v,
                       circle_average=False):
    """Keep candidates whose center or filled-circle mean HSV is within the bounds."""
    circles = numpy.asarray(circles)
    if not len(circles):
        return circles
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    minimum = numpy.array([min_h, min_s, min_v])
    maximum = numpy.array([max_h, max_s, max_v])
    accepted = numpy.zeros(len(circles), dtype=bool)
    for index, (x, y, radius) in enumerate(circles):
        if not numpy.isfinite([x, y, radius]).all() or radius <= 0:
            continue
        if circle_average:
            left = max(0, int(numpy.ceil(x - radius)))
            right = min(width, int(numpy.floor(x + radius)) + 1)
            top = max(0, int(numpy.ceil(y - radius)))
            bottom = min(height, int(numpy.floor(y + radius)) + 1)
            if left >= right or top >= bottom:
                continue
            rows, columns = numpy.ogrid[top:bottom, left:right]
            mask = (columns - x) ** 2 + (rows - y) ** 2 <= radius ** 2
            if not mask.any():
                continue
            value = hsv[top:bottom, left:right][mask].mean(axis=0)
        else:
            if not (0 <= x < width and 0 <= y < height):
                continue
            center_x, center_y = numpy.rint([x, y]).astype(int)
            center_x, center_y = min(center_x, width - 1), min(center_y, height - 1)
            value = hsv[center_y, center_x]
        accepted[index] = numpy.all((minimum <= value) & (value <= maximum))
    return circles[accepted]


class HoughPreview:
    GRAY_WINDOW = "Dice - Hough grayscale"
    CIRCLE_WINDOW = "Dice - Hough circles"
    SLIDER_CONTROLS = (
        (GRAY_WINDOW, "Blur radius (0=off)", "blur", 10),
        (CIRCLE_WINDOW, "Min center distance (px)", "distance", 100),
        (CIRCLE_WINDOW, "Canny high threshold", "edge", 500),
        (CIRCLE_WINDOW, "Circle votes (lower=more)", "votes", 100),
        (CIRCLE_WINDOW, "Min radius (px)", "min_radius", 100),
        (CIRCLE_WINDOW, "Max radius (px)", "max_radius", 100),
        (CIRCLE_WINDOW, "Appear time (ms)", "appear_time_ms", 5000),
        (CIRCLE_WINDOW, "Disappear time (ms)", "disappear_time_ms", 2000),
        (CIRCLE_WINDOW, "Match distance (image px)", "match_distance_px", 50),
        (CIRCLE_WINDOW, "Min H (0-179)", "min_h", 179),
        (CIRCLE_WINDOW, "Max H (0-179)", "max_h", 179),
        (CIRCLE_WINDOW, "Min S (0-255)", "min_s", 255),
        (CIRCLE_WINDOW, "Max S (0-255)", "max_s", 255),
        (CIRCLE_WINDOW, "Min V (0-255)", "min_v", 255),
        (CIRCLE_WINDOW, "Max V (0-255)", "max_v", 255),
    )

    def __init__(self, parent=None, *, show_preview=True, create_controls=True):
        self.settings = {"blur": 1, "distance": 8, "edge": 100, "votes": 8,
                         "min_radius": 2, "max_radius": 15,
                         "min_h": 0, "max_h": 179, "min_s": 0, "max_s": 255,
                         "min_v": 0, "max_v": 255, "circle_average": False,
                         "appear_time_ms": 400, "disappear_time_ms": 150, "match_distance_px": 4}
        self.sliders = {}
        self.checkboxes = {}
        self.windows = {}
        self.show_preview = show_preview and create_controls
        self.dirty = True
        self.frame = None
        self.region = None
        self.gray = None
        self.circles = numpy.empty((0, 3), dtype=float)
        self.center = None
        self.inverse_transform = None
        self.circle_contours = []
        self.dot_tracks = []
        self.last_frame_seconds = None
        if not create_controls:
            return
        self.windows = {name: _PreviewWindow(name, parent, show_preview=show_preview)
                        for name in (self.GRAY_WINDOW, self.CIRCLE_WINDOW)}
        for window, label, key, maximum in self.SLIDER_CONTROLS:
            self.sliders[key] = self.windows[window].add_slider(
                label, self.settings[key], maximum,
                lambda value, key=key: self.set_setting(key, value))
        circle_window = self.windows[self.CIRCLE_WINDOW]
        checkbox = QtWidgets.QCheckBox("Circle average (unchecked: center pixel)")
        checkbox.setChecked(self.settings["circle_average"])
        checkbox.toggled.connect(lambda checked: self.set_setting("circle_average", checked))
        circle_window.controls.addRow("HSV sampling", checkbox)
        self.checkboxes = {"circle_average": checkbox}
        self.sliders["appear_time_ms"].setToolTip(
            "A new dot must be detected in every new frame for this long. Zero accepts it immediately.")
        self.sliders["disappear_time_ms"].setToolTip(
            "Keep a confirmed dot's outline this long after it disappears. Missing dots do not set the roll position.")
        self.sliders["match_distance_px"].setToolTip(
            "Maximum distance between the same dot's centers in consecutive camera images.")
        circle_window.resize(600, 850)

    def apply_settings(self, saved):
        """Validate saved detector settings before applying them with or without controls."""
        values = {}
        for _window, _label, key, maximum in self.SLIDER_CONTROLS:
            value = saved.get(key, self.settings[key])
            if type(value) is not int or not 0 <= value <= maximum:
                raise ValueError(f"Invalid hough.{key} slider value: {value!r}")
            values[key] = value
        value = saved.get("circle_average", self.settings["circle_average"])
        if type(value) is not bool:
            raise ValueError(f"Invalid hough.circle_average checkbox value: {value!r}")
        values["circle_average"] = value
        self.settings.update(values)
        for key, slider in self.sliders.items():
            slider.setValue(values[key])
        for key, checkbox in self.checkboxes.items():
            checkbox.setChecked(values[key])
        self.reset_tracking()

    def set_setting(self, key, value):
        self.settings[key] = value
        self.reset_tracking()

    def reset_tracking(self):
        self.dot_tracks.clear()
        self.last_frame_seconds = None
        self.circles = numpy.empty((0, 3), dtype=float)
        self.center = None
        self.circle_contours = []
        self.dirty = True

    def update_dot_tracks(self, circles, image_centers, now_seconds):
        # Match one detection to one track, nearest first, in the original camera image.
        pairs = sorted((float(numpy.linalg.norm(track.image_center - center)), track_index, circle_index)
                       for track_index, track in enumerate(self.dot_tracks)
                       for circle_index, center in enumerate(image_centers))
        matched_tracks, matched_circles = set(), set()
        for track in self.dot_tracks:
            track.visible = False
        for distance, track_index, circle_index in pairs:
            if distance > self.settings["match_distance_px"]:
                break
            if track_index in matched_tracks or circle_index in matched_circles:
                continue
            track = self.dot_tracks[track_index]
            track.circle = circles[circle_index].copy()
            track.image_center = image_centers[circle_index].copy()
            track.last_seen_seconds = now_seconds
            track.visible = True
            track.confirmed |= now_seconds - track.first_seen_seconds >= self.settings["appear_time_ms"] / 1000
            matched_tracks.add(track_index)
            matched_circles.add(circle_index)
        for index, circle in enumerate(circles):
            if index not in matched_circles:
                self.dot_tracks.append(_DotTrack(
                    circle.copy(), image_centers[index].copy(), now_seconds, now_seconds,
                    confirmed=self.settings["appear_time_ms"] == 0))
        # An unconfirmed dot loses all progress on its first missed frame.
        self.dot_tracks = [track for track in self.dot_tracks
                           if track.visible or (track.confirmed and
                               now_seconds - track.last_seen_seconds < self.settings["disappear_time_ms"] / 1000)]

    def update(self, frame, points, reference_size, mask_points=None):
        now_seconds = time.monotonic()
        new_frame = frame is not self.frame
        if self.last_frame_seconds is not None and now_seconds - self.last_frame_seconds > MAX_FRAME_GAP_SECONDS:
            self.reset_tracking()
        if new_frame and frame is not None:
            if self.frame is not None and frame.shape != self.frame.shape:
                self.reset_tracking()
            self.last_frame_seconds = now_seconds
        # Expire missing confirmed dots even when the camera image has not changed.
        tracks_before = len(self.dot_tracks)
        self.dot_tracks = [track for track in self.dot_tracks
                           if track.visible or
                           now_seconds - track.last_seen_seconds < self.settings["disappear_time_ms"] / 1000]
        region = (tuple(tuple(point) for point in points), tuple(reference_size),
                  None if mask_points is None else tuple(tuple(point) for point in mask_points))
        if not new_frame and region == self.region and not self.dirty and len(self.dot_tracks) == tracks_before:
            return False
        self.frame, self.region, self.dirty = frame, region, False
        self.circles = numpy.empty((0, 3), dtype=float)
        self.center = None
        self.inverse_transform = None
        self.circle_contours = []
        region_crop = (None if frame is None else
                       crop_rectangle(frame, points, reference_size, mask_points))
        if region_crop is None:
            self.reset_tracking()
            self.dirty = False
            self.gray = None
            if self.show_preview:
                gray = numpy.zeros((200, 500), dtype=numpy.uint8)
                message = "Waiting for camera frame" if frame is None else "Draw circle > bowl_tip"
                cv2.putText(gray, message, (15, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 1, cv2.LINE_AA)
                self.windows[self.GRAY_WINDOW].show_image(gray)
                self.windows[self.CIRCLE_WINDOW].show_image(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        else:
            crop, mask, transform = region_crop
            gray, circles = detect_circles(
                crop, mask=mask, **{key: self.settings[key] for key in
                         ("blur", "distance", "edge", "votes", "min_radius", "max_radius")})
            circles = filter_circles_hsv(
                crop, circles, **{key: self.settings[key] for key in
                                  ("min_h", "max_h", "min_s", "max_s", "min_v", "max_v", "circle_average")})
            self.gray = gray
            self.inverse_transform = numpy.linalg.inv(transform)
            if new_frame:
                image_centers = cv2.perspectiveTransform(
                    circles[:, :2].reshape(-1, 1, 2), self.inverse_transform).reshape(-1, 2) if len(circles) else []
                self.update_dot_tracks(circles, image_centers, now_seconds)
            confirmed = [track for track in self.dot_tracks if track.confirmed]
            self.circles = numpy.asarray([track.circle for track in confirmed], dtype=float).reshape(-1, 3)
            visible_circles = numpy.asarray(
                [track.circle for track in confirmed if track.visible], dtype=float).reshape(-1, 3)
            if len(visible_circles):
                # Only currently observed, confirmed dots contribute to the roll position.
                center = cv2.perspectiveTransform(
                    visible_circles[:, :2].mean(axis=0).reshape(1, 1, 2), self.inverse_transform)[0, 0]
                if numpy.isfinite(center).all():
                    self.center = tuple(float(value) for value in center)
            angles = numpy.linspace(0, 2 * numpy.pi, 64, endpoint=False)
            unit_circle = numpy.column_stack((numpy.cos(angles), numpy.sin(angles)))
            for x, y, radius in self.circles:
                contour = cv2.perspectiveTransform(
                    (unit_circle * radius + [x, y]).reshape(-1, 1, 2), self.inverse_transform)
                if numpy.isfinite(contour).all() and numpy.abs(contour).max() < 1e8:
                    self.circle_contours.append(contour)
            if self.show_preview:
                overlay = crop.copy()
                # Yellow shows raw candidates for tuning; green shows accepted dots.
                for x, y, radius in numpy.rint(circles).astype(int):
                    cv2.circle(overlay, (x, y), radius, (0, 255, 255), 1, cv2.LINE_AA)
                for index, (x, y, radius) in enumerate(numpy.rint(self.circles).astype(int), 1):
                    cv2.circle(overlay, (x, y), radius, (0, 255, 0), 1, cv2.LINE_AA)
                    cv2.circle(overlay, (x, y), 1, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.putText(overlay, str(index), (x + radius + 2, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
                overlay = cv2.bitwise_and(overlay, overlay, mask=mask)
                label = f"Candidates: {len(circles)} | Confirmed dots: {len(self.circles)}"
                (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(overlay, (4, 22 - height - 4), (12 + width, 26 + baseline), (0, 0, 0), -1)
                cv2.putText(overlay, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 255, 255), 1, cv2.LINE_AA)
                self.windows[self.GRAY_WINDOW].show_image(gray)
                self.windows[self.CIRCLE_WINDOW].show_image(overlay)
        return True

    def draw_circles(self, image):
        """Draw accepted crop circles back onto their original camera positions."""
        for contour in self.circle_contours:
            cv2.polylines(image, [contour.round().astype(numpy.int32)], True,
                          (0, 0, 255), 2, cv2.LINE_AA)

    def close(self):
        for window in self.windows.values():
            window.close()
