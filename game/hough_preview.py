"""Find a stable yellow die, then detect black pips inside its filled outline."""

import collections
import time

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets


# A camera stall must not count toward continuous visibility.
MAX_FRAME_GAP_SECONDS = 0.5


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
    def __init__(self, title, parent=None, *, show_preview=True, create_image=True):
        super().__init__(parent, QtCore.Qt.Window)
        self.setAttribute(QtCore.Qt.WA_QuitOnClose, False)
        self.setWindowTitle(title)
        self.resize(600, 500)
        layout = QtWidgets.QVBoxLayout(self)
        self.controls = QtWidgets.QFormLayout()
        layout.addLayout(self.controls)
        self.image = None
        if create_image:
            self.image = _PreviewImage()
            layout.addWidget(self.image, 1)
        else:  # Tabs containing only controls keep those controls at the top.
            layout.addStretch()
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


def crop_rectangle(frame, points, reference_size, mask_points=None, *, output_size=None):
    """Return a masked color crop, its mask, and the frame-to-crop transform."""
    result = None
    if len(points) == 4:
        image_scale_xy = (numpy.asarray(frame.shape[1::-1], dtype=numpy.float32)
                          / numpy.asarray(reference_size, dtype=numpy.float32))
        corners_px = (numpy.asarray(points, dtype=numpy.float32) + 0.5) * image_scale_xy - 0.5
        if numpy.isfinite(corners_px).all() and cv2.isContourConvex(corners_px) and cv2.contourArea(corners_px) >= 4:
            crop_width_px = round(max(numpy.linalg.norm(corners_px[1] - corners_px[0]),
                                      numpy.linalg.norm(corners_px[2] - corners_px[3]))) + 1
            crop_height_px = round(max(numpy.linalg.norm(corners_px[3] - corners_px[0]),
                                       numpy.linalg.norm(corners_px[2] - corners_px[1]))) + 1
            if output_size is not None:
                crop_width_px, crop_height_px = output_size
            if min(crop_width_px, crop_height_px) >= 2:
                target_corners_px = numpy.array([[0, 0], [crop_width_px - 1, 0],
                                                [crop_width_px - 1, crop_height_px - 1], [0, crop_height_px - 1]],
                                               dtype=numpy.float32)
                image_to_crop_transform = cv2.getPerspectiveTransform(corners_px, target_corners_px)
                crop_mask = numpy.full((crop_height_px, crop_width_px), 255, dtype=numpy.uint8)
                mask_is_valid = True
                if mask_points is not None:
                    boundary_px = numpy.asarray(mask_points, dtype=numpy.float32)
                    if (boundary_px.ndim == 2 and boundary_px.shape[1] == 2 and len(boundary_px) >= 3
                            and numpy.isfinite(boundary_px).all()):
                        boundary_px = (boundary_px + 0.5) * image_scale_xy - 0.5
                        boundary_px = cv2.perspectiveTransform(boundary_px.reshape(-1, 1, 2), image_to_crop_transform)
                        if numpy.isfinite(boundary_px).all() and cv2.contourArea(boundary_px) >= 1:
                            crop_mask.fill(0)
                            cv2.fillPoly(crop_mask, [boundary_px.round().astype(numpy.int32)], 255)
                            mask_is_valid = bool(crop_mask.any())
                        else:  # The transformed mask has no usable area.
                            mask_is_valid = False
                    else:  # The mask needs at least three finite XY points.
                        mask_is_valid = False
                if mask_is_valid:
                    color_crop = cv2.warpPerspective(frame, image_to_crop_transform, (crop_width_px, crop_height_px))
                    result = cv2.bitwise_and(color_crop, color_crop, mask=crop_mask), crop_mask, image_to_crop_transform
    return result


def detect_circles(crop, blur, distance, edge, votes, min_radius, max_radius, mask=None):
    if mask is not None:
        crop = cv2.bitwise_and(crop, crop, mask=mask)
    grayscale_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if blur:
        kernel = 2 * blur + 1
        grayscale_crop = cv2.GaussianBlur(grayscale_crop, (kernel, kernel), 0)
    if mask is not None:
        grayscale_crop = cv2.bitwise_and(grayscale_crop, grayscale_crop, mask=mask)
    minimum_radius_px, maximum_radius_px = sorted((max(1, min_radius), max(1, max_radius)))
    # Hough performs edge detection internally on the grayscale image.
    circles = cv2.HoughCircles(
        grayscale_crop, cv2.HOUGH_GRADIENT, dp=1, minDist=max(1, distance),
        param1=max(1, edge), param2=max(1, votes),
        minRadius=minimum_radius_px, maxRadius=max(minimum_radius_px + 1, maximum_radius_px))
    return grayscale_crop, numpy.empty((0, 3), dtype=float) if circles is None else circles[0]


def detect_yellow_blob(crop, region_mask, settings):
    """Fill the largest yellow outer contour so black pip holes belong to the die."""
    hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(hsv_crop,
        (settings["yellow_min_h"], settings["yellow_min_s"], settings["yellow_min_v"]),
        (settings["yellow_max_h"], settings["yellow_max_s"], settings["yellow_max_v"]))
    yellow_mask = cv2.bitwise_and(yellow_mask, region_mask)
    contours, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [contour for contour in contours
                if cv2.contourArea(contour) >= max(1, settings["yellow_min_area_px2"])]
    blob_mask = numpy.zeros_like(region_mask)
    if contours:
        cv2.drawContours(blob_mask, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
        blob_mask = cv2.bitwise_and(blob_mask, region_mask)
    return yellow_mask, blob_mask


def filter_circles_inside_mask(circles, mask):
    """Reject dark mask boundaries and circles extending outside the die."""
    bordered_mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    clearance_px = cv2.distanceTransform(bordered_mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    accepted_circles = []
    for circle in circles:
        if numpy.isfinite(circle).all() and circle[2] > 0:
            center_x_px, center_y_px = numpy.rint(circle[:2]).astype(int)
            if (0 <= center_y_px < mask.shape[0] and 0 <= center_x_px < mask.shape[1]
                    and clearance_px[center_y_px, center_x_px] >= circle[2]):
                accepted_circles.append(circle)
    return numpy.asarray(accepted_circles, dtype=float).reshape(-1, 3)


def filter_circles_hsv(crop, circles, min_h, max_h, min_s, max_s, min_v, max_v,
                       circle_average=False):
    """Keep candidates whose center or filled-circle mean HSV is within the bounds."""
    circles = numpy.asarray(circles)
    filtered_circles = circles
    if len(circles):
        hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        height, width = hsv_crop.shape[:2]
        minimum_hsv = numpy.array([min_h, min_s, min_v])
        maximum_hsv = numpy.array([max_h, max_s, max_v])
        accepted_circles = numpy.zeros(len(circles), dtype=bool)
        for index, (x, y, radius) in enumerate(circles):
            sampled_hsv = None
            if numpy.isfinite([x, y, radius]).all() and radius > 0:
                if circle_average:
                    left = max(0, int(numpy.ceil(x - radius)))
                    right = min(width, int(numpy.floor(x + radius)) + 1)
                    top = max(0, int(numpy.ceil(y - radius)))
                    bottom = min(height, int(numpy.floor(y + radius)) + 1)
                    if left < right and top < bottom:
                        rows, columns = numpy.ogrid[top:bottom, left:right]
                        circle_mask = (columns - x) ** 2 + (rows - y) ** 2 <= radius ** 2
                        if circle_mask.any():
                            sampled_hsv = hsv_crop[top:bottom, left:right][circle_mask].mean(axis=0)
                else:  # Sample just the circle's center pixel.
                    if 0 <= x < width and 0 <= y < height:
                        center_x, center_y = numpy.rint([x, y]).astype(int)
                        center_x, center_y = min(center_x, width - 1), min(center_y, height - 1)
                        sampled_hsv = hsv_crop[center_y, center_x]
                if sampled_hsv is not None:
                    accepted_circles[index] = numpy.all((minimum_hsv <= sampled_hsv) & (sampled_hsv <= maximum_hsv))
        filtered_circles = circles[accepted_circles]
    return filtered_circles


class HoughPreview:
    YELLOW_WINDOW = "Dice - Yellow blob"
    GRAY_WINDOW = "Dice - Hough grayscale"
    CIRCLE_WINDOW = "Dice - Hough circles"
    SLIDER_CONTROLS = (
        (YELLOW_WINDOW, "Yellow min H (0-179)", "yellow_min_h", 179),
        (YELLOW_WINDOW, "Yellow max H (0-179)", "yellow_max_h", 179),
        (YELLOW_WINDOW, "Yellow min S (0-255)", "yellow_min_s", 255),
        (YELLOW_WINDOW, "Yellow max S (0-255)", "yellow_max_s", 255),
        (YELLOW_WINDOW, "Yellow min V (0-255)", "yellow_min_v", 255),
        (YELLOW_WINDOW, "Yellow max V (0-255)", "yellow_max_v", 255),
        (YELLOW_WINDOW, "Minimum yellow area (px squared)", "yellow_min_area_px2", 20000),
        (YELLOW_WINDOW, "Blob unchanged time (ms)", "blob_stable_time_ms", 5000),
        (YELLOW_WINDOW, "Allowed blob change (%)", "blob_max_change_percent", 100),
        (GRAY_WINDOW, "Blur radius (0=off)", "blur", 10),
        (CIRCLE_WINDOW, "Count lookback (ms)", "dice_count_lookback_ms", 1000),
        (CIRCLE_WINDOW, "Min center distance (px)", "distance", 100),
        (CIRCLE_WINDOW, "Canny high threshold", "edge", 500),
        (CIRCLE_WINDOW, "Circle votes (lower=more)", "votes", 100),
        (CIRCLE_WINDOW, "Min radius (px)", "min_radius", 100),
        (CIRCLE_WINDOW, "Max radius (px)", "max_radius", 100),
        (CIRCLE_WINDOW, "Min H (0-179)", "min_h", 179),
        (CIRCLE_WINDOW, "Max H (0-179)", "max_h", 179),
        (CIRCLE_WINDOW, "Min S (0-255)", "min_s", 255),
        (CIRCLE_WINDOW, "Max S (0-255)", "max_s", 255),
        (CIRCLE_WINDOW, "Min V (0-255)", "min_v", 255),
        (CIRCLE_WINDOW, "Max V (0-255)", "max_v", 255),
    )

    def __init__(self, parent=None, *, show_preview=True, create_controls=True):
        self.settings = {"blur": 1, "distance": 8, "edge": 100, "votes": 8,
                         "min_radius": 2, "max_radius": 15, "dice_count_lookback_ms": 100,
                         "min_h": 0, "max_h": 179, "min_s": 0, "max_s": 255,
                         "min_v": 0, "max_v": 100, "circle_average": False,
                         "yellow_min_h": 20, "yellow_max_h": 40,
                         "yellow_min_s": 80, "yellow_max_s": 255,
                         "yellow_min_v": 70, "yellow_max_v": 255,
                         "yellow_min_area_px2": 100, "blob_stable_time_ms": 10,
                         "blob_max_change_percent": 5}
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
        self.blob_contours = []
        self.crop_size = None
        self.raw_circle_count = self.black_circle_count = self.inside_circle_count = 0
        self.last_frame_timestamp = None
        self.yellow_mask = None
        self.blob_mask = None
        self.blob_reference_mask = None
        self.blob_unchanged_since_timestamp = None
        self.blob_unchanged_seconds = 0.0
        self.blob_is_stable = False
        self.dice_observations = collections.deque()
        self.dice_count_window_start_timestamp = None
        self.filtered_dice_value = None
        if create_controls:
            self.windows = {name: _PreviewWindow(name, parent, show_preview=show_preview,
                                               create_image=name == self.GRAY_WINDOW)
                            for name in (self.YELLOW_WINDOW, self.GRAY_WINDOW, self.CIRCLE_WINDOW)}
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
            self.sliders["blob_stable_time_ms"].setToolTip(
                "Wait for the filled yellow outline to remain unchanged across new camera frames "
                "before detecting black pips.")
            self.sliders["blob_max_change_percent"].setToolTip(
                "Maximum changed area relative to the union of the current blob and its fixed reference. "
                "Zero requires identical outlines; a small allowance tolerates camera noise.")
            self.sliders["dice_count_lookback_ms"].setToolTip(
                "Use the most frequent pip count in this window of new camera frames. "
                "100 ms = 0.1 seconds. The first result waits for one window; zero uses the current frame.")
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
        self.last_frame_timestamp = None
        self.circles = numpy.empty((0, 3), dtype=float)
        self.circle_contours = []
        self.blob_contours = []
        self.crop_size = None
        self.raw_circle_count = self.black_circle_count = self.inside_circle_count = 0
        self.yellow_mask = None
        self.blob_mask = None
        self.blob_reference_mask = None
        self.blob_unchanged_since_timestamp = None
        self.blob_unchanged_seconds = 0.0
        self.blob_is_stable = False
        self.reset_dice_observations()
        self.dirty = True

    def reset_dice_observations(self):
        self.dice_observations.clear()
        self.dice_count_window_start_timestamp = None
        self.filtered_dice_value = None
        self.center = None

    def update_dice_observation(self, detected_dot_count, observed_dice_center_px, observation_timestamp):
        """Vote on counts and select the newest matching frame's median position."""
        lookback_seconds = self.settings["dice_count_lookback_ms"] / 1000
        observation_cutoff_timestamp = observation_timestamp - lookback_seconds
        if self.dice_count_window_start_timestamp is None:
            self.dice_count_window_start_timestamp = observation_timestamp
        while (self.dice_observations
               and self.dice_observations[0][0] < observation_cutoff_timestamp):
            self.dice_observations.popleft()
        self.dice_observations.append((observation_timestamp, detected_dot_count, observed_dice_center_px))
        count_frequencies = collections.Counter(dot_count for _timestamp, dot_count, _center_px in self.dice_observations)
        highest_frequency = max(count_frequencies.values())
        if (self.filtered_dice_value is not None
                and count_frequencies[self.filtered_dice_value] == highest_frequency):
            candidate_dice_value = self.filtered_dice_value
        else:  # Prefer the newest tied count when there is no previous winning count to keep.
            candidate_dice_value = next(dot_count for _timestamp, dot_count, _center_px in reversed(self.dice_observations)
                                        if count_frequencies[dot_count] == highest_frequency)
        if observation_timestamp - self.dice_count_window_start_timestamp >= lookback_seconds:
            self.filtered_dice_value = candidate_dice_value
            if 1 <= self.filtered_dice_value <= 6:
                self.center = next(center_px for _timestamp, dot_count, center_px in reversed(self.dice_observations)
                                   if dot_count == self.filtered_dice_value)
            else:  # An invalid winning count cannot provide a usable dice position.
                self.center = None

    def update_blob_stability(self, blob_mask, observation_timestamp):
        """Advance stability only when called for a new camera frame."""
        if blob_mask.any():
            matches_reference = False
            if self.blob_reference_mask is not None:
                intersection_area_px2 = cv2.countNonZero(cv2.bitwise_and(blob_mask, self.blob_reference_mask))
                union_area_px2 = cv2.countNonZero(cv2.bitwise_or(blob_mask, self.blob_reference_mask))
                changed_fraction = 1 - intersection_area_px2 / union_area_px2
                matches_reference = changed_fraction <= self.settings["blob_max_change_percent"] / 100
            if matches_reference:
                self.blob_unchanged_seconds = observation_timestamp - self.blob_unchanged_since_timestamp
                self.blob_is_stable = self.blob_unchanged_seconds >= self.settings["blob_stable_time_ms"] / 1000
            else:  # A new or moved die starts a new stability interval.
                self.blob_reference_mask = blob_mask.copy()
                self.blob_unchanged_since_timestamp = observation_timestamp
                self.blob_unchanged_seconds = 0.0
                self.blob_is_stable = False
        else:  # No yellow die is visible; discard the previous stability interval.
            self.blob_reference_mask = None
            self.blob_unchanged_since_timestamp = None
            self.blob_unchanged_seconds = 0.0
            self.blob_is_stable = False

    def update(self, frame, points, reference_size, mask_points=None, *, region_key=None, observation_timestamp=None):
        current_timestamp = time.monotonic() if observation_timestamp is None else float(observation_timestamp)
        if not numpy.isfinite(current_timestamp):
            raise ValueError("The dice observation timestamp must be finite.")
        has_new_frame = frame is not self.frame
        region_signature = ((tuple(tuple(point) for point in points), tuple(reference_size),
                  None if mask_points is None else tuple(tuple(point) for point in mask_points))
                  if region_key is None else (region_key, tuple(reference_size)))
        if self.region is not None and region_signature != self.region:
            self.reset_tracking()
        if (self.last_frame_timestamp is not None
                and (current_timestamp < self.last_frame_timestamp
                     or current_timestamp - self.last_frame_timestamp > MAX_FRAME_GAP_SECONDS)):
            self.reset_tracking()
        if has_new_frame and frame is not None:
            if self.frame is not None and frame.shape != self.frame.shape:
                self.reset_tracking()
            self.last_frame_timestamp = current_timestamp
        if not has_new_frame and region_signature == self.region and not self.dirty:
            return False
        else:  # The frame, region, or settings changed.
            self.frame, self.region, self.dirty = frame, region_signature, False
            self.circles = numpy.empty((0, 3), dtype=float)
            self.inverse_transform = None
            self.circle_contours = []
            self.blob_contours = []
            self.raw_circle_count = self.black_circle_count = self.inside_circle_count = 0
            region_crop = (None if frame is None else
                           crop_rectangle(frame, points, reference_size, mask_points, output_size=self.crop_size))
            if region_crop is not None:
                crop, mask, image_to_crop_transform = region_crop
                self.crop_size = mask.shape[1::-1]
                self.yellow_mask, self.blob_mask = detect_yellow_blob(crop, mask, self.settings)
                if has_new_frame:
                    self.update_blob_stability(self.blob_mask, current_timestamp)
                if self.blob_is_stable:
                    grayscale_crop, circles = detect_circles(
                        crop, mask=self.blob_mask, **{key: self.settings[key] for key in
                                 ("blur", "distance", "edge", "votes", "min_radius", "max_radius")})
                    self.raw_circle_count = len(circles)
                    circles = filter_circles_hsv(
                        crop, circles, **{key: self.settings[key] for key in
                                          ("min_h", "max_h", "min_s", "max_s", "min_v", "max_v", "circle_average")})
                    self.black_circle_count = len(circles)
                    circles = filter_circles_inside_mask(circles, self.blob_mask)
                    self.inside_circle_count = len(circles)
                else:  # Moving or missing yellow dice cannot produce pip readings.
                    self.reset_dice_observations()
                    grayscale_crop = cv2.bitwise_and(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), self.blob_mask)
                    circles = numpy.empty((0, 3), dtype=float)
                self.gray = grayscale_crop
                self.inverse_transform = numpy.linalg.inv(image_to_crop_transform)
                blob_contours, _ = cv2.findContours(self.blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in blob_contours:
                    image_contour = cv2.perspectiveTransform(contour.astype(numpy.float32), self.inverse_transform)
                    if numpy.isfinite(image_contour).all() and numpy.abs(image_contour).max() < 1e8:
                        self.blob_contours.append(image_contour)
                self.circles = circles
                if self.blob_is_stable and has_new_frame:
                    observed_dice_center_px = None
                    if len(circles):
                        # Save this frame's transformed median so a missing dot cannot shift the selected position.
                        projected_dice_center_px = cv2.perspectiveTransform(
                            numpy.median(circles[:, :2], axis=0).reshape(1, 1, 2), self.inverse_transform)[0, 0]
                        if numpy.isfinite(projected_dice_center_px).all():
                            observed_dice_center_px = tuple(float(coordinate_px) for coordinate_px in projected_dice_center_px)
                    self.update_dice_observation(len(circles), observed_dice_center_px, current_timestamp)
                angles = numpy.linspace(0, 2 * numpy.pi, 64, endpoint=False)
                unit_circle = numpy.column_stack((numpy.cos(angles), numpy.sin(angles)))
                for x, y, radius in circles:
                    contour = cv2.perspectiveTransform(
                        (unit_circle * radius + [x, y]).reshape(-1, 1, 2), self.inverse_transform)
                    if numpy.isfinite(contour).all() and numpy.abs(contour).max() < 1e8:
                        self.circle_contours.append(contour)
                if self.show_preview:
                    self.windows[self.GRAY_WINDOW].show_image(grayscale_crop)
            else:  # The camera frame or bowl region is unavailable.
                self.reset_tracking()
                self.dirty = False
                self.gray = None
                if self.show_preview:
                    grayscale_crop = numpy.zeros((200, 500), dtype=numpy.uint8)
                    message = "Waiting for camera frame" if frame is None else "Draw circle > bowl_tip"
                    cv2.putText(grayscale_crop, message, (15, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 1, cv2.LINE_AA)
                    self.windows[self.GRAY_WINDOW].show_image(grayscale_crop)
            return True

    def crop_dice_image(self, padding_px=3):
        """Copy the raw die image using the current silhouette in camera coordinates."""
        dice_image = None
        if self.frame is not None and self.blob_contours:
            dice_outline_px = numpy.concatenate(self.blob_contours).astype(numpy.float32)
            left_px, top_px, width_px, height_px = cv2.boundingRect(dice_outline_px)
            frame_height_px, frame_width_px = self.frame.shape[:2]
            right_px = min(frame_width_px, left_px + width_px + padding_px)
            bottom_px = min(frame_height_px, top_px + height_px + padding_px)
            left_px = max(0, left_px - padding_px)
            top_px = max(0, top_px - padding_px)
            if width_px > 0 and height_px > 0 and right_px > left_px and bottom_px > top_px:
                dice_image = self.frame[top_px:bottom_px, left_px:right_px].copy()
        return dice_image

    def draw_yellow_mask(self, image, blend_percent):
        """Blend the yellow HSV mask into the original camera coordinates."""
        if blend_percent > 0 and self.yellow_mask is not None and self.inverse_transform is not None:
            camera_mask = cv2.warpPerspective(
                self.yellow_mask, self.inverse_transform, image.shape[1::-1], flags=cv2.INTER_NEAREST)
            mask_preview = cv2.cvtColor(camera_mask, cv2.COLOR_GRAY2BGR)
            mask_opacity = blend_percent / 100.0
            cv2.addWeighted(image, 1 - mask_opacity, mask_preview, mask_opacity, 0, dst=image)

    def draw_circles(self, image):
        """Draw the currently detected pips in red."""
        for contour in self.circle_contours:
            cv2.polylines(image, [contour.round().astype(numpy.int32)], True,
                          (0, 0, 255), 1, cv2.LINE_AA)

    def draw_blob(self, image):
        """Draw the die silhouette even while it is waiting to become stable."""
        for contour in self.blob_contours:
            cv2.polylines(image, [contour.round().astype(numpy.int32)], True,
                          (255, 255, 0), 1, cv2.LINE_AA)

    def close(self):
        for window in self.windows.values():
            window.close()
