"""Calibrate the iPhone stream: Space captures a chessboard view; C saves calibration.

Run: python game/setup/camera_calibrate.py
"""

import concurrent.futures
import logging
import pathlib
import sys
import time

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import camera.camera_calibration
import camera.dice_window
import camera.preview_dialog


MIN_VIEWS = 10
WINDOW_SETTINGS_JSON = pathlib.Path(__file__).resolve().parents[1] / "config" / "ui" / "camera_calibration.json"


def find_corners(frame, pattern_size):
    grayscale_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        grayscale_frame, pattern_size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    if found:
        refined_corners_px = cv2.cornerSubPix(grayscale_frame, corners, (11, 11), (-1, -1),
                                  (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))
        return refined_corners_px.reshape(-1, 1, 2)
    else:  # The complete chessboard pattern was not detected.
        return None


def calibrate_views(views, image_size, pattern_size, square_mm):
    if len(views) < MIN_VIEWS:
        raise ValueError(f"Record at least {MIN_VIEWS} different views first.")
    views = [numpy.asarray(view, dtype=numpy.float32).reshape(-1, 1, 2) for view in views]
    chessboard_points_m = numpy.zeros((pattern_size[0] * pattern_size[1], 3), dtype=numpy.float32)
    chessboard_points_m[:, :2] = numpy.mgrid[:pattern_size[0], :pattern_size[1]].T.reshape(-1, 2) * (square_mm / 1000)
    rms_reprojection_error_px, camera_matrix, distortion, rotation_vectors, translation_vectors_m = cv2.calibrateCamera(
        [chessboard_points_m.copy() for _ in views], views, image_size, None, None)
    view_reprojection_errors_px = []
    for corners, rotation_vector, translation_vector_m in zip(views, rotation_vectors, translation_vectors_m):
        projected_corners_px, _ = cv2.projectPoints(chessboard_points_m, rotation_vector, translation_vector_m, camera_matrix, distortion)
        view_reprojection_errors_px.append(float(numpy.sqrt(numpy.mean(numpy.sum(
            (projected_corners_px.reshape(-1, 2) - corners.reshape(-1, 2)) ** 2, axis=1)))))
    if (not numpy.isfinite(rms_reprojection_error_px) or not numpy.isfinite(camera_matrix).all()
            or not numpy.isfinite(distortion).all() or camera_matrix[0, 0] <= 0 or camera_matrix[1, 1] <= 0):
        raise ValueError("Calibration failed. Record more varied, tilted views.")
    return {"image_size": list(image_size), "camera_matrix": camera_matrix.tolist(),
            "distortion_coefficients": distortion.reshape(-1).tolist(),
            "rms_reprojection_error": float(rms_reprojection_error_px), "per_view_errors": view_reprojection_errors_px,
            "pattern_size": list(pattern_size), "square_size_mm": square_mm, "view_count": len(views)}


class CalibrationWindow(camera.preview_dialog.PreviewWindow):
    def __init__(self, source):
        super().__init__("Camera calibration", WINDOW_SETTINGS_JSON)
        self.source = source
        self.sequence = 0
        self.frame = self.corners = self.image_size = None
        self.captured_views = []
        self.last_frame_received_timestamp = 0.0
        self.calibration_future = None
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        settings = QtWidgets.QHBoxLayout()
        self.pattern_columns_input, self.pattern_rows_input = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for field, value in ((self.pattern_columns_input, 9), (self.pattern_rows_input, 6)):
            field.setRange(3, 30)
            field.setValue(value)
            field.valueChanged.connect(self.clear_detection)
        self.square_size_input = QtWidgets.QDoubleSpinBox()
        self.square_size_input.setRange(0.1, 1000)
        self.square_size_input.setValue(25)
        self.square_size_input.setSuffix(" mm")
        for label, field in (("Inner columns", self.pattern_columns_input), ("Inner rows", self.pattern_rows_input), ("Square size", self.square_size_input)):
            settings.addWidget(QtWidgets.QLabel(label))
            settings.addWidget(field)
        reset = QtWidgets.QPushButton("Clear views")
        reset.setFocusPolicy(QtCore.Qt.NoFocus)
        reset.clicked.connect(self.clear_views)
        settings.addWidget(reset)
        settings.addStretch()
        self.controls_layout.addLayout(settings)
        instructions = QtWidgets.QLabel(
            "Space: record view | C: calibrate and save | Ctrl+ / Ctrl-: zoom | Q / Esc: quit\n"
            "Count INNER corners, not squares. Aim for 15–25 views: tilt in both directions, vary distance "
            "and cover the image edges. Keep the phone lens, zoom and stream mode fixed.")
        instructions.setWordWrap(True)
        instructions.setMargin(8)
        self.controls_layout.addWidget(instructions)
        self.calibration_status_label = QtWidgets.QLabel("Recorded views: 0 | Waiting for camera…")
        self.calibration_status_label.setWordWrap(True)
        self.calibration_status_label.setMargin(8)
        self.controls_layout.addWidget(self.calibration_status_label)
        for shortcut in self.shortcuts:
            if shortcut.key() == QtGui.QKeySequence("Space"):
                shortcut.activated.disconnect()
                shortcut.activated.connect(self.capture)
        shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("C"), self)
        shortcut.setAutoRepeat(False)
        shortcut.activated.connect(self.calibrate)
        self.shortcuts.append(shortcut)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(60)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def pattern_size(self):
        return self.pattern_columns_input.value(), self.pattern_rows_input.value()

    def clear_detection(self):
        self.corners = None
        self.sequence = 0

    def clear_views(self):
        if self.calibration_future is None:
            self.captured_views.clear()
            for field in (self.pattern_columns_input, self.pattern_rows_input, self.square_size_input):
                field.setEnabled(True)
            self.calibration_status_label.setText("Recorded views: 0")

    def capture(self):
        if self.calibration_future is None:
            if (self.corners is not None and
                    time.monotonic() - self.last_frame_received_timestamp <= camera.preview_dialog.MAX_FRAME_AGE_SECONDS):
                is_distinct_view = not any(
                    min(float(numpy.sqrt(numpy.mean(numpy.sum((self.corners - view[::step]) ** 2, axis=2))))
                        for step in (1, -1)) < 10 * min(self.image_size) / 1080
                    for view in self.captured_views)
                if is_distinct_view:
                    self.captured_views.append(self.corners.copy())
                    for field in (self.pattern_columns_input, self.pattern_rows_input, self.square_size_input):
                        field.setEnabled(False)
                    self.calibration_status_label.setText(
                        f"Recorded views: {len(self.captured_views)} | Minimum: {MIN_VIEWS}; aim for 15–25 varied views.")
                    self.statusBar().showMessage("View recorded. Move or tilt the board for the next view.")
                else:  # This view is too similar to a previously recorded view.
                    self.statusBar().showMessage("This view is too similar. Tilt or move the board before recording again.")
            else:  # The chessboard corners are missing or stale.
                self.statusBar().showMessage("No complete chessboard detected. Check the inner corner counts.")

    def calibrate(self):
        if self.calibration_future is None:
            if len(self.captured_views) >= MIN_VIEWS:
                self.calibration_future = self.executor.submit(calibrate_views, [view.copy() for view in self.captured_views],
                                                   self.image_size, self.pattern_size(), self.square_size_input.value())
                self.calibration_status_label.setText("Calibrating…")
            else:  # More distinct chessboard views are needed before calibration.
                self.statusBar().showMessage(f"Record at least {MIN_VIEWS} different views first.")

    def tick(self):
        try:
            if self.calibration_future is None:
                camera_frame = self.source.latest(after_sequence=self.sequence)
                if camera_frame is not None:
                    self.sequence = camera_frame.sequence
                    self.last_frame_received_timestamp = time.monotonic()
                    self.frame = camera_frame.image
                    frame_size = self.frame.shape[1::-1]
                    if self.image_size is not None and frame_size != self.image_size:
                        self.clear_views()
                        self.statusBar().showMessage("Stream size changed; captured views were cleared.")
                    self.image_size = frame_size
                    self.corners = find_corners(self.frame, self.pattern_size())
                    preview = self.frame.copy()
                    if self.corners is not None:
                        cv2.drawChessboardCorners(preview, self.pattern_size(), self.corners, True)
                    self.show_frame(preview)
                    self.setWindowTitle("Camera calibration | " + ("Board detected" if self.corners is not None else "Searching for board"))
                else:  # There is no new camera frame; discard stale detections.
                    if time.monotonic() - self.last_frame_received_timestamp > camera.preview_dialog.MAX_FRAME_AGE_SECONDS:
                        self.corners = None
            else:  # A calibration is running; handle its result when ready.
                if self.calibration_future.done():
                    completed_calibration_future, self.calibration_future = self.calibration_future, None
                    calibration_result = completed_calibration_future.result()
                    camera.camera_calibration.save(calibration_result)
                    self.calibration_status_label.setText(
                        f"Saved {camera.camera_calibration.CALIBRATION_FILE.name} | {len(self.captured_views)} views | "
                        f"RMS: {calibration_result['rms_reprojection_error']:.3f} px | "
                        f"Worst view: {max(calibration_result['per_view_errors']):.3f} px. Restart Dice/Game to load it.")
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.statusBar().showMessage(str(error))
            self.calibration_status_label.setText(f"Calibration not saved: {error}")

    def closeEvent(self, event):
        self.timer.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    application = camera.preview_dialog.create_application()
    with camera.preview_dialog.VideoSource(camera.dice_window.CAMERA_URL) as source:
        window = CalibrationWindow(source)
        window.show()
        return application.exec_()


if __name__ == "__main__":
    sys.exit(main())
