"""Calibrate the iPhone stream: Space captures a chessboard view; C saves calibration."""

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
import camera_calibration
import preview_dialog


CAMERA_URL = "http://192.168.178.104:8080/mjpeg"  # iPhone's MJPEG address; defaults to the dice camera.
MIN_VIEWS = 10
PREVIEW_JSON = pathlib.Path(__file__).with_name("_camera_calibration_preview.json")


def find_corners(frame, pattern_size):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, pattern_size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    if not found:
        return None
    refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                              (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))
    return refined.reshape(-1, 1, 2)


def calibrate_views(views, image_size, pattern_size, square_mm):
    if len(views) < MIN_VIEWS:
        raise ValueError(f"Record at least {MIN_VIEWS} different views first.")
    views = [numpy.asarray(view, dtype=numpy.float32).reshape(-1, 1, 2) for view in views]
    objects = numpy.zeros((pattern_size[0] * pattern_size[1], 3), dtype=numpy.float32)
    objects[:, :2] = numpy.mgrid[:pattern_size[0], :pattern_size[1]].T.reshape(-1, 2) * (square_mm / 1000)
    rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
        [objects.copy() for _ in views], views, image_size, None, None)
    errors = []
    for corners, rotation, translation in zip(views, rotations, translations):
        projected, _ = cv2.projectPoints(objects, rotation, translation, matrix, distortion)
        errors.append(float(numpy.sqrt(numpy.mean(numpy.sum(
            (projected.reshape(-1, 2) - corners.reshape(-1, 2)) ** 2, axis=1)))))
    if (not numpy.isfinite(rms) or not numpy.isfinite(matrix).all()
            or not numpy.isfinite(distortion).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0):
        raise ValueError("Calibration failed. Record more varied, tilted views.")
    return {"image_size": list(image_size), "camera_matrix": matrix.tolist(),
            "distortion_coefficients": distortion.reshape(-1).tolist(),
            "rms_reprojection_error": float(rms), "per_view_errors": errors,
            "pattern_size": list(pattern_size), "square_size_mm": square_mm, "view_count": len(views)}


class CalibrationWindow(preview_dialog.PreviewWindow):
    def __init__(self, source):
        super().__init__("Camera calibration", PREVIEW_JSON)
        self.source = source
        self.sequence = 0
        self.frame = self.corners = self.image_size = None
        self.views = []
        self.last_frame_at = 0.0
        self.future = None
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        settings = QtWidgets.QHBoxLayout()
        self.columns, self.rows = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for field, value in ((self.columns, 9), (self.rows, 6)):
            field.setRange(3, 30)
            field.setValue(value)
            field.valueChanged.connect(self.clear_detection)
        self.square = QtWidgets.QDoubleSpinBox()
        self.square.setRange(0.1, 1000)
        self.square.setValue(25)
        self.square.setSuffix(" mm")
        for label, field in (("Inner columns", self.columns), ("Inner rows", self.rows), ("Square size", self.square)):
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
        self.result = QtWidgets.QLabel("Recorded views: 0 | Waiting for camera…")
        self.result.setWordWrap(True)
        self.result.setMargin(8)
        self.controls_layout.addWidget(self.result)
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
        return self.columns.value(), self.rows.value()

    def clear_detection(self):
        self.corners = None
        self.sequence = 0

    def clear_views(self):
        if self.future is not None:
            return
        self.views.clear()
        for field in (self.columns, self.rows, self.square):
            field.setEnabled(True)
        self.result.setText("Recorded views: 0")

    def capture(self):
        if self.future is not None:
            return
        if self.corners is None or time.monotonic() - self.last_frame_at > preview_dialog.MAX_FRAME_AGE:
            self.statusBar().showMessage("No complete chessboard detected. Check the inner corner counts.")
            return
        if any(min(float(numpy.sqrt(numpy.mean(numpy.sum((self.corners - view[::step]) ** 2, axis=2))))
                   for step in (1, -1)) < 10 * min(self.image_size) / 1080 for view in self.views):
            self.statusBar().showMessage("This view is too similar. Tilt or move the board before recording again.")
            return
        self.views.append(self.corners.copy())
        for field in (self.columns, self.rows, self.square):
            field.setEnabled(False)
        self.result.setText(f"Recorded views: {len(self.views)} | Minimum: {MIN_VIEWS}; aim for 15–25 varied views.")
        self.statusBar().showMessage("View recorded. Move or tilt the board for the next view.")

    def calibrate(self):
        if self.future is not None:
            return
        if len(self.views) < MIN_VIEWS:
            self.statusBar().showMessage(f"Record at least {MIN_VIEWS} different views first.")
            return
        self.future = self.executor.submit(calibrate_views, [view.copy() for view in self.views],
                                           self.image_size, self.pattern_size(), self.square.value())
        self.result.setText("Calibrating…")

    def tick(self):
        try:
            if self.future is not None:
                if self.future.done():
                    future, self.future = self.future, None
                    data = future.result()
                    camera_calibration.save(data)
                    self.result.setText(
                        f"Saved {camera_calibration.CALIBRATION_FILE.name} | {len(self.views)} views | "
                        f"RMS: {data['rms_reprojection_error']:.3f} px | "
                        f"Worst view: {max(data['per_view_errors']):.3f} px. Restart Dice/Game to load it.")
                return
            sample = self.source.latest(after_sequence=self.sequence)
            if sample is None:
                if time.monotonic() - self.last_frame_at > preview_dialog.MAX_FRAME_AGE:
                    self.corners = None
                return
            self.sequence = sample.sequence
            self.last_frame_at = time.monotonic()
            self.frame = sample.image
            size = self.frame.shape[1::-1]
            if self.image_size is not None and size != self.image_size:
                self.clear_views()
                self.statusBar().showMessage("Stream size changed; captured views were cleared.")
            self.image_size = size
            self.corners = find_corners(self.frame, self.pattern_size())
            preview = self.frame.copy()
            if self.corners is not None:
                cv2.drawChessboardCorners(preview, self.pattern_size(), self.corners, True)
            self.show_frame(preview)
            self.setWindowTitle("Camera calibration | " + ("Board detected" if self.corners is not None else "Searching for board"))
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.statusBar().showMessage(str(error))
            self.result.setText(f"Calibration not saved: {error}")

    def closeEvent(self, event):
        self.timer.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = preview_dialog.create_application()
    with preview_dialog.VideoSource(CAMERA_URL) as source:
        window = CalibrationWindow(source)
        window.show()
        return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
