"""Show box ArUco markers and the estimated robot-base outline.

Run: python game/dice.py
"""

import json
import logging
import pathlib
import sys
import time

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import board_config
import iphone_camera
import preview_dialog
import rectangle_preview


DICE_JSON = pathlib.Path(__file__).resolve().parent / "_dice.json"
BOX_YAML = pathlib.Path(__file__).resolve().parent / "setup" / "box.yaml"
BOARD_YAML = BOX_YAML.with_name("board.yaml")
CAMERA_JSON = BOX_YAML.with_name("camera.json")


def camera_model(calibration, image_size):
    """Adapt mirrored landscape calibration to raw frames, including CW portrait rotation."""
    width, height = calibration["image_size"]
    matrix = numpy.asarray(calibration["camera_matrix"], dtype=numpy.float64).copy()
    distortion = numpy.asarray(calibration["distortion_coefficients"], dtype=numpy.float64).copy()
    if calibration.get("image_mirrored", False):
        matrix[0, 2] = width - 1 - matrix[0, 2]
        distortion[3] *= -1
    if not numpy.isclose(image_size[0] / image_size[1], width / height, rtol=0.001):
        if not numpy.isclose(image_size[0] / image_size[1], height / width, rtol=0.001):
            return None
        matrix = numpy.array([[matrix[1, 1], 0, height - 1 - matrix[1, 2]],
                              [0, matrix[0, 0], matrix[0, 2]], [0, 0, 1]], dtype=numpy.float64)
        distortion[2], distortion[3] = distortion[3], -distortion[2]
        width, height = height, width
    scale = numpy.asarray(image_size, dtype=float) / [width, height]
    matrix[0, 0] *= scale[0]
    matrix[1, 1] *= scale[1]
    matrix[:2, 2] = (matrix[:2, 2] + 0.5) * scale - 0.5
    return matrix, distortion


def estimate_pose(matches, camera_matrix, distortion):
    """Estimate robot-to-camera pose from at least two saved box markers."""
    if len(matches) < 2:
        return None
    object_points = numpy.concatenate([world for world, _pixels in matches])
    image_points = numpy.concatenate([pixels.reshape(4, 2) for _world, pixels in matches]).astype(numpy.float64)
    try:
        success, rotation, translation = cv2.solvePnP(
            object_points, image_points, camera_matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None
    if not success or not numpy.isfinite(rotation).all() or not numpy.isfinite(translation).all():
        return None
    rotation_matrix, _ = cv2.Rodrigues(rotation)
    if (numpy.any((object_points @ rotation_matrix.T + translation.reshape(1, 3))[:, 2] <= 0)
            or (-rotation_matrix.T @ translation)[2, 0] <= object_points[:, 2].max()):
        return None
    projected, _ = cv2.projectPoints(object_points, rotation, translation, camera_matrix, distortion)
    error = numpy.sqrt(numpy.mean(numpy.sum((projected.reshape(-1, 2) - image_points) ** 2, axis=1)))
    if not numpy.isfinite(error):
        return None
    return rotation, translation, float(error)


def draw_robot_base(preview, base_corners, pose, camera_matrix, distortion):
    rotation, translation, _error = pose
    rotation_matrix, _ = cv2.Rodrigues(rotation)
    if numpy.any((base_corners @ rotation_matrix.T + translation.reshape(1, 3))[:, 2] <= 0):
        return
    points, _ = cv2.projectPoints(base_corners, rotation, translation, camera_matrix, distortion)
    if not numpy.isfinite(points).all() or numpy.abs(points).max() > 1e7:
        return
    cv2.polylines(preview, [points.reshape(4, 2).round().astype(numpy.int32)],
                  True, (255, 200, 0), 3, cv2.LINE_AA)


def draw_markers(preview, corners, ids):
    cv2.aruco.drawDetectedMarkers(preview, corners, ids)
    height, width = preview.shape[:2]
    for marker in corners:
        points = marker.reshape(4, 2)
        center = points.mean(axis=0)
        for corner_id, point in enumerate(points):
            x, y = (int(round(value)) for value in point)
            cv2.circle(preview, (x, y), 4, (0, 255, 255), -1, cv2.LINE_AA)
            label = str(corner_id)
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            label_x = x - text_width - 10 if point[0] < center[0] else x + 10
            label_y = y - 10 if point[1] < center[1] else y + text_height + 10
            position = (max(3, min(label_x, width - text_width - 4)),
                        max(text_height + 3, min(label_y, height - baseline - 4)))
            cv2.putText(preview, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(preview, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 1, cv2.LINE_AA)


class DiceWindow(preview_dialog.PreviewWindow):
    def __init__(self, source):
        box = board_config.load(BOX_YAML)
        image = rectangle_preview.RectanglePreview(BOX_YAML, box)
        super().__init__("Dice", DICE_JSON, image=image)
        self.source = source
        self.calibration = json.loads(CAMERA_JSON.read_text())
        self.marker_positions = {marker["id"]: numpy.asarray(marker["corners"], dtype=numpy.float64)
                                 for marker in box["aruco_markers"]}
        self.base_corners = numpy.asarray(
            board_config.load(BOARD_YAML)["robot_coordinates"]["robot_base_corners"], dtype=numpy.float64)
        dictionaries = {marker["dictionary"] for marker in box["aruco_markers"]}
        if len(dictionaries) != 1:
            raise ValueError("Box markers must use one ArUco dictionary.")
        dictionary_name = dictionaries.pop()
        if not dictionary_name.startswith("DICT_") or not hasattr(cv2.aruco, dictionary_name):
            raise ValueError(f"Unknown ArUco dictionary: {dictionary_name!r}")
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        parameters.cornerRefinementWinSize = 3
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name)), parameters)
        self.sequence = 0
        self.startup_deadline = time.monotonic() + iphone_camera.STARTUP_TIMEOUT
        controls = QtWidgets.QLabel("D: draw/edit rectangles | Space: pause/resume | Ctrl+ / Ctrl-: zoom | Q / Esc: quit")
        controls.setWordWrap(True)
        controls.setMargin(8)
        self.controls_layout.addWidget(controls)
        self.drawing_controls = QtWidgets.QLabel()
        self.drawing_controls.setWordWrap(True)
        self.drawing_controls.setMargin(8)
        self.drawing_controls.hide()
        self.controls_layout.addWidget(self.drawing_controls)
        self.image.drawing_mode_changed.connect(self.on_drawing_mode_changed)
        for key, action in (("D", self.image.toggle_drawing), ("Backspace", self.image.undo_corner)):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(action)
            self.shortcuts.append(shortcut)
        self.statusBar().showMessage("Waiting for iPhone camera…")
        self.pause_changed.connect(self.on_pause_changed)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def on_drawing_mode_changed(self, enabled):
        self.drawing_controls.setText("DRAWING: click four corners in order; drag points to move them. "
                                      "Backspace: undo unfinished corner | D: finish editing")
        self.drawing_controls.setVisible(enabled)

    def on_pause_changed(self, paused):
        if not paused:
            self.startup_deadline = time.monotonic() + iphone_camera.STARTUP_TIMEOUT

    def tick(self):
        if self.paused:
            return
        try:
            sample = self.source.latest(after_sequence=self.sequence)
            if sample is None:
                error = self.source.stats()["last_error"]
                if error == "HTTP 401":
                    raise RuntimeError("HTTP 401: check credentials in iphone_camera.py")
                if self.sequence == 0 and time.monotonic() >= self.startup_deadline:
                    raise RuntimeError(f"No GuardianEyeWebCamera frame: {error or 'stream stalled'}")
                if error:
                    self.statusBar().showMessage(f"Waiting for camera: {error}")
                return
            self.sequence = sample.sequence
            gray = cv2.cvtColor(sample.image, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.detector.detectMarkers(gray)
            preview = sample.image.copy()
            if ids is not None:
                draw_markers(preview, corners, ids)
            matches = [] if ids is None else [
                (self.marker_positions[int(marker_id)], points)
                for marker_id, points in zip(ids.flatten(), corners) if int(marker_id) in self.marker_positions]
            model = camera_model(self.calibration, sample.image.shape[1::-1])
            pose = None if model is None else estimate_pose(matches, *model)
            if model is None:
                pose_status = "Pose unavailable: camera aspect ratio changed"
            elif len(matches) < 2:
                pose_status = f"Pose unavailable: {len(matches)}/4 known markers (need 2)"
            elif pose is None:
                pose_status = "Pose unavailable: invalid camera geometry"
            elif pose[2] > 5.0 * min(sample.image.shape[:2]) / 1080:
                pose_status = f"Pose rejected: {pose[2]:.1f} px error"
            else:
                draw_robot_base(preview, self.base_corners, pose, *model)
                pose_status = f"Pose: {len(matches)}/4 markers, {pose[2]:.1f} px error (estimated layout)"
            self.show_frame(preview)
            self.statusBar().showMessage(f"Live | ArUco markers: {0 if ids is None else len(ids)} | {pose_status}")
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            logging.error("%s", error)
            self.timer.stop()
            self.statusBar().showMessage(str(error))

    def closeEvent(self, event):
        self.timer.stop()
        self.image.finish_drag()
        super().closeEvent(event)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = preview_dialog.create_application()
    with iphone_camera.IPhoneCamera() as camera:
        window = DiceWindow(camera)
        window.show()
        return app.exec_()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        logging.error("%s", error)
        sys.exit(1)
