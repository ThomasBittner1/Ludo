"""Shared dice camera preview, position estimation, and dot detection."""

import json
import logging
import pathlib
import time

import cv2
import numpy
from PyQt5 import QtCore

import board_helpers
import camera_mapping
import camera_calibration
import circle_preview
import hough_preview
import joint_offsets
import preview_dialog
import yaml_helpers


CAMERA_URL = "http://192.168.178.104:8080/mjpeg"  # Dice iPhone's MJPEG address.
DICE_CALIBRATION_JSON = pathlib.Path(__file__).resolve().parent / "dice_calibration.json"
BOWL_YAML = pathlib.Path(__file__).resolve().parent / "setup" / "bowl.yaml"
DICE_GRASP_HEIGHT = 0.015  # Grasp-frame height above the marker plane, in metres.

DISPLAY_DEFAULTS = {
    "show_arucos": True,
    "show_robot_base": True,
    "show_bowl_outlines": True,
    "show_joint_offsets": True,
    "show_dice_pips": True,
    "show_fps": True,
}


def estimate_pose(matches, camera_matrix, distortion):
    """Estimate robot-to-camera pose using all four bowl markers."""
    if len(matches) != 4:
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
    def __init__(self, source, *, settings_path, title="Dice"):
        bowl = yaml_helpers.load(BOWL_YAML)
        image = self.create_image(bowl)
        super().__init__(title, settings_path, image=image, source=source)
        self.calibration = camera_calibration.CameraModel()
        display_state = self.saved_settings.get("display_state", {})
        if not isinstance(display_state, dict):
            display_state = {}
        if "show_bowl_outlines" not in display_state and "show_box_outlines" in display_state:
            display_state = dict(display_state, show_bowl_outlines=display_state["show_box_outlines"])
        for name, default in DISPLAY_DEFAULTS.items():
            value = display_state.get(name, default)
            setattr(self, name, value if isinstance(value, bool) else default)
        self.image.show_outlines = self.show_bowl_outlines
        self.last_frame_time = time.perf_counter()
        self.fps = 0.0
        self.pose = None
        self.camera_model = None
        self.position_status = "Waiting for 4x4 bowl markers 46, 47, 48, 49"
        self.menu_open = False
        self.robot_message = ""
        self.marker_positions = {marker["id"]: numpy.asarray(marker["corners"], dtype=numpy.float64)
                                 for marker in bowl["aruco_markers"]}
        if len(self.marker_positions) != 4:
            raise ValueError("Dice pose estimation requires four distinct bowl ArUco markers.")
        self.marker_image_corners = {}
        self.marker_image_size = None
        self.marker_height = float(numpy.concatenate(list(self.marker_positions.values()))[:, 2].mean())
        self.grasp_height = self.marker_height + DICE_GRASP_HEIGHT
        self.image.message.connect(self.show_robot_message)
        self.base_corners = board_helpers.BASE_CORNERS.copy()
        dictionaries = {marker["dictionary"] for marker in bowl["aruco_markers"]}
        if len(dictionaries) != 1:
            raise ValueError("Bowl markers must use one ArUco dictionary.")
        dictionary_name = dictionaries.pop()
        if not dictionary_name.startswith("DICT_") or not hasattr(cv2.aruco, dictionary_name):
            raise ValueError(f"Unknown ArUco dictionary: {dictionary_name!r}")
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        parameters.cornerRefinementWinSize = 3
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name)), parameters)
        self.preview_dirty = False
        self.camera_preview = None
        self.set_saved_offsets(bowl.get("joint_offsets", []))
        preview_dialog._configure_preview_fonts()
        self.hough_preview = self.create_hough_preview()
        self.create_controls()
        self.create_menus()
        self.pause_changed.connect(self.on_pause_changed)
        self.statusBar().showMessage("Waiting for iPhone camera…")
        if DICE_CALIBRATION_JSON.exists():
            self.load_detection_settings()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def create_image(self, bowl):
        return circle_preview.CirclePreview(BOWL_YAML, bowl, circle=True, editable=False)

    def create_hough_preview(self):
        return hough_preview.HoughPreview(self, show_preview=False, create_controls=False)

    def create_controls(self):
        """Allow calibration windows to add editing controls before menus are created."""

    def load_detection_settings(self):
        try:
            settings = json.loads(DICE_CALIBRATION_JSON.read_text(encoding="utf-8"))
            if not isinstance(settings, dict):
                raise ValueError("Expected Hough settings in a JSON object.")
            saved = settings.get("hough", {})
            if not isinstance(saved, dict):
                raise ValueError("Invalid Hough calibration settings.")
            self.hough_preview.apply_settings(saved)
        except (OSError, ValueError) as error:
            self.show_robot_message(f"Cannot restore dice calibration: {error}")
            return
        self.show_robot_message(f"Loaded dice calibration from {DICE_CALIBRATION_JSON.name}.")

    def create_menus(self):
        self.create_file_menu()
        self.create_dice_view_menu()

    def create_dice_view_menu(self):
        self.create_view_menu((
            ("ArUco markers", "show_arucos", "A"),
            ("Robot base and axes", "show_robot_base", None),
            ("Bowl outlines", "show_bowl_outlines", None),
            ("Joint offset markers", "show_joint_offsets", "B"),
            ("Dice pips", "show_dice_pips", None),
            ("FPS", "show_fps", None),
        ))

    def update_menu_state(self):
        """Allow calibration windows to refresh their action states."""

    def set_display_option(self, attribute, enabled):
        setattr(self, attribute, enabled)
        self.image.show_outlines = self.show_bowl_outlines
        self.image.update()
        self.preview_dirty = True

    def on_pause_changed(self, _paused):
        self.hough_preview.reset_tracking()
        self.last_frame_time = time.perf_counter()
        self.preview_dirty = True
        self.update_menu_state()

    def show_robot_message(self, message):
        self.robot_message = message
        self.statusBar().showMessage(message)

    def set_saved_offsets(self, records):
        if not isinstance(records, list):
            raise ValueError("Expected a list of position and joint_offsets_deg records.")
        mapping = joint_offsets.OffsetMap(records)
        self.saved_offsets = records
        self.offset_mapping = mapping
        self.show_offset_preview()

    def offset_pixel(self, position):
        if self.pose is None:
            return None
        # Calibration anchors mark contact positions on the ArUco plane.
        pixels = camera_mapping.project_points(
            [[position[0], position[1], self.marker_height]], self.pose, *self.camera_model)
        if pixels is None:
            return None
        pixel = pixels[0]
        height, width = self.frame.shape[:2]
        return pixel if 0 <= pixel[0] < width and 0 <= pixel[1] < height else None

    def show_offset_preview(self):
        if self.camera_preview is None:
            return
        preview = self.camera_preview.copy()
        if self.show_joint_offsets:
            joint_offsets.draw(preview, self.offset_mapping, self.offset_pixel, self.grasp_height)
            for record in self.saved_offsets:
                pixel = self.offset_pixel(record["position"])
                if pixel is not None:
                    x, y = pixel.round().astype(int)
                    cv2.rectangle(preview, (x - 4, y - 4), (x + 4, y + 4), (0, 0, 0), cv2.FILLED)
        labels = []
        if self.show_fps:
            labels.append(f"FPS: {0.0 if self.paused else self.fps:.1f}")
        hough = self.hough_preview
        if self.show_dice_pips:
            hough.draw_circles(preview)
            if len(hough.circles):
                labels.append(f"Dots: {len(hough.circles)}")
            if hough.center is not None:
                center = tuple(int(round(value)) for value in hough.center)
                cv2.circle(preview, center, 7, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(preview, center, 5, (255, 0, 0), -1, cv2.LINE_AA)
        for index, label in enumerate(labels):
            preview_dialog.draw_label(preview, label, (10, 30 + index * 36))
        self.show_frame(preview)

    def dice_position(self, image_position):
        if self.frame is None or self.pose is None:
            return None
        if isinstance(image_position, (QtCore.QPoint, QtCore.QPointF)):
            image_position = (image_position.x(), image_position.y())
        pixel = numpy.asarray(image_position, dtype=numpy.float64)
        if pixel.shape != (2,) or not numpy.isfinite(pixel).all():
            return None
        height, width = self.frame.shape[:2]
        if not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
            return None
        point = camera_mapping.position_on_plane(pixel, self.pose, *self.camera_model, self.marker_height)
        if point is not None:
            point[2] = self.grasp_height
        return point

    def can_step_frame(self):
        return super().can_step_frame() and self.image.dragged_index is None

    def on_frame_stepped(self):
        self.hough_preview.reset_tracking()
        self.preview_dirty = True
        self.tick()
        self.update_menu_state()

    def update_hough_preview(self):
        points = self.image.image_points("bowl_tip")
        circle = self.image.image_circle_points("bowl_tip")
        return self.hough_preview.update(self.frame, points, self.image.reference_size, mask_points=circle)

    def update_robot_controls(self):
        """Allow calibration windows to process manual robot actions."""

    def tick(self):
        try:
            self.update_robot_controls()
            if self.robot_message:
                self.statusBar().showMessage(self.robot_message)
            if not self.preview_dirty and self.update_hough_preview():
                self.show_offset_preview()
            if self.menu_open or self.image.dragged_index is not None:
                return
            if not self.paused:
                sample = self.source.latest(after_sequence=self.sequence)
                if sample is not None:
                    self.sequence, self.frame = sample.sequence, sample.image
                    self.frame_received_timestamp = sample.received_timestamp
                    now = time.perf_counter()
                    instant = 1.0 / max(now - self.last_frame_time, 1e-9)
                    self.fps = instant if not self.fps else 0.9 * self.fps + 0.1 * instant
                    self.last_frame_time = now
                    self.preview_dirty = True
            if self.frame is None or not self.preview_dirty:
                return
            gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.detector.detectMarkers(gray)
            preview = self.frame.copy()
            if ids is not None and self.show_arucos:
                draw_markers(preview, corners, ids)
            image_size = self.frame.shape[1::-1]
            if image_size != self.marker_image_size:
                self.marker_image_corners.clear()
                self.marker_image_size = image_size
            visible_ids = set()
            if ids is not None:
                for marker_id, points in zip(ids.flatten(), corners):
                    marker_id = int(marker_id)
                    if marker_id in self.marker_positions:
                        self.marker_image_corners[marker_id] = points.copy()
                        visible_ids.add(marker_id)
            matches = [(world, self.marker_image_corners[marker_id])
                       for marker_id, world in self.marker_positions.items()
                       if marker_id in self.marker_image_corners]
            self.camera_model = self.calibration.for_size(image_size)
            self.pose = estimate_pose(matches, *self.camera_model)
            self.image.set_pose(self.pose, *self.camera_model, image_size)
            if len(matches) != 4:
                self.position_status = f"Pose unavailable: {len(matches)}/4 bowl markers seen (need all 4)"
            elif self.pose is None:
                self.position_status = "Pose unavailable: invalid camera geometry"
            else:
                self.position_status = (f"Pose: 4/4 markers ({len(visible_ids)} visible, {4 - len(visible_ids)} cached), "
                                        f"{self.pose[2]:.1f} px error | "
                                        f"{self.calibration.description}")
                if self.show_robot_base:
                    camera_mapping.draw_pose_overlay(preview, self.base_corners, self.pose, *self.camera_model)
                if self.robot_message.startswith("Dice position unavailable:"):
                    self.robot_message = ""
            self.camera_preview = preview
            self.update_hough_preview()
            self.show_offset_preview()
            status = f"{'PAUSED' if self.paused else 'Live'} | {self.position_status}"
            if self.robot_message:
                status += " | " + self.robot_message
            self.statusBar().showMessage(status)
            self.preview_dirty = False
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.pose = None
            if self.frame is not None:
                self.image.set_pose(None, None, None, self.frame.shape[1::-1])
            self.position_status = str(error)
            logging.error("%s", error)
            self.timer.stop()
            self.statusBar().showMessage(str(error))
        finally:
            self.update_menu_state()

    def closeEvent(self, event):
        self.timer.stop()
        self.image.finish_drag()
        self.saved_settings["display_state"] = {name: getattr(self, name) for name in DISPLAY_DEFAULTS}
        self.hough_preview.close()
        super().closeEvent(event)
