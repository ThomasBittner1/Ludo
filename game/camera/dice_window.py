"""Shared dice camera preview, position estimation, and dot detection."""

import json
import logging
import pathlib
import time

import cv2
import numpy
from PyQt5 import QtCore

import camera.board_window
import camera.camera_mapping
import camera.camera_calibration
import camera.bowl_widget
import camera.dice_detection
import robot.joint_offsets
import camera.preview_dialog
import helpers


CAMERA_URL = "http://192.168.178.106:8080/mjpeg"  # Dice iPhone's MJPEG address.
DICE_CALIBRATION_JSON = pathlib.Path(__file__).resolve().parents[1] / "config" / "dice_calibration.json"
BOWL_YAML = pathlib.Path(__file__).resolve().parents[1] / "config" / "bowl.yaml"
DICE_GRASP_HEIGHT = 0.015  # Grasp-frame height above the marker plane, in metres.

DISPLAY_DEFAULTS = {
    "show_arucos": True,
    "show_robot_base": True,
    "show_bowl_outlines": True,
    "show_joint_offsets": True,
    "show_dice_blob": True,
    "show_dice_pips": True,
    "show_fps": True,
}


def estimate_robot_to_camera_pose(matches, camera_matrix, distortion):
    """Estimate robot-to-camera pose using all four bowl markers."""
    if len(matches) == 4:
        marker_world_points_m = numpy.concatenate([world for world, _pixels in matches])
        marker_image_points_px = numpy.concatenate([pixels.reshape(4, 2) for _world, pixels in matches]).astype(numpy.float64)
        try:
            success, rotation_vector, translation_vector_m = cv2.solvePnP(
                marker_world_points_m, marker_image_points_px, camera_matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            return None
        else:  # Pose solving completed without an OpenCV exception.
            if success and numpy.isfinite(rotation_vector).all() and numpy.isfinite(translation_vector_m).all():
                rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
                if (not numpy.any((marker_world_points_m @ rotation_matrix.T + translation_vector_m.reshape(1, 3))[:, 2] <= 0) and
                        (-rotation_matrix.T @ translation_vector_m)[2, 0] > marker_world_points_m[:, 2].max()):
                    projected_marker_points_px, _ = cv2.projectPoints(marker_world_points_m, rotation_vector, translation_vector_m, camera_matrix, distortion)
                    reprojection_error_px = numpy.sqrt(numpy.mean(numpy.sum((projected_marker_points_px.reshape(-1, 2) - marker_image_points_px) ** 2, axis=1)))
                    if numpy.isfinite(reprojection_error_px):
                        return rotation_vector, translation_vector_m, float(reprojection_error_px)
                    else:  # The pose places markers behind the camera.
                        return None
                else:  # The camera is not above the marker plane.
                    return None
            else:  # Pose solving failed or produced nonfinite coordinates.
                return None
    else:  # All four bowl markers are required for a pose.
        return None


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


def draw_dice_value(preview, dice_value, blob_contours):
    """Label the accepted count beside the die without covering its pips."""
    dice_label = f"Dice: {dice_value}"
    (_label_width_px, label_height_px), label_baseline_px = cv2.getTextSize(
        dice_label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 1)
    dice_outline_px = numpy.concatenate(blob_contours).reshape(-1, 2)
    dice_left_px, dice_top_px = numpy.floor(dice_outline_px.min(axis=0)).astype(int)
    dice_bottom_px = int(numpy.ceil(dice_outline_px[:, 1].max()))
    label_y_px = dice_top_px - label_baseline_px - 8
    if label_y_px < label_height_px + 3:
        label_y_px = dice_bottom_px + label_height_px + 8
    label_position_px = (dice_left_px, label_y_px)
    camera.preview_dialog.draw_label(preview, dice_label, label_position_px, font_scale=0.9, thickness=1)


class DiceWindow(camera.preview_dialog.PreviewWindow):
    def __init__(self, source, *, settings_path, title="Dice"):
        bowl_configuration = helpers.load_yaml(BOWL_YAML)
        bowl_image_widget = self.create_image(bowl_configuration)
        super().__init__(title, settings_path, image=bowl_image_widget, source=source)
        self.recognition_enabled = True
        self.recognition_resume_cutoff_timestamp = 0.0
        self.recognition_sequence = -1
        self.recognition_received_timestamp = None
        self.calibration = camera.camera_calibration.CameraModel()
        display_state = self.saved_settings.get("display_state", {})
        if not isinstance(display_state, dict):
            display_state = {}
        if "show_bowl_outlines" not in display_state and "show_box_outlines" in display_state:
            display_state = dict(display_state, show_bowl_outlines=display_state["show_box_outlines"])
        for name, default in self.display_defaults().items():
            value = display_state.get(name, default)
            setattr(self, name, value if isinstance(value, bool) else default)
        self.image.show_outlines = self.show_bowl_outlines
        yellow_mask_blend_percent = self.saved_settings.get("yellow_mask_blend_percent", 0)
        if type(yellow_mask_blend_percent) is int and 0 <= yellow_mask_blend_percent <= 100:
            self.yellow_mask_blend_percent = yellow_mask_blend_percent
        else:  # Invalid saved visibility falls back to the original camera image.
            self.yellow_mask_blend_percent = 0
        self.last_frame_timestamp = time.perf_counter()
        self.fps = 0.0
        self.robot_to_camera_pose = None
        self.camera_model = None
        self.menu_open = False
        self.robot_message = ""
        self.marker_positions = {marker["id"]: numpy.asarray(marker["corners"], dtype=numpy.float64)
                                 for marker in bowl_configuration["aruco_markers"]}
        if len(self.marker_positions) != 4:
            raise ValueError("Dice pose estimation requires four distinct bowl ArUco markers.")
        marker_ids_text = ", ".join(str(marker_id) for marker_id in sorted(self.marker_positions))
        self.position_status = f"Waiting for 4x4 bowl markers {marker_ids_text}"
        self.marker_image_corners = {}
        self.marker_image_size = None
        self.grasp_height = DICE_GRASP_HEIGHT
        self.image.message.connect(self.show_robot_message)
        self.base_corners = camera.board_window.BASE_CORNERS.copy()
        marker_dictionary_names = {marker["dictionary"] for marker in bowl_configuration["aruco_markers"]}
        if len(marker_dictionary_names) != 1:
            raise ValueError("Bowl markers must use one ArUco dictionary.")
        dictionary_name = marker_dictionary_names.pop()
        if not dictionary_name.startswith("DICT_") or not hasattr(cv2.aruco, dictionary_name):
            raise ValueError(f"Unknown ArUco dictionary: {dictionary_name!r}")
        detector_parameters = cv2.aruco.DetectorParameters()
        detector_parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        detector_parameters.cornerRefinementWinSize = 3
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name)), detector_parameters)
        self.preview_dirty = False
        self.camera_preview = None
        self.saved_offsets = []
        self.calibration_positions_m = []
        self.calibration_edge_indices = []
        self.calibration_file_signature = None
        camera.preview_dialog._configure_preview_fonts()
        self.dice_detector = self.create_dice_detector()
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
        return camera.bowl_widget.BowlOutlineWidget(BOWL_YAML, bowl, editable=False)

    def create_dice_detector(self):
        return camera.dice_detection.DiceDetector()

    def create_controls(self):
        """Allow calibration windows to add editing controls before menus are created."""

    def load_detection_settings(self):
        try:
            settings = json.loads(DICE_CALIBRATION_JSON.read_text(encoding="utf-8"))
            if not isinstance(settings, dict):
                raise ValueError("Expected Hough settings in a JSON object.")
            saved_hough_settings = settings.get("hough", {})
            if not isinstance(saved_hough_settings, dict):
                raise ValueError("Invalid Hough calibration settings.")
            self.dice_detector.apply_settings(saved_hough_settings)
            self.preview_dirty = True
            self.update_detection_controls()
        except (OSError, ValueError) as error:
            self.show_robot_message(f"Cannot restore dice calibration: {error}")
        else:  # The saved dice calibration was loaded successfully.
            self.show_robot_message(f"Loaded dice calibration from {DICE_CALIBRATION_JSON.name}.")

    def create_menus(self):
        self.create_file_menu()
        self.create_dice_view_menu()

    def display_defaults(self):
        return DISPLAY_DEFAULTS

    def create_dice_view_menu(self):
        options = (
            ("ArUco markers", "show_arucos", "A"),
            ("Robot base and axes", "show_robot_base", None),
            ("Bowl outlines", "show_bowl_outlines", None),
            ("Joint offset markers", "show_joint_offsets", "J"),
            ("Yellow die outline", "show_dice_blob", None),
            ("Dice pips", "show_dice_pips", None),
            ("FPS", "show_fps", None),
        )
        self.create_view_menu(tuple(option for option in options if option[1] in self.display_defaults()))

    def update_menu_state(self):
        """Allow calibration windows to refresh their action states."""

    def set_display_option(self, attribute, enabled):
        setattr(self, attribute, enabled)
        self.image.show_outlines = self.show_bowl_outlines
        self.image.update()
        self.preview_dirty = True

    def on_pause_changed(self, _paused):
        self.dice_detector.reset_tracking()
        self.last_frame_timestamp = time.perf_counter()
        self.preview_dirty = True
        self.update_menu_state()

    def set_recognition_enabled(self, enabled):
        if enabled != self.recognition_enabled:
            self.recognition_enabled = enabled
            self.recognition_resume_cutoff_timestamp = time.monotonic()
            self.reset_frame_processing()
            self.position_status = "Waiting for a fresh detection frame" if enabled else "Detection paused"
            self.preview_dirty = True

    def recognition_frame_is_ready(self):
        return (self.recognition_enabled and self.frame is not None
                and self.frame_received_timestamp is not None
                and self.frame_received_timestamp > self.recognition_resume_cutoff_timestamp)

    def show_robot_message(self, message):
        self.robot_message = message
        self.statusBar().showMessage(message)

    def synchronize_joint_calibration(self, sender):
        try:
            settings = sender.joint_calibration_settings
            file_status = settings.configuration_path.stat()
            calibration_file_signature = (settings.configuration_path, file_status.st_mtime_ns, file_status.st_size)
            if self.calibration_file_signature != calibration_file_signature:
                configuration = settings.read()
                self.saved_offsets = settings.records("bowl", configuration)
                self.calibration_positions_m, self.calibration_edge_indices = settings.get_mesh(configuration)
                self.calibration_file_signature = calibration_file_signature
                self.preview_dirty = True
        except (OSError, ValueError) as error:
            self.show_robot_message(f"Cannot read joint calibration: {error}")

    def offset_pixel(self, position):
        if self.robot_to_camera_pose is not None:
            # Calibration anchors mark contact positions on the ArUco plane.
            pixels = camera.camera_mapping.project_points(
                [[position[0], position[1], 0]], self.robot_to_camera_pose, *self.camera_model)
            if pixels is not None:
                pixel = pixels[0]
                height, width = self.frame.shape[:2]
                return pixel if 0 <= pixel[0] < width and 0 <= pixel[1] < height else None
            else:  # The projected marker is outside the camera image.
                return None
        else:  # There is no usable robot-to-camera pose or frame.
            return None

    def show_offset_preview(self):
        crop_left_px, crop_top_px = self.frame_crop.origin_px
        if self.camera_preview is not None and self.recognition_frame_is_ready():
            preview = self.camera_preview.copy()
            self.dice_detector.draw_yellow_mask(preview, self.yellow_mask_blend_percent)
            if self.show_joint_offsets:
                robot.joint_offsets.draw(
                    preview, self.calibration_positions_m, self.calibration_edge_indices, self.offset_pixel, self.grasp_height)
                for record in self.saved_offsets:
                    pixel = self.offset_pixel(record["position"])
                    if pixel is not None:
                        x, y = pixel.round().astype(int)
                        cv2.rectangle(preview, (x - 4, y - 4), (x + 4, y + 4), (0, 0, 0), cv2.FILLED)
            labels = []
            if self.show_fps:
                labels.append(f"FPS: {0.0 if self.paused else self.fps:.1f}")
            pip_preview = self.dice_detector
            if self.show_dice_blob:
                pip_preview.draw_blob(preview)
                blob_state = "ready" if pip_preview.blob_is_stable else "waiting"
                labels.append(f"Yellow die: {blob_state} ({pip_preview.blob_unchanged_seconds:.3f} s)")
            if self.show_dice_pips:
                labels.append(f"Pips this frame: {len(pip_preview.circles)}")
                if pip_preview.center is not None:
                    center = tuple(int(round(value)) for value in pip_preview.center)
                    cv2.circle(preview, center, 7, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(preview, center, 5, (255, 0, 0), -1, cv2.LINE_AA)
                pip_preview.draw_circles(preview)
            for index, label in enumerate(labels):
                camera.preview_dialog.draw_label(preview, label, (crop_left_px + 10, crop_top_px + 30 + index * 36))
            filtered_dice_value = pip_preview.filtered_dice_value
            if filtered_dice_value and pip_preview.blob_contours:
                draw_dice_value(preview, filtered_dice_value, pip_preview.blob_contours)
            self.show_frame(preview)
        elif self.frame is not None:
            preview = self.frame.copy()
            if self.show_fps:
                camera.preview_dialog.draw_label(preview, f"FPS: {0.0 if self.paused else self.fps:.1f}",
                                          (crop_left_px + 10, crop_top_px + 30))
            self.show_frame(preview)

    def dice_position(self, image_position):
        if self.frame is not None and self.robot_to_camera_pose is not None:
            if isinstance(image_position, (QtCore.QPoint, QtCore.QPointF)):
                image_position = (image_position.x(), image_position.y())
            pixel = numpy.asarray(image_position, dtype=numpy.float64)
            if pixel.shape == (2,) and numpy.isfinite(pixel).all():
                height, width = self.frame.shape[:2]
                if 0 <= pixel[0] < width and 0 <= pixel[1] < height:
                    point = camera.camera_mapping.position_on_plane(pixel, self.robot_to_camera_pose, *self.camera_model, 0)
                    if point is not None:
                        point[2] = self.grasp_height
                    return point
                else:  # The requested pixel lies outside the camera image.
                    return None
            else:  # The requested pixel is not a finite XY coordinate.
                return None
        else:  # The dice position needs both a camera frame and a robot-to-camera pose.
            return None

    def can_step_frame(self):
        return super().can_step_frame() and self.image.dragged_corner_index is None

    def update_dice_detection(self):
        detection_updated = False
        if self.recognition_frame_is_ready():
            points = self.image.image_points()
            circle = self.image.image_outline_points()
            # World-space edits reset detection; tiny per-frame robot-to-camera pose changes do not.
            region_key = (tuple(tuple(point) for point in self.image.bowl_outline_corners),
                          self.image.bowl_outline_height_m)
            detection_updated = self.dice_detector.update(self.frame, points, self.image.reference_size,
                                                         mask_points=circle, region_key=region_key,
                                                         observation_timestamp=self.frame_received_timestamp)
        return detection_updated

    def update_robot_controls(self):
        """Allow calibration windows to process manual robot actions."""

    def reset_frame_processing(self):
        """Discard detector and robot-to-camera pose history while keeping the fixed camera crop."""
        self.dice_detector.reset_tracking()
        self.dice_detector.frame = None
        self.dice_detector.region = None
        self.dice_detector.inverse_transform = None
        self.robot_to_camera_pose = None
        self.camera_model = None
        self.camera_preview = None
        self.marker_image_corners.clear()
        self.marker_image_size = None
        self.recognition_sequence = -1
        self.recognition_received_timestamp = None
        image_size = self.frame.shape[1::-1] if self.frame is not None else self.image.reference_size
        self.image.set_robot_to_camera_pose(None, None, None, image_size)
        self.preview_dirty = True

    def update_detection_controls(self):
        """Allow calibration windows to display detector images and settings."""

    def process_frame(self, frame, sequence, observation_timestamp, *, reset_detection=False):
        """Process a live, saved, or recorded frame and update the preview."""
        try:
            if reset_detection:
                self.reset_frame_processing()
            self.frame = frame
            self.sequence = sequence
            self.frame_received_timestamp = observation_timestamp
            if self.frame is not None:
                marker_detection_frame = self.frame_crop.extract(self.frame)
                if self.recognition_frame_is_ready():
                    grayscale_frame = cv2.cvtColor(marker_detection_frame, cv2.COLOR_BGR2GRAY)
                    corners, detected_marker_ids, _ = self.detector.detectMarkers(grayscale_frame)
                    corners = [self.frame_crop.to_source_points(points) for points in corners]
                    preview = self.frame.copy()
                    if detected_marker_ids is not None and self.show_arucos:
                        draw_markers(preview, corners, detected_marker_ids)
                    image_size = self.frame.shape[1::-1]
                    if image_size != self.marker_image_size:
                        self.marker_image_corners.clear()
                        self.marker_image_size = image_size
                    visible_ids = set()
                    if detected_marker_ids is not None:
                        for marker_id, points in zip(detected_marker_ids.flatten(), corners):
                            marker_id = int(marker_id)
                            if marker_id in self.marker_positions:
                                self.marker_image_corners[marker_id] = points.copy()
                                visible_ids.add(marker_id)
                    matches = [(world, self.marker_image_corners[marker_id])
                               for marker_id, world in self.marker_positions.items()
                               if marker_id in self.marker_image_corners]
                    self.camera_model = self.calibration.for_size(image_size)
                    self.robot_to_camera_pose = estimate_robot_to_camera_pose(matches, *self.camera_model)
                    self.image.set_robot_to_camera_pose(self.robot_to_camera_pose, *self.camera_model, image_size)
                    if len(matches) != 4:
                        self.position_status = f"Pose unavailable: {len(matches)}/4 bowl markers seen (need all 4)"
                    elif self.robot_to_camera_pose is None:
                        self.position_status = "Pose unavailable: invalid camera geometry"
                    else:  # All four bowl markers define a valid robot-to-camera pose.
                        if self.frame_crop.bounds_px is None and len(visible_ids) == len(self.marker_positions):
                            bowl_points_px = self.image.image_points()
                            if len(bowl_points_px) == 4:
                                self.frame_crop.establish(
                                    self.frame, bowl_points_px, list(self.marker_image_corners.values()))
                        self.position_status = (f"Pose: 4/4 markers ({len(visible_ids)} visible, {4 - len(visible_ids)} cached), "
                                                f"{self.robot_to_camera_pose[2]:.1f} px error | "
                                                f"{self.calibration.description}")
                        if self.show_robot_base:
                            camera.camera_mapping.draw_robot_to_camera_pose_overlay(preview, self.base_corners, self.robot_to_camera_pose, *self.camera_model)
                        if self.robot_message.startswith("Dice position unavailable:"):
                            self.robot_message = ""
                    self.camera_preview = preview
                    self.update_dice_detection()
                    self.recognition_sequence = self.sequence
                    self.recognition_received_timestamp = self.frame_received_timestamp
                else:  # Keep the camera live while waiting for recognition to resume on a new frame.
                    self.camera_preview = self.frame
                self.show_offset_preview()
                status = f"{'PAUSED' if self.paused else 'Live'} | {self.position_status}"
                if self.robot_message:
                    status += " | " + self.robot_message
                self.statusBar().showMessage(status)
                self.preview_dirty = False
                self.update_detection_controls()
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.report_frame_processing_error(error)
        finally:
            self.update_menu_state()

    def report_frame_processing_error(self, error):
        self.robot_to_camera_pose = None
        if self.frame is not None:
            self.image.set_robot_to_camera_pose(None, None, None, self.frame.shape[1::-1])
        self.position_status = str(error)
        logging.error("%s", error)
        self.timer.stop()
        self.statusBar().showMessage(str(error))

    def tick(self):
        try:
            self.update_robot_controls()
            if self.robot_message:
                self.statusBar().showMessage(self.robot_message)
            if self.recognition_frame_is_ready() and not self.preview_dirty and self.update_dice_detection():
                self.show_offset_preview()
                self.update_detection_controls()
            if not self.menu_open and self.image.dragged_corner_index is None:
                if not self.paused:
                    camera_frame = self.source.latest(after_sequence=self.sequence)
                    if camera_frame is not None:
                        self.sequence, self.frame = camera_frame.sequence, camera_frame.image
                        self.frame_received_timestamp = camera_frame.received_timestamp
                        current_timestamp = time.perf_counter()
                        instantaneous_fps = 1.0 / max(current_timestamp - self.last_frame_timestamp, 1e-9)
                        self.fps = instantaneous_fps if not self.fps else 0.9 * self.fps + 0.1 * instantaneous_fps
                        self.last_frame_timestamp = current_timestamp
                        self.preview_dirty = True
                if self.frame is not None and self.preview_dirty:
                    self.process_frame(self.frame, self.sequence, self.frame_received_timestamp)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.report_frame_processing_error(error)
        finally:
            self.update_menu_state()

    def closeEvent(self, event):
        self.timer.stop()
        self.image.finish_drag()
        self.settings_to_save["display_state"] = {name: getattr(self, name) for name in self.display_defaults()}
        self.settings_to_save["yellow_mask_blend_percent"] = self.yellow_mask_blend_percent
        super().closeEvent(event)
