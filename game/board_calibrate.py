"""Calibrate board piece detection and robot joint offsets.

Run: python game/board_calibrate.py
"""

import contextlib
import copy
import pathlib
import sys

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import camera.board_window
import camera.calibration_images
import camera.camera_calibration
import camera.camera_mapping
import camera.frame_crop
import robot.joint_offsets
import camera.preview_dialog
import monitoring.recording_paths
import robot.robot_client
import robot.tilt_ranges
import camera.piece_detection
import camera.piece_calibration_controls
from helpers import has_value


CALIBRATION_WINDOW_SETTINGS_JSON = pathlib.Path(__file__).resolve().parent / "config" / "ui" / "board_calibration.json"
OFFSET_MATCH_DISTANCE = 0.01  # metres
IMAGE_BROWSER_SETTINGS_JSON = pathlib.Path(__file__).resolve().parent / "config" / "ui" / "board_images.json"


def draw_tilt_circle(image, projection, shoulder, radius):
    angles = numpy.linspace(0, 2 * numpy.pi, 181)
    points = [projection.preview_at([shoulder.x + radius * numpy.cos(angle),
                                     shoulder.y + radius * numpy.sin(angle), 0.0])
              for angle in angles]
    height, width = image.shape[:2]
    for start, end in zip(points, points[1:]):
        if start is not None and end is not None:
            segment = numpy.asarray([start, end])
            if numpy.isfinite(segment).all() and (numpy.abs(segment).max() <= 100000000.0):
                start, end = (tuple(map(int, point)) for point in segment.round())
                visible, start, end = cv2.clipLine((0, 0, width, height), start, end)
                if visible:
                    cv2.line(image, start, end, (0, 0, 0), 2, cv2.LINE_AA)


class BoardCalibrationWindow(camera.board_window.BoardWindow):
    def __init__(self, source, sender, *, settings_path=CALIBRATION_WINDOW_SETTINGS_JSON, title="Game"):
        self.pending_color_pick_controls = None
        self.pending_color_pick_color = None
        self.color_pick_frame = None
        sender.reload_joint_calibration = True
        super().__init__(source, sender, settings_path=settings_path, title=title)
        self.sender.calibration_group = "board"
        self.image.installEventFilter(self)
        self.color_pick_cancel_shortcuts = []
        for parent in (self, self.piece_calibration_window):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Escape"), parent)
            shortcut.setAutoRepeat(False)
            shortcut.setEnabled(False)
            shortcut.activated.connect(self.cancel_color_pick)
            self.color_pick_cancel_shortcuts.append(shortcut)
            self.shortcuts.append(shortcut)

    def create_controls(self, piece_settings, piece_message, display_state):
        self.piece_calibration_window = QtWidgets.QDialog(self)
        self.piece_calibration_window.setWindowTitle("Piece calibration")
        self.piece_calibration_window.resize(520, 900)
        self.piece_controls = camera.piece_calibration_controls.PieceCalibrationControls(
            piece_settings, camera.piece_detection.SETTINGS_FILE, parent=self.piece_calibration_window,
            display_settings=display_state)
        self.piece_controls.status.setText(piece_message)
        calibration_layout = QtWidgets.QVBoxLayout(self.piece_calibration_window)
        calibration_layout.addWidget(self.piece_controls)
        self.piece_controls.settings_changed.connect(self.invalidate_pieces)
        self.piece_controls.color_pick_requested.connect(self.begin_color_pick)
        self.piece_controls.connection_editor_requested.connect(self.cancel_color_pick)
        self.piece_controls.save_requested.connect(self.save_piece_settings)
        self.piece_controls.reload_requested.connect(self.reload_piece_settings)
        self.image.context_menu.connect(self.show_context_menu)
        self.offset_window = QtWidgets.QDialog(self)
        self.offset_window.setWindowTitle("Joint offsets")
        self.offset_window.resize(460, 250)
        self.offset_controls = robot.joint_offsets.JointOffsetControls(
            self.sender, tilt_d_for_position=self.tilt_d_for_position,
            is_menu_open=lambda: self.menu_open, parent=self.offset_window)
        self.offset_controls.message.connect(self.statusBar().showMessage)
        self.offset_controls.restore_button.clicked.connect(self.restore_settings)
        offset_layout = QtWidgets.QVBoxLayout(self.offset_window)
        offset_layout.addWidget(self.offset_controls)
        return "Ready."

    def create_menus(self):
        self.create_file_menu()
        # The Actions menu owns pause while the shared preview owns frame stepping.
        for shortcut in self.shortcuts:
            if shortcut.key().toString() == "Space":
                shortcut.setEnabled(False)
        for key, callback in (("S", self.save_piece_settings), ("R", self.reload_piece_settings)):
            for parent in (self, self.piece_calibration_window):
                shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), parent)
                shortcut.setAutoRepeat(False)
                shortcut.activated.connect(callback)
                self.shortcuts.append(shortcut)
        actions_menu = self.menuBar().addMenu("&Actions")
        home_action = actions_menu.addAction("Home")
        home_action.triggered.connect(
            lambda _checked=False: self.statusBar().showMessage(self.sender.move_arm_home()))
        for pose_name in robot.robot_client.GRIPPER_POSE_NAMES:
            action = actions_menu.addAction(f"gripper_{pose_name}")
            action.triggered.connect(lambda _checked=False, pose_name=pose_name:
                                     self.statusBar().showMessage(self.sender.gripper(pose_name)))
        actions_menu.addSeparator()
        self.pause_action = actions_menu.addAction("Pause")
        self.pause_action.setCheckable(True)
        self.pause_action.setShortcut(QtGui.QKeySequence("Space"))
        self.pause_action.setAutoRepeat(False)
        self.pause_action.triggered.connect(self.toggle_pause)

        self.create_board_view_menu()
        windows_menu = self.menuBar().addMenu("&Windows")
        self.window_actions = {}
        for label, dialog in (("Piece calibration", self.piece_calibration_window),
                               ("Joint offsets", self.offset_window)):
            action = windows_menu.addAction(label)
            action.triggered.connect(lambda _checked=False, dialog=dialog, action=action:
                                     self.show_window(dialog, action))
            dialog.finished.connect(lambda _result, action=action: action.setEnabled(True))
            self.window_actions[label] = action

    def piece_settings(self):
        settings = self.piece_controls.settings()
        settings.update(self.piece_controls.display_settings())
        return settings

    def invalidate_pieces(self):
        self.piece_tracker.reset()
        super().invalidate_pieces()

    def begin_color_pick(self, color, color_range_controls):
        if self.pending_color_pick_controls is color_range_controls:
            self.cancel_color_pick()
        else:  # Switch to this color and freeze the original image for sampling.
            self.finish_color_pick()
            if self.frame is not None:
                self.pending_color_pick_controls = color_range_controls
                self.pending_color_pick_color = color
                self.color_pick_frame = self.frame.copy()
                self.color_pick_quit_shortcuts = self.quit_action.shortcuts()
                self.quit_action.setShortcuts([
                    key for key in self.color_pick_quit_shortcuts if key != QtGui.QKeySequence("Escape")])
                for shortcut in self.color_pick_cancel_shortcuts:
                    shortcut.setEnabled(True)
                color_range_controls.pick_button.setChecked(True)
                self.image.setCursor(QtCore.Qt.CrossCursor)
                self.image.set_targets([])
                self.show_frame(self.color_pick_frame)
                self.preview_dirty = True
                self.piece_controls.status.setText(
                    f"Click one pixel for {color.title()} (±10%). "
                    "Escape or right-click cancels.")
            else:  # Color sampling needs an image to pick from.
                color_range_controls.pick_button.setChecked(False)
                self.piece_controls.status.setText("Load an image before picking a color.")

    def finish_color_pick(self):
        if self.pending_color_pick_controls is not None:
            self.pending_color_pick_controls.pick_button.setChecked(False)
            self.pending_color_pick_controls = None
            self.pending_color_pick_color = None
            self.color_pick_frame = None
            self.image.unsetCursor()
            self.quit_action.setShortcuts(self.color_pick_quit_shortcuts)
            for shortcut in self.color_pick_cancel_shortcuts:
                shortcut.setEnabled(False)
            self.invalidate_pieces()

    def cancel_color_pick(self):
        if self.pending_color_pick_controls is not None:
            self.finish_color_pick()
            self.piece_controls.status.setText("Color pick cancelled.")

    def eventFilter(self, watched, event):
        event_handled = False
        if (watched is self.image and self.pending_color_pick_controls is not None
                and event.type() == QtCore.QEvent.MouseButtonPress):
            if event.button() == QtCore.Qt.LeftButton:
                source_position = self.image.source_position(event.pos())
                image_x_px = int(round(source_position.x()))
                image_y_px = int(round(source_position.y()))
                if (0 <= image_x_px < self.color_pick_frame.shape[1]
                        and 0 <= image_y_px < self.color_pick_frame.shape[0]):
                    color = self.pending_color_pick_color
                    sampled_channels = self.pending_color_pick_controls.apply_picked_color(
                        self.color_pick_frame[image_y_px, image_x_px])
                    self.finish_color_pick()
                    self.piece_controls.status.setText(
                        f"Picked {color.title()}: HSV {sampled_channels['hsv']}, "
                        f"Lab {sampled_channels['lab']}. Limits set to ±10%. Use Save to keep them.")
                event_handled = True
            elif event.button() == QtCore.Qt.RightButton:
                self.cancel_color_pick()
                event_handled = True
        if not event_handled:
            event_handled = super().eventFilter(watched, event)
        return event_handled

    def tick(self):
        if (self.pending_color_pick_controls is not None
                and (not self.pending_color_pick_controls.isVisible()
                     or not self.pending_color_pick_controls.pick_button.isChecked())):
            self.cancel_color_pick()
        if self.pending_color_pick_controls is None:
            super().tick()
        else:  # Keep robot feedback responsive while the picker holds its image snapshot.
            message = self.sender.process_ros_events()
            if message:
                self.statusBar().showMessage(message)
            self.update_robot_controls()

    def reset_frame_processing(self):
        self.cancel_color_pick()
        super().reset_frame_processing()
        self.piece_controls.update_parameter_connections({})

    def process_frame(self, frame, sequence, observation_timestamp, *, reset_detection=False):
        if self.pending_color_pick_controls is None or reset_detection:
            super().process_frame(
                frame, sequence, observation_timestamp, reset_detection=reset_detection)
        else:  # Keep the image snapshot fixed while picking a calibration color.
            self.update_robot_controls()

    def save_piece_settings(self):
        try:
            camera.piece_detection.save_settings(camera.piece_detection.SETTINGS_FILE, self.piece_controls.settings())
        except (OSError, ValueError) as error:
            self.piece_controls.status.setText(f"Could not save piece settings: {error}")
        else:  # The piece settings were saved successfully.
            self.piece_controls.status.setText("Saved color and algorithm settings for all four colors.")

    def reload_piece_settings(self):
        self.cancel_color_pick()
        try:
            settings = camera.piece_detection.load_settings(camera.piece_detection.SETTINGS_FILE)
        except (OSError, ValueError) as error:
            self.piece_controls.status.setText(f"Could not reload piece settings: {error}")
        else:  # The piece settings were loaded successfully.
            self.piece_controls.apply_settings(settings)
            self.piece_controls.status.setText("Reloaded color and algorithm settings for all four colors.")

    def show_window(self, dialog, action):
        action.setEnabled(False)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def update_menu_state(self):
        self.pause_action.setChecked(self.paused)

    def tilt_d_for_position(self, position):
        position_xy = position[:2] if position is not None else None
        try:
            return robot.tilt_ranges.choose_tilt_d(
                [position_xy], camera.board_window.TILT_TABLE_HEIGHTS[0])
        except ValueError as error:
            self.statusBar().showMessage(f"Cannot move robot: {error}.")
            return None

    def move_robot_to(self, position, *, piece=None):
        gripper_tilt_d = self.tilt_d_for_position(position)
        if gripper_tilt_d is not None:
            pickup_position = numpy.asarray(position, dtype=float).copy()
            pickup_position[2] += camera.board_window.PICKUP_HEIGHT
            lifted_position = pickup_position.copy()
            lifted_position[2] += camera.board_window.LIFT_HEIGHT
            try:
                lifted_tilt_d = robot.tilt_ranges.choose_tilt_d(
                    [lifted_position[:2]], camera.board_window.TILT_TABLE_HEIGHTS[1],
                    preferred_tilt_d=gripper_tilt_d)
                pieces = self.piece_snapshot(piece) if piece is not None else ()
            except ValueError as error:
                self.statusBar().showMessage(f"Cannot move robot: {error}.")
            else:  # Nominal coordinates are ready; C++ will apply execution calibration.
                field_distances = numpy.linalg.norm(
                    camera.board_window.FIELD_POSITIONS[:, :2] - pickup_position[:2], axis=1)
                nearest_field_index = int(numpy.argmin(field_distances))
                self.sender.calibration_group = "board"
                self.sender.calibration_field_index = (
                    nearest_field_index if field_distances[nearest_field_index] <= OFFSET_MATCH_DISTANCE else -1)
                if self.sender.calibration_field_index >= 0:
                    self.sender.calibration_sample_id = next(
                        (record["sample_id"] for record in self.saved_offsets
                         if record["field_index"] == self.sender.calibration_field_index), "")
                else:  # Arbitrary coordinates only reuse an anchor within the matching distance.
                    nearby_samples = [record for record in self.saved_offsets
                                      if numpy.linalg.norm(numpy.asarray(record["position"][:2]) - pickup_position[:2])
                                      <= OFFSET_MATCH_DISTANCE]
                    self.sender.calibration_sample_id = min(
                        nearby_samples, key=lambda record: numpy.linalg.norm(
                            numpy.asarray(record["position"][:2]) - pickup_position[:2]))[
                                "sample_id"] if nearby_samples else ""
                message = self.sender.plan(
                    pickup_position, lifted_position, pickup_tilt_d=gripper_tilt_d,
                    lifted_tilt_d=lifted_tilt_d, move_to_pickup_only=True, pieces=pieces)
                self.statusBar().showMessage(message)
                self.offset_controls.update_offsets()

    def move_piece_to_field(self, piece):
        field_id, accepted = QtWidgets.QInputDialog.getInt(
            self, "Move piece to field", "Destination field ID:", 0, 0, len(camera.board_window.FIELD_POSITIONS) - 1)
        if accepted:
            self.move_piece(piece, field_id=field_id)

    def restore_settings(self):
        self.offset_controls.offset_apply_timer.stop()
        self.statusBar().showMessage(self.sender.restore_joint_calibration_settings())
        self.synchronize_joint_calibration()
        self.offset_controls.update_offsets()

    def delete_marker(self, marker):
        self.statusBar().showMessage(self.sender.delete_joint_calibration(marker.record["sample_id"]))

    def show_context_menu(self, piece, image_position, global_position):
        # Pin the displayed snapshot while the menu's nested event loop runs.
        self.menu_open = True
        try:
            menu = QtWidgets.QMenu(self)
            moves = {}

            def add_move_action(label, callback, enabled):
                action = menu.addAction(label)
                action.setEnabled(enabled)
                moves[action] = callback

            marker = self.image.marker_at(image_position)
            delete = menu.addAction("delete marker") if marker is not None else None
            if delete is not None:
                marker_contact_position = numpy.asarray(marker.record["position"], dtype=float).copy()
                marker_contact_position[2] -= camera.board_window.PICKUP_HEIGHT
                add_move_action("move to marker", lambda: self.move_robot_to(marker_contact_position), True)
                menu.addSeparator()
            projection = self.board_observation.projection
            field = self.image.field_at(image_position)
            field_target = (projection.position_at(self.board_observation.field_centers_px[field])
                            if field is not None and projection is not None else None)
            if field is not None:
                add_move_action(f"Move robot to field {field}",
                                lambda: self.move_robot_to(field_target), field_target is not None)
            target = (projection.position_at((image_position.x(), image_position.y()))
                      if projection is not None else None)
            if target is None:
                move_position = menu.addAction("Position unavailable — keep the ArUco markers visible")
                move_position.setEnabled(False)
            else:  # The target is a measured position between board fields.
                x, y, z = target * 1000.0
                add_move_action(f"Move robot to X={x:.1f} Y={y:.1f} Z={z:.1f} mm",
                                lambda: self.move_robot_to(target), True)
            range_position = piece.board_position if piece is not None else target
            range_position_xy = range_position[:2] if range_position is not None else None
            distance = robot.tilt_ranges.distance_from_shoulder_xy(range_position_xy)
            distance_text = "unavailable" if distance is None else f"{distance * 1000:.1f} mm"
            menu.addAction(f"Distance to robot: {distance_text}").setEnabled(False)
            for label, height in zip(("board", "lifted"), camera.board_window.TILT_TABLE_HEIGHTS):
                tilt_range_text = self.tilt_range_text(range_position_xy, height)
                menu.addAction(f"Tilt range ({label}, Z={height * 1000:g} mm): {tilt_range_text}").setEnabled(False)
            menu.addSeparator()
            if piece is not None:
                add_move_action("Move robot to piece",
                                lambda: self.move_robot_to(piece.board_position, piece=piece),
                                piece.board_position is not None)
                add_move_action("Move piece to field…", lambda: self.move_piece_to_field(piece),
                                piece.board_position is not None)
            selected = menu.exec_(global_position)
            if delete is not None and selected == delete:
                self.delete_marker(marker)
            elif selected in moves:
                moves[selected]()
        finally:
            self.menu_open = False

    def update_robot_controls(self):
        self.synchronize_joint_calibration()
        self.offset_controls.update_offsets()

    def tilt_range_text(self, position_xy, height):
        if position_xy is not None:
            if robot.tilt_ranges.tilt_range_tables is not None:
                try:
                    tilt_range = robot.tilt_ranges.tilt_range_at(position_xy, height)
                except ValueError as error:
                    message = str(error)
                else:  # A table entry is available; describe its retained tilt range.
                    if tilt_range.reachable:
                        message = (f"{numpy.rad2deg(tilt_range.min_tilt_r):.1f}° to "
                                   f"{numpy.rad2deg(tilt_range.max_tilt_r):.1f}°")
                    else:  # The table entry has no reachable tilt range.
                        message = "unreachable"
            else:  # The table request or ROS connection has no usable response yet.
                message = (self.sender.tilt_table_status_message if self.sender.node is not None
                           else self.sender.ros_initialization_error)
        else:  # The requested board position is unavailable.
            message = "position unavailable"
        return message

    def draw_model(self, frame):
        preview = super().draw_model(frame).copy()
        marker_matches = self.board_observation.marker_matches if self.recognition_enabled else []
        calibration_measurements = camera.board_window.measure_aruco_rgb_channels(self.frame, marker_matches)
        self.piece_controls.update_parameter_connections(calibration_measurements)
        crop_left_px, crop_top_px = self.frame_crop.origin_px
        calibration_label_baseline_px = crop_top_px + (65 if self.show_fps else 30)
        if self.show_pieces:
            piece_counts_by_color = {
                color: sum(piece.color == color for piece in self.board_observation.detected_pieces)
                for color in ("blue", "red", "green", "yellow")
            }
            piece_counts_text = "  ".join(
                f"{color[0].upper()}:{piece_count}" for color, piece_count in piece_counts_by_color.items())
            camera.preview_dialog.draw_label(preview, piece_counts_text,
                                             (crop_left_px + 10, calibration_label_baseline_px))
            calibration_label_baseline_px += 35
        mean_rgb_values = tuple(calibration_measurements[measurement_name]
                                for measurement_name in ("aruco_mean_red", "aruco_mean_green", "aruco_mean_blue"))
        if all(has_value(channel_value) for channel_value in mean_rgb_values):
            aruco_rgb_text = "ArUco RGB: " + ", ".join(f"{channel_value:.1f}" for channel_value in mean_rgb_values)
        else:  # Marker pixels are unavailable until board markers are detected.
            aruco_rgb_text = "ArUco RGB: unavailable"
        camera.preview_dialog.draw_label(preview, aruco_rgb_text, (crop_left_px + 10, calibration_label_baseline_px))
        return preview

    def draw_robot_overlay(self, preview, projection):
        pickup_zero_tilt_outer_radius = robot.tilt_ranges.pickup_zero_tilt_outer_radius
        if pickup_zero_tilt_outer_radius is not None:
            draw_tilt_circle(preview, projection, robot.tilt_ranges.tilt_range_tables.shoulder_position,
                             pickup_zero_tilt_outer_radius)

    def closeEvent(self, event):
        self.finish_color_pick()
        self.timer.stop()
        self.piece_calibration_window.close()
        self.offset_window.close()
        super().closeEvent(event)


class BadCountScanThread(QtCore.QThread):
    image_processed = QtCore.pyqtSignal(int, object, bool)

    def __init__(self, image_paths, piece_settings, board_configuration_path,
                 expected_piece_count=4, parent=None):
        super().__init__(parent)
        self.image_paths = list(image_paths)
        self.piece_settings = copy.deepcopy(piece_settings)
        self.piece_settings["display_elements"] = {
            key: False for key, _label in camera.piece_detection.DISPLAY_ELEMENTS}
        self.piece_settings["blend_percents"] = {color: 0 for color in camera.piece_detection.COLORS}
        self.board_configuration_path = pathlib.Path(board_configuration_path)
        self.expected_piece_count = expected_piece_count
        self.processed_image_counter = 0
        self.key_image_paths = set()
        self.skipped_image_errors_by_path = {}
        self.scan_error = None
        self.scan_was_cancelled = False

    def count_image_pieces(self, image_path, mapper, detectors, camera_calibration):
        frame, saved_crop_geometry = camera.frame_crop.load_image(image_path)
        frame_crop = camera.frame_crop.FixedFrameCrop()
        if saved_crop_geometry is not None:
            frame_crop.restore(saved_crop_geometry)
        camera_matrix, distortion = camera_calibration.for_size(frame.shape[1::-1])
        crop_matches = camera.board_window.detect_markers(frame_crop.extract(frame), detectors)
        marker_matches = [(dictionary_name, marker_id, frame_crop.to_source_points(corners))
                          for dictionary_name, marker_id, corners in crop_matches]
        board_mapping = mapper.map_to_frame(marker_matches)
        if board_mapping is None:
            raise ValueError("Board mapping unavailable: saved ArUco markers are needed.")
        robot_to_camera_pose = camera.board_window.estimate_robot_to_camera_pose(
            marker_matches, camera_matrix, distortion)
        has_four_markers = len({marker_id for _name, marker_id, _corners in marker_matches
                                if marker_id in camera.board_window.ARUCOS}) >= 4
        if frame_crop.bounds_px is None and has_four_markers and robot_to_camera_pose is not None:
            marker_corners_px = [corners for _name, marker_id, corners in marker_matches
                                 if marker_id in camera.board_window.ARUCOS]
            frame_crop.establish(frame, board_mapping[1], marker_corners_px)
        observation = camera.board_window.detect_board_observation(
            frame, marker_matches, camera_matrix, distortion,
            robot_to_camera_pose=robot_to_camera_pose, mapping=board_mapping,
            piece_settings=self.piece_settings, frame_crop=frame_crop)
        piece_counts_by_color = {
            color: sum(piece.color == color for piece in observation.detected_pieces)
            for color in camera.piece_detection.COLORS}
        return piece_counts_by_color

    def run(self):
        try:
            mapper = camera.camera_mapping.BoardMapping(self.board_configuration_path)
            detectors = camera.board_window.load_detectors(self.board_configuration_path)
            camera_calibration = camera.camera_calibration.CameraModel()
            while self.processed_image_counter < len(self.image_paths) and not self.isInterruptionRequested():
                image_path = self.image_paths[self.processed_image_counter]
                has_bad_piece_count = False
                try:
                    piece_counts_by_color = self.count_image_pieces(image_path, mapper, detectors, camera_calibration)
                except (OSError, ValueError, RuntimeError, cv2.error) as error:
                    self.skipped_image_errors_by_path[image_path] = str(error)
                else:  # Zero pieces is allowed; any visible color should have four pieces.
                    has_bad_piece_count = any(
                        piece_count > 0 and piece_count != self.expected_piece_count
                        for piece_count in piece_counts_by_color.values())
                    if has_bad_piece_count:
                        self.key_image_paths.add(image_path)
                self.processed_image_counter += 1
                self.image_processed.emit(self.processed_image_counter, image_path, has_bad_piece_count)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.scan_error = str(error)
        finally:
            self.scan_was_cancelled = self.isInterruptionRequested()


class ImageBoardCalibrationWindow(camera.calibration_images.ImageCalibrationControls, BoardCalibrationWindow):
    """Board calibration tools with the saved-image browser."""

    def __init__(self, *args, **kwargs):
        self.bad_count_scan_thread = None
        self.close_after_bad_count_scan = False
        super().__init__(*args, **kwargs)
        scan_layout = QtWidgets.QHBoxLayout()
        self.bad_count_scan_button = QtWidgets.QPushButton("Set Key on bad counts")
        self.bad_count_scan_button.setToolTip(
            "Replace existing keys with images where any color has a nonzero piece count other than 4. "
            "The scan uses a snapshot of the current calibration for every color.")
        self.bad_count_scan_button.clicked.connect(self.handle_bad_count_scan_button)
        scan_layout.addWidget(self.bad_count_scan_button)
        self.bad_count_scan_status_label = QtWidgets.QLabel()
        self.bad_count_scan_status_label.setWordWrap(True)
        self.bad_count_scan_status_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        scan_layout.addWidget(self.bad_count_scan_status_label, 1)
        self.controls_layout.insertLayout(1, scan_layout)
        self.image_browser.selection_changed.connect(self.update_bad_count_scan_controls)
        self.update_bad_count_scan_controls()

    def select_saved_image(self, image_path, browsing):
        self.cancel_color_pick()
        super().select_saved_image(image_path, browsing)

    def handle_bad_count_scan_button(self):
        if self.bad_count_scan_thread is None:
            if self.image_browser.image_paths:
                try:
                    piece_settings = camera.piece_detection.validate_settings(self.piece_controls.settings())
                except (ValueError, TypeError, KeyError) as error:
                    self.bad_count_scan_status_label.setText(f"Cannot start scan: {error}")
                else:  # Start from one validated calibration snapshot and replace existing keys.
                    if hasattr(self, "cancel_color_pick"):
                        self.cancel_color_pick()
                    self.image_browser.key_image_paths.clear()
                    self.image_browser.update_key_markers()
                    self.bad_count_scan_thread = BadCountScanThread(
                        self.image_browser.image_paths, piece_settings, camera.board_window.BOARD_YAML, parent=self)
                    self.bad_count_scan_thread.image_processed.connect(self.report_bad_count_scan_progress)
                    self.bad_count_scan_thread.finished.connect(self.finish_bad_count_scan)
                    self.bad_count_scan_button.setText("Cancel scan")
                    self.bad_count_scan_status_label.setToolTip("")
                    self.bad_count_scan_status_label.setText(
                        f"Scanning: 0 / {len(self.image_browser.image_paths)} images | 0 keys")
                    self.update_bad_count_scan_controls()
                    self.bad_count_scan_thread.start()
            else:  # New saved images can be discovered with Refresh folders.
                self.bad_count_scan_status_label.setText("No saved images to scan.")
        else:  # Let the worker complete its current image before stopping safely.
            self.bad_count_scan_thread.requestInterruption()
            self.bad_count_scan_status_label.setText("Stopping scan after the current image…")
            self.update_bad_count_scan_controls()

    def report_bad_count_scan_progress(self, processed_image_counter, image_path, has_bad_piece_count):
        if self.bad_count_scan_thread is not None:
            if has_bad_piece_count:
                self.image_browser.key_image_paths.add(image_path)
                self.image_browser.update_key_markers()
            if not self.bad_count_scan_thread.isInterruptionRequested():
                self.bad_count_scan_status_label.setText(
                    f"Scanning: {processed_image_counter} / {len(self.bad_count_scan_thread.image_paths)} images | "
                    f"{len(self.image_browser.key_image_paths)} keys | "
                    f"{len(self.bad_count_scan_thread.skipped_image_errors_by_path)} skipped")
            self.update_bad_count_scan_controls()

    def finish_bad_count_scan(self):
        if self.bad_count_scan_thread is not None:
            completed_scan_thread = self.bad_count_scan_thread
            self.image_browser.key_image_paths = set(completed_scan_thread.key_image_paths)
            self.image_browser.update_key_markers()
            if completed_scan_thread.scan_error is None:
                scan_outcome = "Scan stopped" if completed_scan_thread.scan_was_cancelled else "Scan complete"
                scan_message = (
                    f"{scan_outcome}: {completed_scan_thread.processed_image_counter} / "
                    f"{len(completed_scan_thread.image_paths)} images | "
                    f"{len(self.image_browser.key_image_paths)} keys | "
                    f"{len(completed_scan_thread.skipped_image_errors_by_path)} skipped")
            else:  # A configuration error prevented normal scanning.
                scan_message = f"Scan failed: {completed_scan_thread.scan_error}"
            self.bad_count_scan_status_label.setText(scan_message)
            self.bad_count_scan_status_label.setToolTip("\n".join(
                f"{image_path}: {error}"
                for image_path, error in completed_scan_thread.skipped_image_errors_by_path.items()))
            self.bad_count_scan_thread = None
            self.bad_count_scan_button.setText("Set Key on bad counts")
            self.update_bad_count_scan_controls()
            completed_scan_thread.deleteLater()
            if self.close_after_bad_count_scan:
                self.close()

    def update_bad_count_scan_controls(self, *_arguments):
        scan_running = self.bad_count_scan_thread is not None
        if scan_running:
            for button in (self.image_browser.set_key_button, self.image_browser.delete_current_key_button,
                           self.image_browser.delete_all_keys_button, self.image_browser.refresh_button):
                button.setEnabled(False)
            self.bad_count_scan_button.setEnabled(not self.bad_count_scan_thread.isInterruptionRequested())
        else:  # Ordinary navigation restores the browser's own key and refresh controls.
            self.image_browser.update_navigation_controls()
            self.image_browser.refresh_button.setEnabled(True)
            self.bad_count_scan_button.setEnabled(bool(self.image_browser.image_paths))

    def closeEvent(self, event):
        if self.bad_count_scan_thread is None:
            super().closeEvent(event)
        else:  # Keep the window alive until its background detector has stopped.
            self.close_after_bad_count_scan = True
            self.bad_count_scan_thread.requestInterruption()
            self.bad_count_scan_status_label.setText("Stopping scan before closing…")
            self.update_bad_count_scan_controls()
            event.ignore()


def main():
    application = camera.preview_dialog.create_application()
    input_mode = camera.calibration_images.choose_input_mode("Board")
    exit_code = 0
    if input_mode is not None:
        with contextlib.ExitStack() as cleanup:
            if input_mode == "live":
                source = cleanup.enter_context(camera.preview_dialog.VideoSource(camera.board_window.CAMERA_URL))
                sender = robot.robot_client.RobotClient()
                cleanup.callback(sender.close)
                window = BoardCalibrationWindow(source, sender)
            else:  # Saved images use the actual calibration tools without camera or robot connections.
                sender = robot.robot_client.RobotClient(connect_to_ros=False)
                cleanup.callback(sender.close)
                window = ImageBoardCalibrationWindow(
                    camera.calibration_images.SavedImageSource(), sender, settings_path=IMAGE_BROWSER_SETTINGS_JSON,
                    title="Board calibration — saved images",
                    image_directory=monitoring.recording_paths.CLEAR_BOARD_IMAGES_DIRECTORY,
                    first_images_only=input_mode == "first")
            window.show()
            exit_code = application.exec_()
    return exit_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
