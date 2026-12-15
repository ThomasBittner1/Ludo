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
import camera.camera_mapping
import robot.joint_offsets
import camera.preview_dialog
import monitoring.recording_paths
import robot.robot_client
import camera.piece_detection
import helpers


CALIBRATION_WINDOW_SETTINGS_JSON = pathlib.Path(__file__).resolve().parent / "config" / "ui" / "board_calibration.json"
OFFSET_MATCH_DISTANCE = 0.01  # metres
IMAGE_BROWSER_SETTINGS_JSON = pathlib.Path(__file__).resolve().parent / "config" / "ui" / "board_images.json"


def write_joint_offsets(records):
    board_configuration = helpers.load_yaml(camera.board_window.BOARD_YAML)
    board_configuration["joint_offsets"] = records
    helpers.save_yaml(camera.board_window.BOARD_YAML, board_configuration)


def draw_tilt_circle(image, projection, shoulder, radius):
    angles = numpy.linspace(0, 2 * numpy.pi, 181)
    points = [projection.preview_at([shoulder.x + radius * numpy.cos(angle),
                                     shoulder.y + radius * numpy.sin(angle), camera.board_window.BOARD_HEIGHT])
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
        self.pending_color_pick_group = None
        self.pending_color_pick_color = None
        self.color_pick_frame = None
        super().__init__(source, sender, settings_path=settings_path, title=title)
        self.image.installEventFilter(self)
        self.color_pick_cancel_shortcuts = []
        for parent in (self, self.piece_calibration_window):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Escape"), parent)
            shortcut.setAutoRepeat(False)
            shortcut.setEnabled(False)
            shortcut.activated.connect(self.cancel_color_pick)
            self.color_pick_cancel_shortcuts.append(shortcut)
            self.shortcuts.append(shortcut)

    def display_defaults(self):
        return {attribute: default for attribute, default in super().display_defaults().items()
                if attribute != "always_calculate"}

    def create_controls(self, piece_settings, piece_message, display_state):
        self.piece_calibration_window = QtWidgets.QDialog(self)
        self.piece_calibration_window.setWindowTitle("Piece calibration")
        self.piece_calibration_window.resize(520, 900)
        self.piece_controls = camera.piece_detection.ControlsDialog(
            piece_settings, camera.piece_detection.SETTINGS_FILE, parent=self.piece_calibration_window,
            display_settings=display_state)
        self.piece_controls.status.setText(piece_message)
        calibration_layout = QtWidgets.QVBoxLayout(self.piece_calibration_window)
        calibration_layout.addWidget(self.piece_controls)
        self.piece_controls.settings_changed.connect(self.invalidate_pieces)
        self.piece_controls.color_pick_requested.connect(self.begin_color_pick)
        self.piece_controls.save_requested.connect(self.save_piece_settings)
        self.piece_controls.reload_requested.connect(self.reload_piece_settings)
        self.image.context_menu.connect(self.show_context_menu)
        self.offset_window = QtWidgets.QDialog(self)
        self.offset_window.setWindowTitle("Joint offsets")
        self.offset_window.resize(460, 250)
        self.offset_controls = robot.joint_offsets.JointOffsetControls(
            self.sender, tilt_degrees_for_position=self.tilt_degrees_for_position,
            is_menu_open=lambda: self.menu_open, parent=self.offset_window)
        self.offset_controls.message.connect(self.statusBar().showMessage)
        self.offset_controls.save_button.clicked.connect(self.save_offsets)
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
        settings["isolated_group_selection"] = self.piece_controls.isolated_group_selection
        return settings

    def invalidate_pieces(self):
        self.piece_tracker.reset()
        super().invalidate_pieces()

    def begin_color_pick(self, color, group_controls):
        if self.pending_color_pick_group is group_controls:
            self.cancel_color_pick()
        else:  # Switch to this group and freeze the original image for sampling.
            self.finish_color_pick()
            if self.frame is not None:
                self.pending_color_pick_group = group_controls
                self.pending_color_pick_color = color
                self.color_pick_frame = self.frame.copy()
                self.color_pick_quit_shortcuts = self.quit_action.shortcuts()
                self.quit_action.setShortcuts([
                    key for key in self.color_pick_quit_shortcuts if key != QtGui.QKeySequence("Escape")])
                for shortcut in self.color_pick_cancel_shortcuts:
                    shortcut.setEnabled(True)
                group_controls.pick_button.setChecked(True)
                self.image.setCursor(QtCore.Qt.CrossCursor)
                self.image.set_targets([], None)
                self.show_frame(self.color_pick_frame)
                self.preview_dirty = True
                self.piece_controls.status.setText(
                    f"Click one pixel for {color.title()} {group_controls.title()} (±10%). "
                    "Escape or right-click cancels.")
            else:  # A calibration group needs an image before its color can be sampled.
                group_controls.pick_button.setChecked(False)
                self.piece_controls.status.setText("Load an image before picking a color.")

    def finish_color_pick(self):
        if self.pending_color_pick_group is not None:
            self.pending_color_pick_group.pick_button.setChecked(False)
            self.pending_color_pick_group = None
            self.pending_color_pick_color = None
            self.color_pick_frame = None
            self.image.unsetCursor()
            self.quit_action.setShortcuts(self.color_pick_quit_shortcuts)
            for shortcut in self.color_pick_cancel_shortcuts:
                shortcut.setEnabled(False)
            self.invalidate_pieces()

    def cancel_color_pick(self):
        if self.pending_color_pick_group is not None:
            self.finish_color_pick()
            self.piece_controls.status.setText("Color pick cancelled.")

    def eventFilter(self, watched, event):
        event_handled = False
        if (watched is self.image and self.pending_color_pick_group is not None
                and event.type() == QtCore.QEvent.MouseButtonPress):
            if event.button() == QtCore.Qt.LeftButton:
                source_position = self.image.source_position(event.pos())
                image_x_px = int(round(source_position.x()))
                image_y_px = int(round(source_position.y()))
                if (0 <= image_x_px < self.color_pick_frame.shape[1]
                        and 0 <= image_y_px < self.color_pick_frame.shape[0]):
                    color = self.pending_color_pick_color
                    group_title = self.pending_color_pick_group.title()
                    sampled_channels = self.pending_color_pick_group.apply_picked_color(
                        self.color_pick_frame[image_y_px, image_x_px])
                    self.finish_color_pick()
                    self.piece_controls.status.setText(
                        f"Picked {color.title()} {group_title}: HSV {sampled_channels['hsv']}, "
                        f"Lab {sampled_channels['lab']}. Limits set to ±10%. Use Save to keep them.")
                event_handled = True
            elif event.button() == QtCore.Qt.RightButton:
                self.cancel_color_pick()
                event_handled = True
        if not event_handled:
            event_handled = super().eventFilter(watched, event)
        return event_handled

    def tick(self):
        if (self.pending_color_pick_group is not None
                and (not self.pending_color_pick_group.isVisible() or not self.pending_color_pick_group.isChecked())):
            self.cancel_color_pick()
        if self.pending_color_pick_group is None:
            super().tick()
        else:  # Keep robot feedback responsive while the picker holds its image snapshot.
            message = self.sender.process_ros_events()
            if message:
                self.statusBar().showMessage(message)
            self.update_robot_controls()

    def reset_frame_processing(self):
        self.cancel_color_pick()
        super().reset_frame_processing()

    def process_frame(self, frame, sequence, observation_timestamp, *, reset_detection=False):
        if self.pending_color_pick_group is None or reset_detection:
            observation = super().process_frame(
                frame, sequence, observation_timestamp, reset_detection=reset_detection)
        else:  # Keep the image snapshot fixed while picking a calibration color.
            self.update_robot_controls()
            observation = self.board_observation
        return observation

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

    def tilt_degrees_for_position(self, position):
        try:
            return self.sender.choose_tilt_degrees([(position, camera.board_window.TILT_TABLE_HEIGHTS[0])])
        except ValueError as error:
            self.statusBar().showMessage(f"Cannot move robot: {error}.")
            return None

    def set_saved_offsets(self, records, *, persist=False):
        if persist:
            robot.joint_offsets.OffsetMap(records, camera.board_window.FIELD_POSITIONS)
            write_joint_offsets(records)
        super().set_saved_offsets(records)

    def move_robot_to(self, position, *, piece=None):
        gripper_tilt_degrees = self.tilt_degrees_for_position(position)
        if gripper_tilt_degrees is not None:
            pickup_position_m = numpy.asarray(position, dtype=float).copy()
            pickup_position_m[2] += camera.board_window.PICKUP_HEIGHT
            lifted_position_m = pickup_position_m.copy()
            lifted_position_m[2] += camera.board_window.LIFT_HEIGHT
            try:
                lifted_tilt_degrees = self.sender.choose_tilt_degrees(
                    [(lifted_position_m, camera.board_window.TILT_TABLE_HEIGHTS[1])], preferred_tilt_degrees=gripper_tilt_degrees)
                pieces = self.piece_snapshot(piece, gripper_tilt_degrees) if piece is not None else ()
            except ValueError as error:
                self.statusBar().showMessage(f"Cannot move robot: {error}.")
            else:  # The target and its tilt angles are ready for planning.
                # Match the three decimals displayed by the degree controls.
                joint_offsets_degrees = numpy.round(robot.joint_offsets.interpolate(pickup_position_m, self.offset_mapping), 3)
                previous_operation_future = self.sender.pending_operation_future
                message = self.sender.plan(pickup_position_m, lifted_position_m, pickup_tilt_degrees=gripper_tilt_degrees,
                                           lifted_tilt_degrees=lifted_tilt_degrees, joint_offsets_degrees=joint_offsets_degrees,
                                           move_to_pickup_only=True,
                                           pieces=pieces, grasp_height=camera.board_window.PICKUP_HEIGHT)
                self.statusBar().showMessage(message)
                if self.sender.pending_operation_future is not previous_operation_future:
                    self.offset_controls.update_offsets()
                    for edit, value in zip(self.offset_controls.offset_edits, joint_offsets_degrees):
                        edit.blockSignals(True)
                        edit.setText(f"{value:.3f}")
                        edit.blockSignals(False)

    def move_piece_to_field(self, piece):
        field_id, accepted = QtWidgets.QInputDialog.getInt(
            self, "Move piece to field", "Destination field ID:", 0, 0, len(camera.board_window.FIELD_POSITIONS) - 1)
        if accepted:
            self.move_piece(piece, field_id=field_id)

    def save_offsets(self):
        self.offset_controls.update_offsets()
        if self.offset_controls.save_button.isEnabled():
            measured_position_xy_m = self.offset_controls.last_calibration_target_m[:2].copy()
            joint_offsets_degrees = self.sender.confirmed_joint_offsets_degrees.copy()
            try:
                distances = numpy.linalg.norm(camera.board_window.FIELD_POSITIONS[:, :2] - measured_position_xy_m, axis=1)
                field_id = int(numpy.argmin(distances))
                if distances[field_id] > OFFSET_MATCH_DISTANCE:
                    raise ValueError("Move the robot to a field before saving offsets.")
                saved_offset_records = camera.board_window.load_joint_offsets()
                existing = next((index for index, offset_record in enumerate(saved_offset_records) if offset_record["field_id"] == field_id), None)
                offset_record = {"field_id": field_id,
                        "joint_offsets_deg": dict(zip(camera.board_window.ARM_JOINTS, joint_offsets_degrees.tolist()))}
                if existing is not None:
                    confirmation_answer = QtWidgets.QMessageBox.question(
                        self, "Overwrite offsets?",
                        f"Overwrite saved offsets for field {field_id}?",
                        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
                    if confirmation_answer == QtWidgets.QMessageBox.Yes:
                        saved_offset_records[existing] = offset_record
                    else:  # The overwrite was declined; leave the saved offsets unchanged.
                        return
                else:  # This field has no saved offsets yet.
                    saved_offset_records.append(offset_record)
                self.set_saved_offsets(saved_offset_records, persist=True)
                self.statusBar().showMessage(f"Saved offsets for field {field_id} to {camera.board_window.BOARD_YAML.name}.")
            except (OSError, ValueError, TypeError, KeyError) as error:
                self.statusBar().showMessage(f"Could not save offsets: {error}")
        else:  # Wait for the requested robot position before saving.
            self.statusBar().showMessage("Wait for the requested offset position to be reached before saving.")

    def delete_marker(self, marker):
        try:
            records = camera.board_window.load_joint_offsets()
            if marker.record not in records:
                self.set_saved_offsets(records)
                raise ValueError("This marker is no longer in the saved joint offsets.")
            records.remove(marker.record)
            self.set_saved_offsets(records, persist=True)
            self.statusBar().showMessage("Deleted marker and its saved joint offsets.")
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.statusBar().showMessage(f"Could not delete marker: {error}")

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
                marker_position_m = camera.board_window.FIELD_POSITIONS[marker.record["field_id"]]
                add_move_action("move to marker", lambda: self.move_robot_to(marker_position_m), True)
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
            distance = self.sender.robot_distance(range_position)
            distance_text = "unavailable" if distance is None else f"{distance * 1000:.1f} mm"
            menu.addAction(f"Distance to robot: {distance_text}").setEnabled(False)
            for label, height in zip(("board", "lifted"), camera.board_window.TILT_TABLE_HEIGHTS):
                tilt_range_text = self.sender.tilt_range_text(range_position, height)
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
        self.offset_controls.update_offsets()

    def draw_robot_overlay(self, preview, projection):
        radius = self.sender.zero_tilt_radius_m_by_height.get(camera.board_window.TILT_TABLE_HEIGHTS[0])
        if radius is not None:
            draw_tilt_circle(preview, projection, self.sender.tilt_range_tables.shoulder, radius)

    def closeEvent(self, event):
        self.finish_color_pick()
        self.piece_controls.clear_group_isolation()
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
        self.board_configuration_path = pathlib.Path(board_configuration_path)
        self.expected_piece_count = expected_piece_count
        self.processed_image_counter = 0
        self.key_image_paths = set()
        self.skipped_image_errors_by_path = {}
        self.scan_error = None
        self.scan_was_cancelled = False

    def count_image_pieces(self, image_path, mapper, detectors):
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Cannot decode image: {image_path}")
        marker_matches = camera.board_window.detect_markers(frame, detectors)
        board_mapping = mapper.map_to_frame(marker_matches)
        if board_mapping is None:
            raise ValueError("Board mapping unavailable: saved ArUco markers are needed.")
        detection_region = camera.camera_mapping.create_piece_detection_region(
            frame.shape, board_mapping[1], marker_matches)
        _preview_frame, detected_pieces, _contour_count, _axis_count = camera.piece_detection.detection_preview(
            frame, self.piece_settings["colors"], shared_settings=self.piece_settings["shared"],
            region=detection_region, field_centers_px=board_mapping[0],
            display_elements={key: False for key, _label in camera.piece_detection.DISPLAY_ELEMENTS},
            blend_percents={color: 0 for color in camera.piece_detection.COLORS})
        piece_counts_by_color = {
            color: sum(piece[0] == color for piece in detected_pieces)
            for color in camera.piece_detection.COLORS}
        return piece_counts_by_color

    def run(self):
        try:
            mapper = camera.camera_mapping.BoardMapping(self.board_configuration_path)
            detectors = camera.board_window.load_detectors(self.board_configuration_path)
            while self.processed_image_counter < len(self.image_paths) and not self.isInterruptionRequested():
                image_path = self.image_paths[self.processed_image_counter]
                has_bad_piece_count = False
                try:
                    piece_counts_by_color = self.count_image_pieces(image_path, mapper, detectors)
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
