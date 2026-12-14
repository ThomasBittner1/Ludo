"""Calibrate board piece detection and robot joint offsets.

Run: python game/board_calibrate.py
"""

import contextlib
import pathlib
import sys

import cv2
import numpy
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import board_helpers
import board_preview
import calibration_images
import joint_offsets
import preview_dialog
import ros_scene
import setup.piece_detection
import yaml_helpers


GAME_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_game_preview.json"
OFFSET_MATCH_DISTANCE = 0.01  # metres
IMAGE_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_board_images_preview.json"
CLEAR_BOARD_IMAGES = pathlib.Path(__file__).resolve().parent / "clear_board_images"


def write_joint_offsets(records):
    board_configuration = yaml_helpers.load(board_helpers.BOARD_YAML)
    board_configuration["joint_offsets"] = records
    yaml_helpers.save(board_helpers.BOARD_YAML, board_configuration)


def draw_tilt_circle(image, projection, shoulder, radius):
    angles = numpy.linspace(0, 2 * numpy.pi, 181)
    points = [projection.preview_at([shoulder.x + radius * numpy.cos(angle),
                                     shoulder.y + radius * numpy.sin(angle), board_helpers.BOARD_HEIGHT])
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


class BoardCalibrationWindow(board_preview.BoardWindow):
    def __init__(self, source, sender, *, settings_path=GAME_PREVIEW_JSON, title="Game"):
        super().__init__(source, sender, settings_path=settings_path, title=title)

    def create_controls(self, piece_settings, piece_message, display_state):
        self.piece_calibration_window = QtWidgets.QDialog(self)
        self.piece_calibration_window.setWindowTitle("Piece calibration")
        self.piece_calibration_window.resize(520, 900)
        self.piece_controls = setup.piece_detection.ControlsDialog(
            piece_settings, setup.piece_detection.SETTINGS_FILE, parent=self.piece_calibration_window,
            display_settings=display_state)
        self.piece_controls.status.setText(piece_message)
        calibration_layout = QtWidgets.QVBoxLayout(self.piece_calibration_window)
        calibration_layout.addWidget(self.piece_controls)
        self.piece_controls.settings_changed.connect(self.invalidate_pieces)
        self.piece_controls.save_requested.connect(self.save_piece_settings)
        self.piece_controls.reload_requested.connect(self.reload_piece_settings)
        self.image.context_menu.connect(self.show_context_menu)
        self.offset_window = QtWidgets.QDialog(self)
        self.offset_window.setWindowTitle("Joint offsets")
        self.offset_window.resize(460, 250)
        self.offset_controls = joint_offsets.JointOffsetControls(
            self.sender, tilt_degrees_for_position=self.tilt_degrees_for_position,
            is_menu_open=lambda: self.menu_open, compact=True, parent=self.offset_window)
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
        for pose_name in ros_scene.GRIPPER_POSE_NAMES:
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

    def save_piece_settings(self):
        try:
            setup.piece_detection.save_settings(setup.piece_detection.SETTINGS_FILE, self.piece_controls.settings())
        except (OSError, ValueError) as error:
            self.piece_controls.status.setText(f"Could not save piece settings: {error}")
        else:  # The piece settings were saved successfully.
            self.piece_controls.status.setText("Saved color and algorithm settings for all four colors.")

    def reload_piece_settings(self):
        try:
            settings = setup.piece_detection.load_settings(setup.piece_detection.SETTINGS_FILE)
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
            return self.sender.choose_tilt_degrees([(position, board_helpers.TILT_TABLE_HEIGHTS[0])])
        except ValueError as error:
            self.statusBar().showMessage(f"Cannot move robot: {error}.")
            return None

    def set_saved_offsets(self, records, *, persist=False):
        if persist:
            joint_offsets.OffsetMap(records, board_helpers.FIELD_POSITIONS)
            write_joint_offsets(records)
        super().set_saved_offsets(records)

    def move_robot_to(self, position, *, piece=None):
        gripper_tilt_degrees = self.tilt_degrees_for_position(position)
        if gripper_tilt_degrees is not None:
            pickup_position_m = numpy.asarray(position, dtype=float).copy()
            pickup_position_m[2] += board_helpers.PICKUP_HEIGHT
            lifted_position_m = pickup_position_m.copy()
            lifted_position_m[2] += board_helpers.LIFT_HEIGHT
            try:
                lifted_tilt_degrees = self.sender.choose_tilt_degrees(
                    [(lifted_position_m, board_helpers.TILT_TABLE_HEIGHTS[1])], preferred_tilt_degrees=gripper_tilt_degrees)
                pieces = self.piece_snapshot(piece, gripper_tilt_degrees) if piece is not None else ()
            except ValueError as error:
                self.statusBar().showMessage(f"Cannot move robot: {error}.")
            else:  # The target and its tilt angles are ready for planning.
                # Match the three decimals displayed by the degree controls.
                joint_offsets_degrees = numpy.round(joint_offsets.interpolate(pickup_position_m, self.offset_mapping), 3)
                previous_operation_future = self.sender.pending_operation_future
                message = self.sender.plan(pickup_position_m, lifted_position_m, pickup_tilt_degrees=gripper_tilt_degrees,
                                           lifted_tilt_degrees=lifted_tilt_degrees, joint_offsets_degrees=joint_offsets_degrees,
                                           move_to_pickup_only=True,
                                           pieces=pieces, grasp_height=board_helpers.PICKUP_HEIGHT)
                self.statusBar().showMessage(message)
                if self.sender.pending_operation_future is not previous_operation_future:
                    self.offset_controls.update_offsets()
                    for edit, value in zip(self.offset_controls.offset_edits, joint_offsets_degrees):
                        edit.blockSignals(True)
                        edit.setText(f"{value:.3f}")
                        edit.blockSignals(False)

    def move_piece_to_field(self, piece):
        field_id, accepted = QtWidgets.QInputDialog.getInt(
            self, "Move piece to field", "Destination field ID:", 0, 0, len(board_helpers.FIELD_POSITIONS) - 1)
        if accepted:
            self.move_piece(piece, field_id=field_id)

    def save_offsets(self):
        self.offset_controls.update_offsets()
        if self.offset_controls.save_button.isEnabled():
            measured_position_xy_m = self.offset_controls.last_calibration_target_m[:2].copy()
            joint_offsets_degrees = self.sender.confirmed_joint_offsets_degrees.copy()
            try:
                distances = numpy.linalg.norm(board_helpers.FIELD_POSITIONS[:, :2] - measured_position_xy_m, axis=1)
                field_id = int(numpy.argmin(distances))
                if distances[field_id] > OFFSET_MATCH_DISTANCE:
                    raise ValueError("Move the robot to a field before saving offsets.")
                saved_offset_records = board_helpers.load_joint_offsets()
                existing = next((index for index, offset_record in enumerate(saved_offset_records) if offset_record["field_id"] == field_id), None)
                offset_record = {"field_id": field_id,
                        "joint_offsets_deg": dict(zip(board_helpers.ARM_JOINTS, joint_offsets_degrees.tolist()))}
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
                self.statusBar().showMessage(f"Saved offsets for field {field_id} to {board_helpers.BOARD_YAML.name}.")
            except (OSError, ValueError, TypeError, KeyError) as error:
                self.statusBar().showMessage(f"Could not save offsets: {error}")
        else:  # Wait for the requested robot position before saving.
            self.statusBar().showMessage("Wait for the requested offset position to be reached before saving.")

    def delete_marker(self, marker):
        try:
            records = board_helpers.load_joint_offsets()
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
                marker_position_m = board_helpers.FIELD_POSITIONS[marker.record["field_id"]]
                add_move_action("move to marker", lambda: self.move_robot_to(marker_position_m), True)
                menu.addSeparator()
            projection = self.image.projection
            field = self.image.field_at(image_position)
            field_target = (projection.position_at(self.image.field_points[field])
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
            for label, height in zip(("board", "lifted"), board_helpers.TILT_TABLE_HEIGHTS):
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
        radius = self.sender.zero_tilt_radius_m_by_height.get(board_helpers.TILT_TABLE_HEIGHTS[0])
        if radius is not None:
            draw_tilt_circle(preview, projection, self.sender.tilt_range_tables.shoulder, radius)

    def closeEvent(self, event):
        self.timer.stop()
        self.piece_calibration_window.close()
        self.offset_window.close()
        super().closeEvent(event)


class ImageBoardCalibrationWindow(calibration_images.ImageCalibrationControls, BoardCalibrationWindow):
    """Board calibration tools with the saved-image browser."""


def main():
    application = preview_dialog.create_application()
    input_mode = calibration_images.choose_input_mode("Board")
    exit_code = 0
    if input_mode is not None:
        with contextlib.ExitStack() as cleanup:
            if input_mode == "live":
                source = cleanup.enter_context(preview_dialog.VideoSource(board_preview.CAMERA_URL))
                sender = ros_scene.PieceSender()
                cleanup.callback(sender.close)
                window = BoardCalibrationWindow(source, sender)
            else:  # Saved images use the actual calibration tools without camera or robot connections.
                sender = ros_scene.PieceSender(connect_to_ros=False)
                cleanup.callback(sender.close)
                window = ImageBoardCalibrationWindow(
                    calibration_images.SavedImageSource(), sender, settings_path=IMAGE_PREVIEW_JSON,
                    title="Board calibration — saved images", image_directory=CLEAR_BOARD_IMAGES,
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
