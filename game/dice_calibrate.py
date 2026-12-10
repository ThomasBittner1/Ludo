"""Calibrate dice detection, bowl outlines, and robot joint offsets.

Run: python game/dice_calibrate.py
"""

import json
import logging
import pathlib
import sys

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import circle_preview
import dice_preview
import hough_preview
import joint_offsets
import preview_dialog
import ros_scene
import yaml_helpers


DICE_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_dice_preview.json"
OFFSET_MATCH_DISTANCE = 0.010  # Replace a saved calibration within 1 cm.
DO_RECORD = False
PLAY_FROM_RECORDING = False #"dice_recording.mp4" #False # "early_morning.mp4"
RECORDING_FILE = pathlib.Path(__file__).resolve().parent / "setup" / "dice_recording.mp4"


class DiceCalibrationWindow(dice_preview.DiceWindow):
    def __init__(self, source, sender=None, *, settings_path=DICE_PREVIEW_JSON, title="Dice"):
        self.sender = sender if sender is not None else ros_scene.PieceSender()
        super().__init__(source, settings_path=settings_path, title=title)

    def create_image(self, bowl):
        return circle_preview.CirclePreview(dice_preview.BOWL_YAML, bowl, circle=True, editable=True)

    def create_hough_preview(self):
        return hough_preview.HoughPreview(self, show_preview=False, create_controls=True)

    def create_controls(self):
        self.preview_only = len(self.image.circles["bowl_tip"]) != 4
        if self.preview_only:
            self.robot_message = "Bowl-tip preview only: draw all four bowl_tip corners, then restart to enable robot movement."
        self.startup_state = "preview" if self.preview_only else "waiting"
        self.startup_future = None
        self.image.context_menu.connect(self.show_context_menu)
        self.calibration_window = QtWidgets.QDialog(self)
        self.calibration_window.setWindowTitle("Dice calibration")
        self.calibration_window.resize(650, 850)
        calibration_layout = QtWidgets.QVBoxLayout(self.calibration_window)
        tabs = QtWidgets.QTabWidget()
        calibration_layout.addWidget(tabs)
        for name, window in self.hough_preview.windows.items():
            window.setParent(tabs)
            tabs.addTab(window, name.removeprefix("Dice - "))
        self.hough_preview.show_preview = True
        calibration_buttons = QtWidgets.QHBoxLayout()
        for label, callback in (("Save (S)", self.save_calibration), ("Reload (R)", self.load_detection_settings)):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(callback)
            calibration_buttons.addWidget(button)
        calibration_layout.addLayout(calibration_buttons)
        self.offset_window = QtWidgets.QDialog(self)
        self.offset_window.setWindowTitle("Joint offsets")
        self.offset_window.resize(460, 250)
        self.offset_controls = joint_offsets.JointOffsetControls(
            self.sender, tilt_degrees_for_position=lambda _position: 0.0,
            is_menu_open=lambda: self.menu_open, compact=True, parent=self.offset_window)
        self.offset_controls.message.connect(self.show_robot_message)
        self.offset_controls.save_button.clicked.connect(self.save_offsets)
        offset_layout = QtWidgets.QVBoxLayout(self.offset_window)
        offset_layout.addWidget(self.offset_controls)
        self.image.drawing_mode_changed.connect(self.on_drawing_mode_changed)

    def save_calibration(self):
        try:
            settings = {"hough": dict(self.hough_preview.settings)}
            temporary = dice_preview.DICE_CALIBRATION_JSON.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            temporary.replace(dice_preview.DICE_CALIBRATION_JSON)
        except (OSError, ValueError) as error:
            self.show_robot_message(f"Cannot save dice calibration: {error}")
            return
        self.show_robot_message(f"Saved sliders to {dice_preview.DICE_CALIBRATION_JSON.name}.")

    def create_menus(self):
        self.create_file_menu()
        for shortcut in self.shortcuts:
            if shortcut.key() == QtGui.QKeySequence("Space"):
                shortcut.setEnabled(False)
        for key, callback in (("S", self.save_calibration), ("R", self.load_detection_settings)):
            for parent in (self, self.calibration_window):
                shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), parent)
                shortcut.setAutoRepeat(False)
                shortcut.activated.connect(callback)
                self.shortcuts.append(shortcut)
        self.create_calibration_menus()
        self.create_dice_view_menu()
        self.window_actions = {}
        windows_menu = self.menuBar().addMenu("&Windows")
        for label, window in (("Dice calibration", self.calibration_window),
                               ("Joint offsets", self.offset_window)):
            action = windows_menu.addAction(label)
            action.triggered.connect(lambda _checked=False, window=window: self.show_window(window))
            window.installEventFilter(self)
            self.window_actions[window] = action
        self.update_menu_state()

    def create_calibration_menus(self):
        actions_menu = self.menuBar().addMenu("&Actions")
        self.home_action = actions_menu.addAction("Home")
        self.home_action.setEnabled(not self.preview_only)
        self.home_action.triggered.connect(self.go_home)
        for pose_name in ros_scene.GRIPPER_POSE_NAMES:
            action = actions_menu.addAction(f"gripper_{pose_name}")
            action.setEnabled(not self.preview_only)
            action.triggered.connect(lambda _checked=False, pose_name=pose_name:
                                     self.show_robot_message(self.sender.gripper(pose_name)))
        self.roll_action = actions_menu.addAction("Roll dice")
        self.roll_action.triggered.connect(self.roll_detected_dice)
        actions_menu.addSeparator()
        self.pause_action = actions_menu.addAction("Pause")
        self.pause_action.setCheckable(True)
        self.pause_action.setShortcut(QtGui.QKeySequence("Space"))
        self.pause_action.setAutoRepeat(False)
        self.pause_action.triggered.connect(self.toggle_pause)
        drawing_menu = self.menuBar().addMenu("&Draw circle")
        self.drawing_actions = {}
        for name in self.image.heights:
            action = drawing_menu.addAction(name)
            action.setCheckable(True)
            action.triggered.connect(lambda checked, name=name:
                                     self.image.start_drawing(name) if checked else self.image.stop_drawing())
            self.drawing_actions[name] = action
        self.finish_drawing_action = drawing_menu.addAction("Finish drawing")
        self.finish_drawing_action.triggered.connect(self.image.stop_drawing)
        self.undo_action = drawing_menu.addAction("Undo corner")
        self.undo_action.setShortcut(QtGui.QKeySequence("Backspace"))
        self.undo_action.setAutoRepeat(False)
        self.undo_action.triggered.connect(self.image.undo_corner)

    def show_window(self, window):
        window.show()
        window.raise_()
        window.activateWindow()

    def eventFilter(self, watched, event):
        action = getattr(self, "window_actions", {}).get(watched)
        if action is not None:
            if event.type() == QtCore.QEvent.Show:
                action.setEnabled(False)
            elif event.type() in (QtCore.QEvent.Hide, QtCore.QEvent.Close):
                action.setEnabled(True)
        return super().eventFilter(watched, event)

    def update_menu_state(self):
        self.pause_action.setChecked(self.paused)
        self.finish_drawing_action.setEnabled(self.image.drawing_mode)
        self.undo_action.setEnabled(self.image.drawing_mode)
        center = self.hough_preview.center
        self.roll_action.setEnabled(
            not self.preview_only and self.startup_state == "ready" and self.sender.pending_operation_future is None
            and not self.image.drawing_mode and center is not None and self.dice_position(center) is not None)

    def on_drawing_mode_changed(self, enabled):
        self.hough_preview.reset_tracking()
        for name, action in self.drawing_actions.items():
            action.setChecked(enabled and name == self.image.active_circle)
        self.update_menu_state()
        if enabled:
            self.statusBar().showMessage(f"Editing {self.image.active_circle}: select or drag corners.")

    def set_saved_offsets(self, records, *, persist=False):
        if persist:
            if not isinstance(records, list):
                raise ValueError("Expected a list of position and joint_offsets_deg records.")
            joint_offsets.OffsetMap(records)
            config = yaml_helpers.load(dice_preview.BOWL_YAML)
            config["joint_offsets"] = records
            yaml_helpers.save(dice_preview.BOWL_YAML, config)
        super().set_saved_offsets(records)

    def offset_marker_at(self, image_position):
        if not self.show_joint_offsets:
            return None
        point = numpy.array([image_position.x(), image_position.y()])
        for record in reversed(self.saved_offsets):
            pixel = self.offset_pixel(record["position"])
            if pixel is not None and numpy.max(numpy.abs(pixel - point)) <= 6:
                return record
        return None

    def save_offsets(self):
        self.offset_controls.update_offsets()
        if not self.offset_controls.save_button.isEnabled():
            self.show_robot_message("Wait for the requested offset position to be reached before saving.")
            return
        position = self.offset_controls.last_move_position
        try:
            records = yaml_helpers.load(dice_preview.BOWL_YAML).get("joint_offsets", [])
            joint_offsets.OffsetMap(records)
            existing = None
            if records:
                distances = numpy.linalg.norm(
                    numpy.asarray([record["position"][:2] for record in records]) - position[:2], axis=1)
                nearest = int(numpy.argmin(distances))
                if distances[nearest] <= OFFSET_MATCH_DISTANCE:
                    existing = nearest
            record = {"position": numpy.round(position, 5).tolist(),
                      "joint_offsets_deg": dict(zip(joint_offsets.ARM_JOINTS, self.sender.confirmed_joint_offsets_degrees.tolist()))}
            if existing is not None:
                answer = QtWidgets.QMessageBox.question(
                    self, "Overwrite offsets?", "Overwrite the saved offsets within 1 cm of this position?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
                if answer != QtWidgets.QMessageBox.Yes:
                    return
                records[existing] = record
            else:
                records.append(record)
            self.set_saved_offsets(records, persist=True)
            self.show_robot_message(f"Saved offsets to {dice_preview.BOWL_YAML.name}.")
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.show_robot_message(f"Could not save offsets: {error}")

    def delete_marker(self, record):
        try:
            records = yaml_helpers.load(dice_preview.BOWL_YAML).get("joint_offsets", [])
            records.remove(record)
            self.set_saved_offsets(records, persist=True)
            self.show_robot_message("Deleted marker and its saved joint offsets.")
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.show_robot_message(f"Could not delete marker: {error}")

    def update_initial_pose(self):
        if self.startup_state == "moving" and self.startup_future.done():
            try:
                response = self.startup_future.result()
                if not response.success:
                    raise RuntimeError(response.message)
                self.startup_state = "ready"
                self.robot_message = "Robot at its initial position."
            except Exception as error:
                self.startup_state = "failed"
                self.robot_message = f"Initial positioning failed: {error}"
        if self.startup_state != "waiting":
            return
        if self.sender.node is None:
            self.robot_message = self.sender.ros_initialization_error
            return
        if self.sender.pending_operation_future is not None:
            return
        if not self.sender.move_arm_home_client.service_is_ready():
            self.robot_message = "Waiting for /move_arm_home to move the robot to its initial position…"
            return
        self.go_home()

    def go_home(self):
        if self.preview_only:
            self.statusBar().showMessage(self.robot_message)
            return
        if self.sender.pending_operation_future is not None:
            self.statusBar().showMessage("Waiting for the previous robot request.")
            return
        try:
            self.robot_message = self.sender.move_arm_home()
            self.startup_future = self.sender.pending_operation_future
            self.startup_state = "moving" if self.startup_future is not None else "failed"
        except Exception as error:
            self.startup_state = "failed"
            self.robot_message = f"Initial positioning failed: {error}"
        self.statusBar().showMessage(self.robot_message)

    def roll_detected_dice(self):
        center = self.hough_preview.center
        if center is None:
            self.show_robot_message("No dice dots detected.")
            return
        self.roll_dice(center)

    def roll_dice(self, image_position, *, move_to_pickup_only=False):
        """Roll or move to dice at an original-camera image position."""
        if self.startup_state != "ready":
            self.statusBar().showMessage(self.robot_message or "Waiting for the robot's initial position.")
            return
        position = self.dice_position(image_position)
        if position is None:
            self.robot_message = "Dice position unavailable: " + self.position_status
        else:
            offsets = numpy.round(joint_offsets.interpolate(position, self.offset_mapping), 3)
            self.robot_message = self.sender.roll_dice(position, joint_offsets_degrees=offsets, move_to_pickup_only=move_to_pickup_only)
            self.hough_preview.reset_tracking()
            self.offset_controls.update_offsets()
        self.statusBar().showMessage(self.robot_message)

    def show_context_menu(self, image_position, global_position):
        self.menu_open = True
        try:
            menu = QtWidgets.QMenu(self)
            marker = self.offset_marker_at(image_position)
            delete = menu.addAction("delete marker") if marker is not None else None
            if delete is not None:
                menu.addSeparator()
            action = menu.addAction("roll dice")
            move = menu.addAction("move to dice")
            position = self.dice_position(image_position)
            can_move = position is not None and self.startup_state == "ready" and self.sender.pending_operation_future is None
            action.setEnabled(can_move)
            move.setEnabled(can_move)
            if self.startup_state != "ready":
                menu.addAction(self.robot_message or "Waiting for the robot's initial position").setEnabled(False)
            if position is None:
                menu.addAction("Position unavailable: " + self.position_status).setEnabled(False)
            else:
                x, y, z = position * 1000
                menu.addAction(f"Grasp: X={x:.1f} Y={y:.1f} Z={z:.1f} mm").setEnabled(False)
            selected = menu.exec_(global_position)
            if selected == action:
                self.roll_dice(image_position)
            elif selected == move:
                self.roll_dice(image_position, move_to_pickup_only=True)
            elif delete is not None and selected == delete:
                self.delete_marker(marker)
        finally:
            self.menu_open = False

    def update_robot_controls(self):
        message = self.sender.process_ros_events()
        if message:
            self.show_robot_message(message)
        self.update_initial_pose()
        self.offset_controls.update_offsets()

    def closeEvent(self, event):
        self.timer.stop()
        self.calibration_window.close()
        self.offset_window.close()
        self.sender.close()
        super().closeEvent(event)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = preview_dialog.create_application()
    video_file = RECORDING_FILE.parent / PLAY_FROM_RECORDING if PLAY_FROM_RECORDING else RECORDING_FILE
    with preview_dialog.VideoSource(dice_preview.CAMERA_URL, do_record=DO_RECORD, play_from_recording=bool(PLAY_FROM_RECORDING),
                                    recording_file=video_file) as source:
        window = DiceCalibrationWindow(source)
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
