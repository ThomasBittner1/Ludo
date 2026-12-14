"""Calibrate dice detection, bowl outlines, and robot joint offsets.

Run: python game/dice_calibrate.py
"""

import contextlib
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
import calibration_images
import dice_preview
import hough_preview
import joint_offsets
import motion_safety_controls
import preview_dialog
import ros_scene
import yaml_helpers


DICE_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_dice_preview.json"
OFFSET_MATCH_DISTANCE = 0.010  # Replace a saved calibration within 1 cm.
IMAGE_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_dice_images_preview.json"
CLEAR_DICE_IMAGES = pathlib.Path(__file__).resolve().parent / "clear_dice_images"


class DiceCalibrationWindow(dice_preview.DiceWindow):
    def __init__(self, source, sender=None, *, settings_path=DICE_PREVIEW_JSON, title="Dice"):
        self.sender = sender if sender is not None else ros_scene.PieceSender()
        super().__init__(source, settings_path=settings_path, title=title)

    def create_image(self, bowl):
        return circle_preview.CirclePreview(dice_preview.BOWL_YAML, bowl, circle=True, editable=True)

    def create_hough_preview(self):
        return hough_preview.HoughPreview(self, show_preview=False, create_controls=True)

    def create_controls(self):
        self.motion_safety_controls = motion_safety_controls.MotionSafetyControls(self.sender, self)
        self.motion_safety_controls.message.connect(self.show_robot_message)
        self.controls_layout.addWidget(self.motion_safety_controls)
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
        self.calibration_tabs = QtWidgets.QTabWidget()
        calibration_layout.addWidget(self.calibration_tabs)
        for name, window in self.hough_preview.windows.items():
            window.setParent(self.calibration_tabs)
            self.calibration_tabs.addTab(window, name.removeprefix("Dice - "))
        self.hough_preview.show_preview = True
        yellow_window = self.hough_preview.windows[self.hough_preview.YELLOW_WINDOW]
        self.yellow_mask_blend_slider = yellow_window.add_slider(
            "Mask visibility (%)", self.yellow_mask_blend_percent, 100, self.set_yellow_mask_blend_percent)
        self.yellow_mask_blend_slider.setToolTip(
            "Yellow HSV mask visibility: 0% shows the camera image, 100% shows the mask in white. "
            "Detection is unchanged.")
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

    def set_yellow_mask_blend_percent(self, blend_percent):
        self.yellow_mask_blend_percent = blend_percent
        self.show_offset_preview()

    def create_display_tab(self):
        display_tab = QtWidgets.QWidget()
        display_layout = QtWidgets.QVBoxLayout(display_tab)
        display_layout.addWidget(QtWidgets.QLabel("Show these layers in the main preview:"))
        self.display_checkboxes = {}
        for attribute, action in self.display_actions.items():
            checkbox = QtWidgets.QCheckBox(action.text())
            checkbox.setChecked(action.isChecked())
            checkbox.toggled.connect(action.setChecked)
            action.toggled.connect(checkbox.setChecked)
            display_layout.addWidget(checkbox)
            self.display_checkboxes[attribute] = checkbox
        display_layout.addStretch()
        self.calibration_tabs.addTab(display_tab, "Display")

    def save_calibration(self):
        try:
            settings = {"hough": dict(self.hough_preview.settings)}
            temporary_path = dice_preview.DICE_CALIBRATION_JSON.with_suffix(".json.tmp")
            temporary_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            temporary_path.replace(dice_preview.DICE_CALIBRATION_JSON)
        except (OSError, ValueError) as error:
            self.show_robot_message(f"Cannot save dice calibration: {error}")
        else:  # The calibration sliders were saved successfully.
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
        self.create_display_tab()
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
            bowl_configuration = yaml_helpers.load(dice_preview.BOWL_YAML)
            bowl_configuration["joint_offsets"] = records
            yaml_helpers.save(dice_preview.BOWL_YAML, bowl_configuration)
        super().set_saved_offsets(records)

    def offset_marker_at(self, image_position):
        selected_offset_record = None
        if self.show_joint_offsets:
            point = numpy.array([image_position.x(), image_position.y()])
            for record in reversed(self.saved_offsets):
                pixel = self.offset_pixel(record["position"])
                if pixel is not None and numpy.max(numpy.abs(pixel - point)) <= 6:
                    selected_offset_record = record
                    break
        return selected_offset_record

    def save_offsets(self):
        self.offset_controls.update_offsets()
        if self.offset_controls.save_button.isEnabled():
            calibration_position_m = self.offset_controls.last_calibration_target_m
            try:
                records = yaml_helpers.load(dice_preview.BOWL_YAML).get("joint_offsets", [])
                joint_offsets.OffsetMap(records)
                existing = None
                if records:
                    distances = numpy.linalg.norm(
                        numpy.asarray([record["position"][:2] for record in records]) - calibration_position_m[:2], axis=1)
                    nearest_marker_index = int(numpy.argmin(distances))
                    if distances[nearest_marker_index] <= OFFSET_MATCH_DISTANCE:
                        existing = nearest_marker_index
                record = {"position": numpy.round(calibration_position_m, 5).tolist(),
                          "joint_offsets_deg": dict(zip(joint_offsets.ARM_JOINTS, self.sender.confirmed_joint_offsets_degrees.tolist()))}
                if existing is not None:
                    confirmation_answer = QtWidgets.QMessageBox.question(
                        self, "Overwrite offsets?", "Overwrite the saved offsets within 1 cm of this position?",
                        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
                    if confirmation_answer == QtWidgets.QMessageBox.Yes:
                        records[existing] = record
                    else:  # The overwrite was declined; leave the saved offsets unchanged.
                        return
                else:  # No saved marker is close enough; append a new record.
                    records.append(record)
                self.set_saved_offsets(records, persist=True)
                self.show_robot_message(f"Saved offsets to {dice_preview.BOWL_YAML.name}.")
            except (OSError, ValueError, TypeError, KeyError) as error:
                self.show_robot_message(f"Could not save offsets: {error}")
        else:  # Wait for the requested robot position before saving.
            self.show_robot_message("Wait for the requested offset position to be reached before saving.")

    def delete_marker(self, record):
        try:
            records = yaml_helpers.load(dice_preview.BOWL_YAML).get("joint_offsets", [])
            records.remove(record)
            self.set_saved_offsets(records, persist=True)
            self.show_robot_message("Deleted marker and its saved joint offsets.")
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.show_robot_message(f"Could not delete marker: {error}")

    def update_initial_pose(self):
        if self.sender.motion_stop_reason:
            self.startup_state = "failed"
            self.startup_future = None
            self.robot_message = self.sender.motion_safety_block_reason()
        elif self.startup_state == "moving" and self.startup_future.done():
            try:
                response = self.startup_future.result()
                if not response.success:
                    raise RuntimeError(response.message)
                self.startup_state = "ready"
                self.robot_message = "Robot at its initial position."
            except Exception as error:
                self.startup_state = "failed"
                self.robot_message = f"Initial positioning failed: {error}"
        if self.startup_state == 'waiting':
            if self.sender.node is not None:
                motion_block_reason = self.sender.motion_safety_block_reason()
                if motion_block_reason:
                    self.robot_message = motion_block_reason
                elif self.sender.pending_operation_future is None:
                    if self.sender.move_arm_home_client.service_is_ready():
                        self.go_home()
                    else:  # The initial homing request has not completed.
                        self.robot_message = "Waiting for /move_arm_home to move the robot to its initial position…"
            else:  # ROS initialization failed; show its error message.
                self.robot_message = self.sender.ros_initialization_error

    def go_home(self):
        if not self.preview_only:
            if self.sender.pending_operation_future is None:
                try:
                    self.robot_message = self.sender.move_arm_home()
                    self.startup_future = self.sender.pending_operation_future
                    self.startup_state = "moving" if self.startup_future is not None else "failed"
                except Exception as error:
                    self.startup_state = "failed"
                    self.robot_message = f"Initial positioning failed: {error}"
                self.statusBar().showMessage(self.robot_message)
            else:  # Another robot request is still in progress.
                self.statusBar().showMessage("Waiting for the previous robot request.")
        else:  # The initial robot pose is not yet confirmed.
            self.statusBar().showMessage(self.robot_message)

    def roll_detected_dice(self):
        center = self.hough_preview.center
        if center is not None:
            self.roll_dice(center)
        else:  # No confirmed dice pip center is available.
            self.show_robot_message("No dice dots detected.")

    def roll_dice(self, image_position, *, move_to_pickup_only=False):
        """Roll or move to dice at an original-camera image position."""
        if self.startup_state == 'ready':
            pickup_position_m = self.dice_position(image_position)
            if pickup_position_m is None:
                self.robot_message = "Dice position unavailable: " + self.position_status
            else:  # The dice position is valid; request the roll.
                joint_offsets_degrees = numpy.round(joint_offsets.interpolate(pickup_position_m, self.offset_mapping), 3)
                self.robot_message = self.sender.roll_dice(pickup_position_m, joint_offsets_degrees=joint_offsets_degrees, move_to_pickup_only=move_to_pickup_only)
                self.hough_preview.reset_tracking()
                self.offset_controls.update_offsets()
            self.statusBar().showMessage(self.robot_message)
        else:  # Wait for initial homing or display the current robot error.
            self.statusBar().showMessage(self.robot_message or "Waiting for the robot's initial position.")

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
            else:  # Show the valid grasp coordinates in the menu.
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


class StillImageHoughPreview(hough_preview.HoughPreview):
    """A still image has no motion history to wait for before displaying pips."""

    def update_blob_stability(self, blob_mask, observation_timestamp):
        super().update_blob_stability(blob_mask, observation_timestamp)
        self.blob_is_stable = self.blob_unchanged_since_timestamp is not None

    def update_dice_observation(self, detected_dot_count, observed_dice_center_px, observation_timestamp):
        self.filtered_dice_value = detected_dot_count
        self.center = observed_dice_center_px if 1 <= detected_dot_count <= 6 else None


class ImageDiceCalibrationWindow(calibration_images.ImageCalibrationControls, DiceCalibrationWindow):
    """Dice calibration tools driven by independent saved stills."""

    def create_hough_preview(self):
        return StillImageHoughPreview(self, show_preview=False, create_controls=True)

    def update_hough_preview(self):
        region_key = (tuple(tuple(point) for point in self.image.circles["bowl_tip"]),
                      self.image.heights["bowl_tip"])
        region_signature = (region_key, tuple(self.image.reference_size))
        if self.hough_preview.dirty or self.hough_preview.region != region_signature:
            # Re-evaluate the selected still after controls or bowl geometry change.
            self.hough_preview.frame = None
        return super().update_hough_preview()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    application = preview_dialog.create_application()
    input_mode = calibration_images.choose_input_mode("Dice")
    exit_code = 0
    if input_mode is not None:
        with contextlib.ExitStack() as cleanup:
            if input_mode == "live":
                source = cleanup.enter_context(preview_dialog.VideoSource(dice_preview.CAMERA_URL))
                sender = ros_scene.PieceSender()
                cleanup.callback(sender.close)
                window = DiceCalibrationWindow(source, sender)
            else:  # Saved dice images share the browser and keep all detector controls available.
                sender = ros_scene.PieceSender(connect_to_ros=False)
                cleanup.callback(sender.close)
                window = ImageDiceCalibrationWindow(
                    calibration_images.SavedImageSource(), sender, settings_path=IMAGE_PREVIEW_JSON,
                    title="Dice calibration — saved images", image_directory=CLEAR_DICE_IMAGES,
                    first_images_only=input_mode == "first")
            window.show()
            exit_code = application.exec_()
    return exit_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        logging.error("%s", error)
        sys.exit(1)
