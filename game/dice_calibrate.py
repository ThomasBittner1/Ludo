"""Calibrate dice detection, bowl outlines, and robot joint offsets.

Run: python game/dice_calibrate.py
"""

import contextlib
import collections
import json
import logging
import pathlib
import sys

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import camera.bowl_widget
import camera.calibration_images
import camera.dice_window
import camera.dice_detection
import robot.joint_offsets
import robot.motion_safety_controls
import camera.preview_dialog
import monitoring.recording_paths
import robot.robot_client
import helpers


CALIBRATION_WINDOW_SETTINGS_JSON = pathlib.Path(__file__).resolve().parent / "config" / "ui" / "dice_calibration.json"
OFFSET_MATCH_DISTANCE = 0.010  # Replace a saved calibration within 1 cm.
IMAGE_BROWSER_SETTINGS_JSON = pathlib.Path(__file__).resolve().parent / "config" / "ui" / "dice_images.json"


class _DetectionImageWidget(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.source = QtGui.QPixmap()
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setMinimumSize(1, 1)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.setStyleSheet("background: black;")

    def show_image(self, image):
        height, width = image.shape[:2]
        image_format = QtGui.QImage.Format_Grayscale8 if image.ndim == 2 else QtGui.QImage.Format_BGR888
        qimage = QtGui.QImage(image.data, width, height, image.strides[0], image_format)
        self.source = QtGui.QPixmap.fromImage(qimage.copy())
        self.update_pixmap()

    def update_pixmap(self):
        if not self.source.isNull():
            self.setPixmap(self.source.scaled(self.size(), QtCore.Qt.KeepAspectRatio,
                                             QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_pixmap()


class _DetectionControlTab(QtWidgets.QWidget):
    def __init__(self, title, parent=None, *, create_image=True):
        super().__init__(parent, QtCore.Qt.Window)
        self.setAttribute(QtCore.Qt.WA_QuitOnClose, False)
        self.setWindowTitle(title)
        self.resize(600, 500)
        layout = QtWidgets.QVBoxLayout(self)
        self.controls = QtWidgets.QFormLayout()
        layout.addLayout(self.controls)
        self.image = None
        if create_image:
            self.image = _DetectionImageWidget()
            layout.addWidget(self.image, 1)
        else:  # Tabs containing only controls keep those controls at the top.
            layout.addStretch()

    def add_slider(self, label, value, maximum, callback):
        row = QtWidgets.QHBoxLayout()
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setRange(0, maximum)
        slider.setValue(value)
        number = QtWidgets.QSpinBox()
        number.setRange(0, maximum)
        number.setValue(value)
        slider.valueChanged.connect(number.setValue)
        number.valueChanged.connect(slider.setValue)
        slider.valueChanged.connect(callback)
        row.addWidget(slider, 1)
        row.addWidget(number)
        self.controls.addRow(label, row)
        return slider

    def show_image(self, image):
        self.image.show_image(image)


class DiceDetectionControls(QtCore.QObject):
    settings_changed = QtCore.pyqtSignal()

    YELLOW_WINDOW = "Dice - Yellow blob"
    GRAY_WINDOW = "Dice - Hough grayscale"
    CIRCLE_WINDOW = "Dice - Hough circles"
    SLIDER_CONTROLS = (
        (YELLOW_WINDOW, "Yellow min H (0-179)", "yellow_min_h", 179),
        (YELLOW_WINDOW, "Yellow max H (0-179)", "yellow_max_h", 179),
        (YELLOW_WINDOW, "Yellow min S (0-255)", "yellow_min_s", 255),
        (YELLOW_WINDOW, "Yellow max S (0-255)", "yellow_max_s", 255),
        (YELLOW_WINDOW, "Yellow min V (0-255)", "yellow_min_v", 255),
        (YELLOW_WINDOW, "Yellow max V (0-255)", "yellow_max_v", 255),
        (YELLOW_WINDOW, "Minimum yellow area (px squared)", "yellow_min_area_px2", 20000),
        (YELLOW_WINDOW, "Blob unchanged time (ms)", "blob_stable_time_ms", 5000),
        (YELLOW_WINDOW, "Allowed blob change (%)", "blob_max_change_percent", 100),
        (CIRCLE_WINDOW, "Count lookback (ms)", "dice_count_lookback_ms", 1000),
        (CIRCLE_WINDOW, "Min center distance (px)", "distance", 100),
        (CIRCLE_WINDOW, "Canny high threshold", "edge", 500),
        (CIRCLE_WINDOW, "Circle votes (lower=more)", "votes", 100),
        (CIRCLE_WINDOW, "Min radius (px)", "min_radius", 100),
        (CIRCLE_WINDOW, "Max radius (px)", "max_radius", 100),
        (CIRCLE_WINDOW, "Min H (0-179)", "min_h", 179),
        (CIRCLE_WINDOW, "Max H (0-179)", "max_h", 179),
        (CIRCLE_WINDOW, "Min S (0-255)", "min_s", 255),
        (CIRCLE_WINDOW, "Max S (0-255)", "max_s", 255),
        (CIRCLE_WINDOW, "Min V (0-255)", "min_v", 255),
        (CIRCLE_WINDOW, "Max V (0-255)", "max_v", 255),
    )

    def __init__(self, dice_detector, parent=None):
        super().__init__(parent)
        self.dice_detector = dice_detector
        self.sliders = {}
        self.checkboxes = {}
        self.windows = {name: _DetectionControlTab(name, parent,
                                               create_image=name == self.GRAY_WINDOW)
                        for name in (self.YELLOW_WINDOW, self.GRAY_WINDOW, self.CIRCLE_WINDOW)}
        for window, label, key, maximum in self.SLIDER_CONTROLS:
            self.sliders[key] = self.windows[window].add_slider(
                label, self.dice_detector.settings[key], maximum,
                lambda value, key=key: self.set_setting(key, value))
        circle_window = self.windows[self.CIRCLE_WINDOW]
        checkbox = QtWidgets.QCheckBox("Circle average (unchecked: center pixel)")
        checkbox.setChecked(self.dice_detector.settings["circle_average"])
        checkbox.toggled.connect(lambda checked: self.set_setting("circle_average", checked))
        circle_window.controls.addRow("HSV sampling", checkbox)
        self.checkboxes = {"circle_average": checkbox}
        self.sliders["blob_stable_time_ms"].setToolTip(
            "Wait for the filled yellow outline to remain unchanged across new camera frames "
            "before detecting black pips.")
        self.sliders["blob_max_change_percent"].setToolTip(
            "Maximum changed area relative to the union of the current blob and its fixed reference. "
            "Zero requires identical outlines; a small allowance tolerates camera noise.")
        self.sliders["dice_count_lookback_ms"].setToolTip(
            "Use the most frequent pip count in this window of new camera frames. "
            "100 ms = 0.1 seconds. The first result waits for one window; zero uses the current frame.")
        circle_window.resize(600, 850)

    def set_setting(self, key, value):
        self.dice_detector.set_setting(key, value)
        self.settings_changed.emit()

    def synchronize_settings(self):
        for key, slider in self.sliders.items():
            signals_were_blocked = slider.blockSignals(True)
            slider.setValue(self.dice_detector.settings[key])
            slider.blockSignals(signals_were_blocked)
        for key, checkbox in self.checkboxes.items():
            signals_were_blocked = checkbox.blockSignals(True)
            checkbox.setChecked(self.dice_detector.settings[key])
            checkbox.blockSignals(signals_were_blocked)

    def show_detection(self):
        grayscale_image = self.dice_detector.grayscale_image
        if grayscale_image is None:
            grayscale_image = numpy.zeros((200, 500), dtype=numpy.uint8)
            message = "Waiting for camera frame" if self.dice_detector.frame is None else "Draw circle > bowl_tip"
            cv2.putText(grayscale_image, message, (15, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 1, cv2.LINE_AA)
        self.windows[self.GRAY_WINDOW].show_image(grayscale_image)


class DiceCalibrationWindow(camera.dice_window.DiceWindow):
    def __init__(self, source, sender=None, *, settings_path=CALIBRATION_WINDOW_SETTINGS_JSON, title="Dice"):
        self.sender = sender if sender is not None else robot.robot_client.RobotClient()
        super().__init__(source, settings_path=settings_path, title=title)

    def display_defaults(self):
        return {attribute: default for attribute, default in super().display_defaults().items()
                if attribute != "always_calculate"}

    def create_image(self, bowl):
        return camera.bowl_widget.BowlImageWidget(camera.dice_window.BOWL_YAML, bowl, editable=True)

    def create_controls(self):
        self.motion_safety_controls = robot.motion_safety_controls.MotionSafetyControls(self.sender, self)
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
        self.dice_detection_controls = DiceDetectionControls(self.dice_detector, self)
        self.dice_detection_controls.settings_changed.connect(self.on_detection_settings_changed)
        for name, window in self.dice_detection_controls.windows.items():
            window.setParent(self.calibration_tabs)
            self.calibration_tabs.addTab(window, name.removeprefix("Dice - "))
        yellow_window = self.dice_detection_controls.windows[self.dice_detection_controls.YELLOW_WINDOW]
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
        self.offset_controls = robot.joint_offsets.JointOffsetControls(
            self.sender, tilt_degrees_for_position=lambda _position: 0.0,
            is_menu_open=lambda: self.menu_open, parent=self.offset_window)
        self.offset_controls.message.connect(self.show_robot_message)
        self.offset_controls.save_button.clicked.connect(self.save_offsets)
        offset_layout = QtWidgets.QVBoxLayout(self.offset_window)
        offset_layout.addWidget(self.offset_controls)
        self.image.drawing_mode_changed.connect(self.on_drawing_mode_changed)
        self.image.outline_changed.connect(self.on_detection_settings_changed)

    def on_detection_settings_changed(self):
        self.preview_dirty = True

    def update_detection_controls(self):
        self.dice_detection_controls.synchronize_settings()
        self.dice_detection_controls.show_detection()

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
            settings = {"hough": dict(self.dice_detector.settings)}
            temporary_path = camera.dice_window.DICE_CALIBRATION_JSON.with_suffix(".json.tmp")
            temporary_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            temporary_path.replace(camera.dice_window.DICE_CALIBRATION_JSON)
        except (OSError, ValueError) as error:
            self.show_robot_message(f"Cannot save dice calibration: {error}")
        else:  # The calibration sliders were saved successfully.
            self.show_robot_message(f"Saved sliders to {camera.dice_window.DICE_CALIBRATION_JSON.name}.")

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
        for pose_name in robot.robot_client.GRIPPER_POSE_NAMES:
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
        center = self.dice_detector.center
        self.roll_action.setEnabled(
            not self.preview_only and self.startup_state == "ready" and self.sender.pending_operation_future is None
            and not self.image.drawing_mode and center is not None and self.dice_position(center) is not None)

    def on_drawing_mode_changed(self, enabled):
        self.dice_detector.reset_tracking()
        self.preview_dirty = True
        for name, action in self.drawing_actions.items():
            action.setChecked(enabled and name == self.image.active_circle)
        self.update_menu_state()
        if enabled:
            self.statusBar().showMessage(f"Editing {self.image.active_circle}: select or drag corners.")

    def set_saved_offsets(self, records, *, persist=False):
        if persist:
            if not isinstance(records, list):
                raise ValueError("Expected a list of position and joint_offsets_deg records.")
            robot.joint_offsets.OffsetMap(records)
            bowl_configuration = helpers.load_yaml(camera.dice_window.BOWL_YAML)
            bowl_configuration["joint_offsets"] = records
            helpers.save_yaml(camera.dice_window.BOWL_YAML, bowl_configuration)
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
                records = helpers.load_yaml(camera.dice_window.BOWL_YAML).get("joint_offsets", [])
                robot.joint_offsets.OffsetMap(records)
                existing = None
                if records:
                    distances = numpy.linalg.norm(
                        numpy.asarray([record["position"][:2] for record in records]) - calibration_position_m[:2], axis=1)
                    nearest_marker_index = int(numpy.argmin(distances))
                    if distances[nearest_marker_index] <= OFFSET_MATCH_DISTANCE:
                        existing = nearest_marker_index
                record = {"position": numpy.round(calibration_position_m, 5).tolist(),
                          "joint_offsets_deg": dict(zip(robot.joint_offsets.ARM_JOINTS, self.sender.confirmed_joint_offsets_degrees.tolist()))}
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
                self.show_robot_message(f"Saved offsets to {camera.dice_window.BOWL_YAML.name}.")
            except (OSError, ValueError, TypeError, KeyError) as error:
                self.show_robot_message(f"Could not save offsets: {error}")
        else:  # Wait for the requested robot position before saving.
            self.show_robot_message("Wait for the requested offset position to be reached before saving.")

    def delete_marker(self, record):
        try:
            records = helpers.load_yaml(camera.dice_window.BOWL_YAML).get("joint_offsets", [])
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
        center = self.dice_detector.center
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
                joint_offsets_degrees = numpy.round(robot.joint_offsets.interpolate(pickup_position_m, self.offset_mapping), 3)
                self.robot_message = self.sender.roll_dice(pickup_position_m, joint_offsets_degrees=joint_offsets_degrees, move_to_pickup_only=move_to_pickup_only)
                self.dice_detector.reset_tracking()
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


class StillImageDiceDetector(camera.dice_detection.DiceDetector):
    """A still image has no motion history to wait for before displaying pips."""

    def update_blob_stability(self, blob_mask, observation_timestamp):
        super().update_blob_stability(blob_mask, observation_timestamp)
        self.blob_is_stable = self.blob_unchanged_since_timestamp is not None

    def update_dice_observation(self, detected_dot_count, observed_dice_center_px, observation_timestamp):
        self.filtered_dice_value = detected_dot_count
        self.center = observed_dice_center_px if 1 <= detected_dot_count <= 6 else None


class ImageDiceCalibrationWindow(camera.calibration_images.ImageCalibrationControls, DiceCalibrationWindow):
    """Dice calibration tools driven by independent saved stills."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sequence_search_active = False
        self.last_unstable_sequence_directory = None
        self.last_sequence_search_settings = None
        self.sequence_search_timer = QtCore.QTimer(self)
        self.sequence_search_timer.setSingleShot(True)
        self.sequence_search_timer.timeout.connect(self.check_next_sequence_frame)
        if not self.image_browser.first_images_only:
            search_layout = QtWidgets.QHBoxLayout()
            self.sequence_search_button = QtWidgets.QPushButton("Find next unstable sequence")
            self.sequence_search_button.setMinimumWidth(self.sequence_search_button.sizeHint().width())
            self.sequence_search_button.setToolTip(
                "Search forward from this sequence. Skip images without a valid pose from all four bowl markers. "
                "A valid dice value must occupy more than 95% of the remaining frames. "
                "Frames without a valid dice reading still count toward that total.")
            self.sequence_search_button.clicked.connect(self.handle_sequence_search_button)
            search_layout.addWidget(self.sequence_search_button)
            self.sequence_search_status_label = QtWidgets.QLabel()
            self.sequence_search_status_label.setWordWrap(True)
            self.sequence_search_status_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            search_layout.addWidget(self.sequence_search_status_label, 1)
            self.controls_layout.insertLayout(1, search_layout)

    def create_dice_detector(self):
        return StillImageDiceDetector()

    def update_dice_detection(self):
        region_key = (tuple(tuple(point) for point in self.image.circles["bowl_tip"]),
                      self.image.heights["bowl_tip"])
        region_signature = (region_key, tuple(self.image.reference_size))
        if self.dice_detector.dirty or self.dice_detector.region != region_signature:
            # Re-evaluate the selected still after controls or bowl geometry change.
            self.dice_detector.frame = None
        return super().update_dice_detection()

    def handle_sequence_search_button(self):
        if self.sequence_search_active:
            self.finish_sequence_search("Search stopped.")
        elif self.image_browser.image_paths:
            self.start_sequence_search()
        else:  # New recordings can be discovered with Refresh folders.
            self.sequence_search_status_label.setText("No saved images to search.")

    def start_sequence_search(self):
        browser = self.image_browser
        current_image_path = browser.current_image_path()
        search_settings = (dict(self.dice_detector.settings),
                           tuple(tuple(point) for point in self.image.circles["bowl_tip"]),
                           self.image.heights["bowl_tip"])
        image_indices_by_sequence = {}
        for image_index, image_path in enumerate(browser.image_paths):
            image_indices_by_sequence.setdefault(image_path.parent, []).append(image_index)
        sequence_directories = list(image_indices_by_sequence)
        first_sequence_index = sequence_directories.index(current_image_path.parent)
        if (current_image_path.parent == self.last_unstable_sequence_directory
                and search_settings == self.last_sequence_search_settings):
            first_sequence_index += 1
        self.sequence_search_groups = [
            (directory, image_indices_by_sequence[directory])
            for directory in sequence_directories[first_sequence_index:]]
        self.last_sequence_search_settings = search_settings
        if self.sequence_search_groups:
            self.sequence_search_group_index = 0
            self.sequence_search_frame_index = 0
            self.sequence_search_counts = collections.Counter()
            self.sequence_search_active = True
            self.sequence_search_timer_was_active = self.timer.isActive()
            self.timer.stop()
            self.sequence_search_enabled_states = [
                (widget, widget.isEnabled()) for widget in
                (browser, self.calibration_window, self.image, self.menuBar())]
            self.sequence_search_enabled_states.extend(
                (shortcut, shortcut.isEnabled()) for shortcut in self.shortcuts + browser.shortcuts)
            self.sequence_search_enabled_states.extend(
                (action, action.isEnabled()) for action in self.menuBar().findChildren(QtWidgets.QAction))
            self.sequence_search_update_states = [
                (widget, widget.updatesEnabled()) for widget in (self.image, self.calibration_window)]
            for widget, _enabled in self.sequence_search_update_states:
                widget.setUpdatesEnabled(False)
            for widget, _enabled in self.sequence_search_enabled_states:
                widget.setEnabled(False)
            self.sequence_search_button.setText("Stop search")
            self.sequence_search_timer.start(0)
        else:  # The previous match was already the final recorded sequence.
            self.sequence_search_status_label.setText("No later sequences to search.")

    def select_sequence_search_cursor(self, image_index):
        slider = self.image_browser.image_slider
        signals_were_blocked = slider.blockSignals(True)
        slider.setValue(image_index)
        slider.blockSignals(signals_were_blocked)
        self.image_browser.update_navigation_controls()

    def check_next_sequence_frame(self):
        if self.sequence_search_active:
            sequence_directory, image_indices = self.sequence_search_groups[self.sequence_search_group_index]
            if self.sequence_search_frame_index == 0:
                # Evaluate the complete current sequence without moving the cursor backward.
                self.select_sequence_search_cursor(max(self.image_browser.image_slider.value(), image_indices[0]))
            image_index = image_indices[self.sequence_search_frame_index]
            self.select_saved_image(self.image_browser.image_paths[image_index], False)
            if self.frame is not None and self.pose is not None:
                dice_value = self.dice_detector.filtered_dice_value
                classification = dice_value if dice_value in (1, 2, 3, 4, 5, 6) else None
                self.sequence_search_counts[classification] += 1
            self.sequence_search_frame_index += 1
            self.sequence_search_status_label.setText(
                f"Searching {sequence_directory.name}: {self.sequence_search_frame_index}/{len(image_indices)} images "
                f"(sequence {self.sequence_search_group_index + 1}/{len(self.sequence_search_groups)})")
            if self.sequence_search_frame_index == len(image_indices):
                evaluated_frame_count = sum(self.sequence_search_counts.values())
                skipped_frame_count = len(image_indices) - evaluated_frame_count
                largest_valid_count = max(self.sequence_search_counts[dice_value] for dice_value in range(1, 7))
                if evaluated_frame_count > 0 and largest_valid_count * 100 <= evaluated_frame_count * 95:
                    self.last_unstable_sequence_directory = sequence_directory
                    classification_counts = [
                        f"{dice_value}: {self.sequence_search_counts[dice_value]}"
                        for dice_value in range(1, 7) if self.sequence_search_counts[dice_value]]
                    if self.sequence_search_counts[None]:
                        classification_counts.append(f"No valid reading: {self.sequence_search_counts[None]}")
                    result_message = (
                        f"Unstable sequence: {sequence_directory.name}\n"
                        f"Largest dice-value share: {largest_valid_count}/{evaluated_frame_count} "
                        f"({100 * largest_valid_count / evaluated_frame_count:.1f}%; must exceed 95%).\n"
                        f"Skipped invalid images: {skipped_frame_count}.\n"
                        + "; ".join(classification_counts))
                    self.finish_sequence_search(result_message)
                    QtWidgets.QMessageBox.information(self, "Unstable dice sequence found", result_message)
                else:  # This sequence is stable or has no valid images; inspect the next one.
                    self.sequence_search_group_index += 1
                    if self.sequence_search_group_index < len(self.sequence_search_groups):
                        self.sequence_search_frame_index = 0
                        self.sequence_search_counts = collections.Counter()
                        self.sequence_search_timer.start(0)
                    else:  # The forward search reached the end without a match.
                        self.select_sequence_search_cursor(len(self.image_browser.image_paths) - 1)
                        self.finish_sequence_search(
                            f"No unstable sequence found in {len(self.sequence_search_groups)} sequence(s). Reached the end.")
            else:  # Give Qt a chance to process Stop and repaint between images.
                self.sequence_search_timer.start(0)

    def finish_sequence_search(self, message, *, restore_preview=True):
        self.sequence_search_timer.stop()
        self.sequence_search_active = False
        for widget, was_enabled in self.sequence_search_enabled_states:
            widget.setEnabled(was_enabled)
        for widget, updates_were_enabled in self.sequence_search_update_states:
            widget.setUpdatesEnabled(updates_were_enabled)
        self.sequence_search_button.setText("Find next unstable sequence")
        if restore_preview:
            self.select_saved_image(self.image_browser.current_image_path(), False)
            if self.sequence_search_timer_was_active:
                self.timer.start()
        self.sequence_search_status_label.setText(message)

    def closeEvent(self, event):
        if self.sequence_search_active:
            self.finish_sequence_search("Search stopped.", restore_preview=False)
        super().closeEvent(event)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    application = camera.preview_dialog.create_application()
    input_mode = camera.calibration_images.choose_input_mode("Dice")
    exit_code = 0
    if input_mode is not None:
        with contextlib.ExitStack() as cleanup:
            if input_mode == "live":
                source = cleanup.enter_context(camera.preview_dialog.VideoSource(camera.dice_window.CAMERA_URL))
                sender = robot.robot_client.RobotClient()
                cleanup.callback(sender.close)
                window = DiceCalibrationWindow(source, sender)
            else:  # Saved dice images share the browser and keep all detector controls available.
                sender = robot.robot_client.RobotClient(connect_to_ros=False)
                cleanup.callback(sender.close)
                window = ImageDiceCalibrationWindow(
                    camera.calibration_images.SavedImageSource(), sender, settings_path=IMAGE_BROWSER_SETTINGS_JSON,
                    title="Dice calibration — saved images",
                    image_directory=monitoring.recording_paths.CLEAR_DICE_IMAGES_DIRECTORY,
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
