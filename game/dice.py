"""Show box ArUco markers and the estimated robot-base outline.

Run: python game/dice.py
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

import yaml_helpers
import board_mapping
import camera_calibration
import canny_preview
import hough_preview
import joint_offsets
import preview_dialog
import rectangle_preview
import ros_scene


DICE_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_dice_preview.json"
DICE_CALIBRATION_JSON = pathlib.Path(__file__).resolve().parent / "dice_calibration.json"
BOX_YAML = pathlib.Path(__file__).resolve().parent / "setup" / "box.yaml"
BOARD_YAML = BOX_YAML.with_name("board.yaml")
DICE_GRASP_HEIGHT = 0.020  # Grasp-frame height above the marker plane, in metres.
OFFSET_MATCH_DISTANCE = 0.010  # Replace a saved calibration within 1 cm.
ENABLE_CANNY_PREVIEW = True
ENABLE_HOUGH_CIRCLES_PREVIEW = False
DO_RECORD = False
PLAY_FROM_RECORDING = False #"dice_recording.mp4" #False # "early_morning.mp4"
CAMERA_URL = preview_dialog.DEFAULT_URL
RECORDING_FILE = pathlib.Path(__file__).resolve().parent / "setup" / "dice_recording.mp4"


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
    def __init__(self, source, sender=None):
        box = yaml_helpers.load(BOX_YAML)
        image = rectangle_preview.RectanglePreview(BOX_YAML, box, circle=True)
        super().__init__("Dice", DICE_PREVIEW_JSON, image=image, source=source)
        self.calibration = camera_calibration.CameraModel()
        self.sender = sender if sender is not None else ros_scene.PieceSender()
        self.pose = None
        self.camera_model = None
        self.position_status = "Waiting for 4x4 box markers 46, 47, 48, 49"
        self.menu_open = False
        self.preview_only = "box_base" not in box["rectangles"]
        self.robot_message = "Box-tip preview only: robot movement disabled without box_base." if self.preview_only else ""
        self.startup_state = "preview" if self.preview_only else "waiting"
        self.startup_future = None
        self.marker_positions = {marker["id"]: numpy.asarray(marker["corners"], dtype=numpy.float64)
                                 for marker in box["aruco_markers"]}
        self.marker_height = float(numpy.concatenate(list(self.marker_positions.values()))[:, 2].mean())
        self.grasp_height = self.marker_height + DICE_GRASP_HEIGHT
        self.image.context_menu.connect(self.show_context_menu)
        self.image.message.connect(self.show_robot_message)
        self.base_corners = numpy.asarray(
            yaml_helpers.load(BOARD_YAML)["robot_coordinates"]["robot_base_corners"], dtype=numpy.float64)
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
        self.preview_dirty = False
        self.camera_preview = None
        self.set_saved_offsets(box.get("joint_offsets", []))
        preview_dialog._configure_preview_fonts()
        self.calibration_previews = {
            "canny": canny_preview.CannyPreview(self, show_preview=ENABLE_CANNY_PREVIEW),
            "hough": hough_preview.HoughPreview(self, show_preview=ENABLE_HOUGH_CIRCLES_PREVIEW),
        }
        self.processing_previews = list(self.calibration_previews.values())
        drawing_buttons = QtWidgets.QHBoxLayout()
        self.draw_button = QtWidgets.QPushButton("draw")
        self.draw_button.setCheckable(True)
        self.draw_button.setFocusPolicy(QtCore.Qt.NoFocus)
        self.draw_button.setToolTip("Choose a rectangle to draw or edit; click again to finish.")
        self.draw_button.clicked.connect(self.choose_drawing)
        drawing_buttons.addWidget(self.draw_button)
        drawing_buttons.addStretch()
        self.controls_layout.addLayout(drawing_buttons)
        self.offset_controls = joint_offsets.JointOffsetControls(
            self.sender, bend_for_position=lambda _position: 0.0, parent=self)
        self.offset_controls.message.connect(self.show_robot_message)
        self.offset_controls.save_button.clicked.connect(self.save_offsets)
        self.controls_layout.addWidget(self.offset_controls)
        controls = QtWidgets.QLabel("Right-click: roll dice / move to dice / delete marker | "
                                   "draw: choose rectangle | Space: pause/resume | "
                                   "Left/Right: step paused recording | "
                                   "S: save sliders | R: restore sliders | "
                                   "Ctrl+ / Ctrl-: zoom | Q / Esc: quit")
        controls.setWordWrap(True)
        controls.setMargin(8)
        self.controls_layout.addWidget(controls)
        robot_controls = QtWidgets.QHBoxLayout()
        default_button = QtWidgets.QPushButton("default")
        default_button.setEnabled(not self.preview_only)
        default_button.setFocusPolicy(QtCore.Qt.NoFocus)
        default_button.clicked.connect(self.go_to_default)
        robot_controls.addWidget(default_button)
        robot_controls.addStretch()
        self.controls_layout.addLayout(robot_controls)
        self.drawing_controls = QtWidgets.QLabel()
        self.drawing_controls.setWordWrap(True)
        self.drawing_controls.setMargin(8)
        self.drawing_controls.hide()
        self.controls_layout.addWidget(self.drawing_controls)
        self.image.drawing_mode_changed.connect(self.on_drawing_mode_changed)
        shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Backspace"), self)
        shortcut.setAutoRepeat(False)
        shortcut.activated.connect(self.image.undo_corner)
        self.shortcuts.append(shortcut)
        for key, callback in (("S", self.save_calibration), ("R", self.restore_calibration)):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)
        for shortcut in self.shortcuts:
            if shortcut not in self.frame_shortcuts and shortcut.key() != QtGui.QKeySequence("Backspace"):
                shortcut.setContext(QtCore.Qt.ApplicationShortcut)
        self.statusBar().showMessage("Waiting for iPhone camera…")
        if DICE_CALIBRATION_JSON.exists():
            self.restore_calibration()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def save_calibration(self):
        try:
            settings = (json.loads(DICE_CALIBRATION_JSON.read_text(encoding="utf-8"))
                        if DICE_CALIBRATION_JSON.exists() else {})
            if not isinstance(settings, dict):
                raise ValueError("Expected Canny and Hough settings in a JSON object.")
            settings.update({name: dict(preview.settings)
                             for name, preview in self.calibration_previews.items()})
            temporary = DICE_CALIBRATION_JSON.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            temporary.replace(DICE_CALIBRATION_JSON)
        except (OSError, ValueError) as error:
            self.show_robot_message(f"Cannot save dice calibration: {error}")
            return
        self.show_robot_message(f"Saved sliders to {DICE_CALIBRATION_JSON.name}.")

    def restore_calibration(self):
        try:
            settings = json.loads(DICE_CALIBRATION_JSON.read_text(encoding="utf-8"))
            if not isinstance(settings, dict):
                raise ValueError("Expected Canny and Hough settings in a JSON object.")
            updates = []
            for name, preview in self.calibration_previews.items():
                if name not in settings:
                    continue
                saved = settings.get(name)
                if not isinstance(saved, dict):
                    raise ValueError(f"Invalid {name} calibration settings.")
                for key, slider in preview.sliders.items():
                    value = saved.get(key, preview.settings[key])
                    if type(value) is not int or not slider.minimum() <= value <= slider.maximum():
                        raise ValueError(f"Invalid {name}.{key} slider value: {value!r}")
                    updates.append((slider.setValue, value))
                for key, checkbox in getattr(preview, "checkboxes", {}).items():
                    value = saved.get(key, preview.settings[key])
                    if type(value) is not bool:
                        raise ValueError(f"Invalid {name}.{key} checkbox value: {value!r}")
                    updates.append((checkbox.setChecked, value))
            for setter, value in updates:
                setter(value)
        except (OSError, ValueError) as error:
            self.show_robot_message(f"Cannot restore dice calibration: {error}")
            return
        self.show_robot_message(f"Restored sliders from {DICE_CALIBRATION_JSON.name}.")

    def choose_drawing(self, _checked):
        if self.image.drawing_mode:
            self.image.stop_drawing()
            return
        self.draw_button.setChecked(False)
        self.menu_open = True
        try:
            menu = QtWidgets.QMenu(self)
            actions = {menu.addAction(name): name for name in self.image.heights}
            selected = menu.exec_(self.draw_button.mapToGlobal(self.draw_button.rect().bottomLeft()))
            if selected in actions:
                self.image.start_drawing(actions[selected])
        finally:
            self.menu_open = False

    def on_drawing_mode_changed(self, enabled):
        self.draw_button.setChecked(enabled)
        name = self.image.active_rectangle
        height = self.image.heights[name] * 1000 if enabled else 0
        self.drawing_controls.setText(
            f"DRAWING {name} (Z = {height:g} mm): click four corners in order; drag points to move them. "
            "Backspace: remove last corner | Click draw to finish editing")
        self.drawing_controls.setVisible(enabled)

    def show_robot_message(self, message):
        self.robot_message = message
        self.statusBar().showMessage(message)

    def set_saved_offsets(self, records, *, persist=False):
        if not isinstance(records, list):
            raise ValueError("Expected a list of position and joint_offsets_deg records.")
        mapping = joint_offsets.OffsetMap(records)
        if persist:
            config = yaml_helpers.load(BOX_YAML)
            config["joint_offsets"] = records
            yaml_helpers.save(BOX_YAML, config)
        self.saved_offsets = records
        self.offset_mapping = mapping
        self.show_offset_preview()

    def offset_pixel(self, position):
        if self.pose is None:
            return None
        # Calibration anchors mark contact positions on the ArUco plane.
        pixels = board_mapping.project_points(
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
        joint_offsets.draw(preview, self.offset_mapping, self.offset_pixel, self.grasp_height)
        for record in self.saved_offsets:
            pixel = self.offset_pixel(record["position"])
            if pixel is not None:
                x, y = pixel.round().astype(int)
                cv2.rectangle(preview, (x - 4, y - 4), (x + 4, y + 4), (0, 0, 0), cv2.FILLED)
        self.calibration_previews["hough"].draw_circles(preview)
        self.show_frame(preview)

    def offset_marker_at(self, image_position):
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
            records = yaml_helpers.load(BOX_YAML).get("joint_offsets", [])
            joint_offsets.OffsetMap(records)
            existing = None
            if records:
                distances = numpy.linalg.norm(
                    numpy.asarray([record["position"][:2] for record in records]) - position[:2], axis=1)
                nearest = int(numpy.argmin(distances))
                if distances[nearest] <= OFFSET_MATCH_DISTANCE:
                    existing = nearest
            record = {"position": position.tolist(),
                      "joint_offsets_deg": dict(zip(joint_offsets.ARM_JOINTS, self.sender.joint_offsets.tolist()))}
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
            self.show_robot_message(f"Saved offsets to {BOX_YAML.name}.")
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.show_robot_message(f"Could not save offsets: {error}")

    def delete_marker(self, record):
        try:
            records = yaml_helpers.load(BOX_YAML).get("joint_offsets", [])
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
            self.robot_message = self.sender.error
            return
        if self.sender.pending is not None:
            return
        if not self.sender.default_client.service_is_ready():
            self.robot_message = "Waiting for /default_pose to move the robot to its initial position…"
            return
        self.go_to_default()

    def go_to_default(self):
        if self.preview_only:
            self.statusBar().showMessage(self.robot_message)
            return
        if self.sender.pending is not None:
            self.statusBar().showMessage("Waiting for the previous robot request.")
            return
        try:
            self.robot_message = self.sender.default_pose()
            self.startup_future = self.sender.pending
            self.startup_state = "moving" if self.startup_future is not None else "failed"
        except Exception as error:
            self.startup_state = "failed"
            self.robot_message = f"Initial positioning failed: {error}"
        self.statusBar().showMessage(self.robot_message)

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
        point = board_mapping.position_on_plane(pixel, self.pose, *self.camera_model, self.marker_height)
        if point is not None:
            point[2] = self.grasp_height
        return point

    def roll_dice(self, image_position, *, just_move_to=False):
        """Roll or move to dice at an original-camera image position."""
        if self.startup_state != "ready":
            self.statusBar().showMessage(self.robot_message or "Waiting for the robot's initial position.")
            return
        position = self.dice_position(image_position)
        if position is None:
            self.robot_message = "Dice position unavailable: " + self.position_status
        else:
            offsets = numpy.round(joint_offsets.interpolate(position, self.offset_mapping), 3)
            self.robot_message = self.sender.roll_dice(position, joint_offsets=offsets, just_move_to=just_move_to)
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
            can_move = position is not None and self.startup_state == "ready" and self.sender.pending is None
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
                self.roll_dice(image_position, just_move_to=True)
            elif delete is not None and selected == delete:
                self.delete_marker(marker)
        finally:
            self.menu_open = False

    def can_step_frame(self):
        return super().can_step_frame() and self.image.dragged_index is None

    def on_frame_stepped(self):
        self.preview_dirty = True
        self.tick()

    def update_processing_previews(self):
        points = self.image.image_points("box_tip")
        circle = self.image.image_circle_points("box_tip")
        changed = False
        for preview in self.processing_previews:
            changed = preview.update(self.frame, points, self.image.reference_size, mask_points=circle) or changed
        return changed

    def tick(self):
        try:
            message = self.sender.check_updates()
            if message:
                self.robot_message = message
                self.statusBar().showMessage(message)
            self.update_initial_pose()
            self.offset_controls.update_offsets()
            if self.robot_message:
                self.statusBar().showMessage(self.robot_message)
            if not self.preview_dirty and self.update_processing_previews():
                self.show_offset_preview()
            if self.menu_open or self.image.dragged_index is not None:
                return
            if not self.paused:
                sample = self.source.latest(after_sequence=self.sequence)
                if sample is not None:
                    self.sequence, self.frame = sample.sequence, sample.image
                    self.preview_dirty = True
            if self.frame is None or not self.preview_dirty:
                return
            gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.detector.detectMarkers(gray)
            preview = self.frame.copy()
            if ids is not None:
                draw_markers(preview, corners, ids)
            matches = [] if ids is None else [
                (self.marker_positions[int(marker_id)], points)
                for marker_id, points in zip(ids.flatten(), corners) if int(marker_id) in self.marker_positions]
            self.camera_model = self.calibration.for_size(self.frame.shape[1::-1])
            self.pose = estimate_pose(matches, *self.camera_model)
            self.image.set_pose(self.pose, *self.camera_model, self.frame.shape[1::-1])
            if len(matches) < 2:
                self.position_status = f"Pose unavailable: {len(matches)}/4 box markers (need 2)"
            elif self.pose is None:
                self.position_status = "Pose unavailable: invalid camera geometry"
            else:
                self.position_status = (f"Pose: {len(matches)}/4 markers, {self.pose[2]:.1f} px error | "
                                        f"{self.calibration.description}")
                board_mapping.draw_pose_overlay(preview, self.base_corners, self.pose, *self.camera_model)
                if self.robot_message.startswith("Dice position unavailable:"):
                    self.robot_message = ""
            self.camera_preview = preview
            self.update_processing_previews()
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

    def closeEvent(self, event):
        self.timer.stop()
        self.image.finish_drag()
        for preview in self.processing_previews:
            preview.close()
        self.sender.close()
        super().closeEvent(event)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = preview_dialog.create_application()
    video_file = RECORDING_FILE.parent / PLAY_FROM_RECORDING if PLAY_FROM_RECORDING else RECORDING_FILE
    with preview_dialog.VideoSource(CAMERA_URL, do_record=DO_RECORD, play_from_recording=bool(PLAY_FROM_RECORDING),
                                    recording_file=video_file) as source:
        window = DiceWindow(source)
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
