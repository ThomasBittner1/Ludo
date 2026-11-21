"""Show box ArUco markers and the estimated robot-base outline.

Run: python game/dice.py
"""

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
import canny_preview
import hough_preview
import iphone_camera
import joint_offset_controls
import map_offset
import preview_dialog
import rectangle_preview
import ros_scene


DICE_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_dice_preview.json"
BOX_YAML = pathlib.Path(__file__).resolve().parent / "setup" / "box.yaml"
BOARD_YAML = BOX_YAML.with_name("board.yaml")
DICE_GRASP_HEIGHT = 0.020  # Grasp-frame height above the marker plane, in metres.
OFFSET_MATCH_DISTANCE = 0.010  # Replace a saved calibration within 1 cm.
ENABLE_CANNY = False
ENABLE_HOUGH_CIRCLES = False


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


def estimate_plane_mapping(matches):
    """Map robot-plane XY to camera pixels using only the saved box markers."""
    if len(matches) < 2:
        return None
    world = numpy.concatenate([points for points, _pixels in matches])
    pixels = numpy.concatenate([points.reshape(4, 2) for _world, points in matches]).astype(numpy.float64)
    if not numpy.allclose(world[:, 2], world[0, 2], atol=1e-6):
        return None
    transform, _ = cv2.findHomography(world[:, :2], pixels, 0)
    if transform is None or not numpy.isfinite(transform).all():
        return None
    try:
        inverse = numpy.linalg.inv(transform)
    except numpy.linalg.LinAlgError:
        return None
    projected = cv2.perspectiveTransform(world[:, :2].reshape(-1, 1, 2), transform).reshape(-1, 2)
    error = float(numpy.sqrt(numpy.mean(numpy.sum((projected - pixels) ** 2, axis=1))))
    # Choose the sign so visible marker pixels have positive homogeneous depth.
    depth = numpy.c_[pixels, numpy.ones(len(pixels))] @ inverse[2]
    if not numpy.isfinite(error) or numpy.any(depth * depth.mean() <= 0):
        return None
    inverse *= 1 if depth.mean() > 0 else -1
    return transform, inverse, error


def plane_mapping_at_height(mapping, camera_matrix, marker_height, height):
    """Shift the ArUco homography to a parallel plane at a robot Z in metres."""
    if mapping is None:
        return None
    try:
        # The inverse already has the sign that gives visible points positive depth.
        transform = numpy.linalg.inv(mapping[1])
        basis = numpy.linalg.solve(camera_matrix, transform)
        scale = (numpy.linalg.norm(basis[:, 0]) + numpy.linalg.norm(basis[:, 1])) / 2
        normal = numpy.cross(basis[:, 0], basis[:, 1])
        length = numpy.linalg.norm(normal)
        if not numpy.isfinite(basis).all() or scale <= 1e-12 or length <= 1e-12:
            return None
        normal /= length
        camera_height = marker_height - normal @ (basis[:, 2] / scale)
        if camera_height <= max(marker_height, height):
            return None
        transform[:, 2] += (height - marker_height) * scale * (camera_matrix @ normal)
        inverse = numpy.linalg.inv(transform)
    except numpy.linalg.LinAlgError:
        return None
    if not numpy.isfinite(transform).all() or not numpy.isfinite(inverse).all():
        return None
    return transform, inverse, mapping[2]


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
    def __init__(self, source, sender=None):
        box = board_config.load(BOX_YAML)
        image = rectangle_preview.RectanglePreview(BOX_YAML, box)
        super().__init__("Dice", DICE_PREVIEW_JSON, image=image)
        self.source = source
        self.sender = sender if sender is not None else ros_scene.PieceSender()
        self.pose = None
        self.plane_mapping = None
        self.position_status = "Waiting for 4x4 box markers 46, 47, 48, 49"
        self.menu_open = False
        self.robot_message = ""
        self.startup_state = "waiting"
        self.startup_future = None
        self.marker_positions = {marker["id"]: numpy.asarray(marker["corners"], dtype=numpy.float64)
                                 for marker in box["aruco_markers"]}
        self.marker_height = float(numpy.concatenate(list(self.marker_positions.values()))[:, 2].mean())
        self.grasp_height = self.marker_height + DICE_GRASP_HEIGHT
        self.image.context_menu.connect(self.show_context_menu)
        self.image.message.connect(self.show_robot_message)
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
        self.frame = None
        self.camera_preview = None
        self.set_saved_offsets(box.get("joint_offsets", []))
        iphone_camera._configure_preview_fonts()
        self.processing_previews = []
        if ENABLE_CANNY:
            self.processing_previews.append(canny_preview.CannyPreview(self))
        if ENABLE_HOUGH_CIRCLES:
            self.processing_previews.append(hough_preview.HoughPreview(self))
        self.startup_deadline = time.monotonic() + iphone_camera.STARTUP_TIMEOUT
        drawing_buttons = QtWidgets.QHBoxLayout()
        self.draw_button = QtWidgets.QPushButton("draw")
        self.draw_button.setCheckable(True)
        self.draw_button.setFocusPolicy(QtCore.Qt.NoFocus)
        self.draw_button.setToolTip("Choose a rectangle to draw or edit; click again to finish.")
        self.draw_button.clicked.connect(self.choose_drawing)
        drawing_buttons.addWidget(self.draw_button)
        drawing_buttons.addStretch()
        self.controls_layout.addLayout(drawing_buttons)
        self.offset_controls = joint_offset_controls.JointOffsetControls(
            self.sender, bend_for_position=lambda _position: 0.0, parent=self)
        self.offset_controls.message.connect(self.show_robot_message)
        self.offset_controls.save_button.clicked.connect(self.save_offsets)
        self.controls_layout.addWidget(self.offset_controls)
        controls = QtWidgets.QLabel("Right-click: roll dice / move to dice / delete marker | "
                                   "draw: choose rectangle | Space: pause/resume | "
                                   "Ctrl+ / Ctrl-: zoom | Q / Esc: quit")
        controls.setWordWrap(True)
        controls.setMargin(8)
        self.controls_layout.addWidget(controls)
        robot_controls = QtWidgets.QHBoxLayout()
        default_button = QtWidgets.QPushButton("default")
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
        for shortcut in self.shortcuts:
            if shortcut.key() != QtGui.QKeySequence("Backspace"):
                shortcut.setContext(QtCore.Qt.ApplicationShortcut)
        self.statusBar().showMessage("Waiting for iPhone camera…")
        self.pause_changed.connect(self.on_pause_changed)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def choose_drawing(self, checked):
        if self.image.drawing_mode:
            self.image.stop_drawing()
            return
        self.draw_button.setChecked(False)
        self.menu_open = True
        try:
            menu = QtWidgets.QMenu(self)
            actions = {menu.addAction(name): name for name in rectangle_preview.RECTANGLE_HEIGHTS}
            selected = menu.exec_(self.draw_button.mapToGlobal(self.draw_button.rect().bottomLeft()))
            if selected in actions:
                self.image.start_drawing(actions[selected])
        finally:
            self.menu_open = False

    def on_drawing_mode_changed(self, enabled):
        self.draw_button.setChecked(enabled)
        name = self.image.active_rectangle
        height = rectangle_preview.RECTANGLE_HEIGHTS[name] * 1000 if enabled else 0
        self.drawing_controls.setText(
            f"DRAWING {name} (Z = {height:g} mm): click four corners in order; drag points to move them. "
            "Backspace: remove last corner | Click draw to finish editing")
        self.drawing_controls.setVisible(enabled)

    def on_pause_changed(self, paused):
        if not paused:
            self.startup_deadline = time.monotonic() + iphone_camera.STARTUP_TIMEOUT

    def show_robot_message(self, message):
        self.robot_message = message
        self.statusBar().showMessage(message)

    def set_saved_offsets(self, records, *, persist=False):
        if not isinstance(records, list):
            raise ValueError("Expected a list of position and joint_offsets_deg records.")
        mapping = map_offset.OffsetMap(records)
        if persist:
            config = board_config.load(BOX_YAML)
            config["joint_offsets"] = records
            board_config.save(BOX_YAML, config)
        self.saved_offsets = records
        self.offset_mapping = mapping
        self.show_offset_preview()

    def offset_pixel(self, position):
        if self.plane_mapping is None:
            return None
        point = self.plane_mapping[0] @ numpy.array([*position[:2], 1.0])
        if not numpy.isfinite(point).all() or abs(point[2]) <= 1e-9:
            return None
        pixel = point[:2] / point[2]
        height, width = self.frame.shape[:2]
        return pixel if 0 <= pixel[0] < width and 0 <= pixel[1] < height else None

    def show_offset_preview(self):
        if self.camera_preview is None:
            return
        preview = self.camera_preview.copy()
        map_offset.draw(preview, self.offset_mapping, self.offset_pixel, self.grasp_height)
        for record in self.saved_offsets:
            pixel = self.offset_pixel(record["position"])
            if pixel is not None:
                x, y = pixel.round().astype(int)
                cv2.rectangle(preview, (x - 4, y - 4), (x + 4, y + 4), (0, 0, 0), cv2.FILLED)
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
            records = board_config.load(BOX_YAML).get("joint_offsets", [])
            map_offset.OffsetMap(records)
            existing = None
            if records:
                distances = numpy.linalg.norm(
                    numpy.asarray([record["position"][:2] for record in records]) - position[:2], axis=1)
                nearest = int(numpy.argmin(distances))
                if distances[nearest] <= OFFSET_MATCH_DISTANCE:
                    existing = nearest
            record = {"position": position.tolist(),
                      "joint_offsets_deg": dict(zip(map_offset.ARM_JOINTS, self.sender.joint_offsets.tolist()))}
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
            records = board_config.load(BOX_YAML).get("joint_offsets", [])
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
        if self.frame is None or self.plane_mapping is None:
            return None
        if isinstance(image_position, (QtCore.QPoint, QtCore.QPointF)):
            image_position = (image_position.x(), image_position.y())
        pixel = numpy.asarray(image_position, dtype=numpy.float64)
        if pixel.shape != (2,) or not numpy.isfinite(pixel).all():
            return None
        height, width = self.frame.shape[:2]
        if not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
            return None
        point = self.plane_mapping[1] @ numpy.array([pixel[0], pixel[1], 1.0])
        if not numpy.isfinite(point).all() or point[2] <= 1e-9:
            return None
        # Match Game: map the contact point on the marker plane, then add grasp height.
        return numpy.array([point[0] / point[2], point[1] / point[2], self.grasp_height])

    def roll_dice(self, image_position, *, just_move_to=False):
        """Roll or move to dice at an original-camera image position."""
        if self.startup_state != "ready":
            self.statusBar().showMessage(self.robot_message or "Waiting for the robot's initial position.")
            return
        position = self.dice_position(image_position)
        if position is None:
            self.robot_message = "Dice position unavailable: " + self.position_status
        else:
            offsets = numpy.round(map_offset.interpolate(position, self.offset_mapping), 3)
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
            for preview in self.processing_previews:
                preview.update(self.frame, self.image.image_points("dice_area"), self.image.reference_size)
            if self.paused or self.menu_open or self.image.dragged_index is not None:
                return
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
            self.frame = sample.image
            gray = cv2.cvtColor(sample.image, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self.detector.detectMarkers(gray)
            preview = sample.image.copy()
            if ids is not None:
                draw_markers(preview, corners, ids)
            matches = [] if ids is None else [
                (self.marker_positions[int(marker_id)], points)
                for marker_id, points in zip(ids.flatten(), corners) if int(marker_id) in self.marker_positions]
            model = iphone_camera.approximate_camera_model(sample.image.shape[1::-1])
            pose = estimate_pose(matches, *model)
            mapping = estimate_plane_mapping(matches)
            limit = 5.0 * min(sample.image.shape[:2]) / 1080
            self.plane_mapping = None
            if len(matches) < 2:
                self.position_status = f"4x4 box markers: {len(matches)}/4 visible (need at least 2)"
            elif mapping is None:
                self.position_status = "Invalid 4x4 box-marker plane geometry"
            elif mapping[2] > limit:
                self.position_status = f"4x4 box mapping rejected: {mapping[2]:.1f} px error (limit {limit:.1f})"
            else:
                self.plane_mapping = mapping
                self.position_status = f"4x4 box mapping: {len(matches)}/4 markers, {mapping[2]:.1f} px error"
                if self.robot_message.startswith("Dice position unavailable:"):
                    self.robot_message = ""
            rectangle_mappings = {
                name: plane_mapping_at_height(self.plane_mapping, model[0], self.marker_height, height)
                for name, height in rectangle_preview.RECTANGLE_HEIGHTS.items()}
            self.image.set_mappings(rectangle_mappings, sample.image.shape[1::-1])
            self.pose = None
            if len(matches) < 2:
                pose_status = f"Pose unavailable: {len(matches)}/4 known markers (need 2)"
            elif pose is None:
                pose_status = "Pose unavailable: invalid camera geometry"
            elif pose[2] > limit:
                pose_status = f"Pose rejected: {pose[2]:.1f} px error"
            else:
                self.pose = pose
                draw_robot_base(preview, self.base_corners, pose, *model)
                pose_status = f"Pose: {len(matches)}/4 markers, {pose[2]:.1f} px error (estimated layout)"
            if self.pose is None and self.plane_mapping is not None:
                points = cv2.perspectiveTransform(self.base_corners[:, :2].reshape(1, 4, 2), self.plane_mapping[0])
                if numpy.isfinite(points).all() and numpy.abs(points).max() < 1e7:
                    cv2.polylines(preview, [points.reshape(4, 2).round().astype(numpy.int32)],
                                  True, (255, 200, 0), 3, cv2.LINE_AA)
            self.camera_preview = preview
            self.show_offset_preview()
            for preview in self.processing_previews:
                preview.update(self.frame, self.image.image_points("dice_area"), self.image.reference_size)
            status = f"Live | {self.position_status} | {pose_status}"
            if self.robot_message:
                status += " | " + self.robot_message
            self.statusBar().showMessage(status)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.pose = None
            self.plane_mapping = None
            if self.frame is not None:
                self.image.set_mappings({}, self.frame.shape[1::-1])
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
