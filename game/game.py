"""Show saved ArUco markers, the robot origin axes, and the base outline."""

import dataclasses
import sys
import time
import pathlib

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import board_config
import board_mapping
import camera_calibration
import debug_dialog
import iphone_camera
import joint_offset_controls
import map_offset
import preview_dialog
import ros_scene
import setup.calibrate_pieces

BOARD_YAML = pathlib.Path(__file__).resolve().parent / "setup" / "board.yaml"
BOARD_DATA = board_config.load(BOARD_YAML)
GAME_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_game_preview.json"
DISPLAY_DEFAULTS = {
    "mask_enabled": False,
    "show_fields": True,
    "show_arucos": True,
    "show_pieces": True,
    "show_joint_offsets": True,
}
OFFSET_MATCH_DISTANCE = 0.01  # metres
ARM_JOINTS = map_offset.ARM_JOINTS
OFFSET_MARKER_HALF_SIZE = 4  # Preview pixels, independent of preview scaling.
BOARD_X_OFFSET = 0.012  # Board is this much farther from the robot in +X, metres.

DO_RECORD = False
PLAY_FROM_RECORDING = False # "morning_darkness.mp4"  # Or a filename in setup, e.g. "morning_darkness.mp4".
CAMERA_URL = iphone_camera.DEFAULT_URL

RECORDING_FILE = pathlib.Path(__file__).resolve().parent / "setup" / "recording.mp4"

BASE_CORNERS = numpy.asarray(BOARD_DATA["robot_coordinates"]["robot_base_corners"], dtype=numpy.float64)
BOARD_HEIGHT = BOARD_DATA["robot_coordinates"]["board_height_mm"] / 1000
FIELD_POSITIONS = numpy.asarray(BOARD_DATA["robot_coordinates"]["field_positions"], dtype=float).copy()
FIELD_POSITIONS[:, 0] += BOARD_X_OFFSET
PICKUP_HEIGHT = 0.020  # Grasp-frame height above the detected board contact point, metres.
LIFT_HEIGHT = 0.030  # Vertical lift in metres.
BEND_TABLE_HEIGHTS = (BOARD_HEIGHT + PICKUP_HEIGHT,
                     BOARD_HEIGHT + PICKUP_HEIGHT + LIFT_HEIGHT)

# ROS world coordinates in metres: X forward, Y left, Z up.
# Left and right are from the robot's perspective (opposite to us).
ARUCOS = {marker["id"]: marker["corners"]
          for marker in BOARD_DATA["robot_coordinates"]["aruco_markers"]}



def load_joint_offsets():
    records = board_config.load(BOARD_YAML).get("joint_offsets", [])
    if not isinstance(records, list):
        raise ValueError("Expected a list of field_id and joint_offsets_deg records.")
    for record in records:
        if (not isinstance(record, dict) or type(record.get("field_id")) is not int
                or not 0 <= record["field_id"] < len(FIELD_POSITIONS)
                or not isinstance(record.get("joint_offsets_deg"), dict)
                or any(joint not in record["joint_offsets_deg"] for joint in ARM_JOINTS)):
            raise ValueError("Expected a valid field_id and joint_offsets_deg for joint1 through joint4.")
        angles = numpy.asarray([record["joint_offsets_deg"][joint] for joint in ARM_JOINTS], dtype=float)
        if angles.shape != (4,) or not numpy.isfinite(angles).all():
            raise ValueError("Each record needs four finite joint offsets in degrees.")
    return records


def write_joint_offsets(records):
    data = board_config.load(BOARD_YAML)
    data["joint_offsets"] = records
    board_config.save(BOARD_YAML, data)


def estimate_pose(matches, camera_matrix, distortion):
    # Each ARUCOS entry follows the detector's corner order (0, 1, 2, 3).
    known = [(ARUCOS[marker_id], corners) for _name, marker_id, corners in matches
             if marker_id in ARUCOS]
    if not known:
        return None
    object_points = numpy.concatenate([numpy.asarray(points, dtype=numpy.float64) for points, _ in known])
    # Express marker coordinates in robot space before solving the pose.
    object_points[:, 0] += BOARD_X_OFFSET
    image_points = numpy.concatenate([corners.reshape(4, 2) for _, corners in known]).astype(numpy.float64)
    try:
        success, rotation, translation = cv2.solvePnP(
            object_points, image_points, camera_matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None
    if not success or not numpy.isfinite(rotation).all() or not numpy.isfinite(translation).all():
        return None
    rotation_matrix, _ = cv2.Rodrigues(rotation)
    if numpy.any((object_points @ rotation_matrix.T + translation.reshape(1, 3))[:, 2] <= 0):
        return None
    projected, _ = cv2.projectPoints(object_points, rotation, translation, camera_matrix, distortion)
    error = numpy.sqrt(numpy.mean(numpy.sum((projected.reshape(-1, 2) - image_points) ** 2, axis=1)))
    return rotation, translation, float(error)



def position_on_board(center, pose, camera_matrix, distortion):
    """Intersect an original-frame pixel ray with the marker plane, in ROS world metres."""
    return board_mapping.position_on_plane(center, pose, camera_matrix, distortion, BOARD_HEIGHT)


def load_detectors(path=BOARD_YAML):
    data = board_config.load(path)
    markers = data.get("robot_coordinates", data).get("aruco_markers")
    if not isinstance(markers, list) or not markers:
        raise ValueError(f"No saved ArUco markers in {path}. Save the board annotations first.")
    groups = {}
    for marker in markers:
        if not isinstance(marker, dict):
            raise ValueError("Each saved marker needs a dictionary and an integer ID.")
        name, marker_id = marker.get("dictionary"), marker.get("id")
        if not isinstance(name, str) or not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
            raise ValueError(f"Unknown ArUco dictionary: {name!r}")
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
        if type(marker_id) is not int or not 0 <= marker_id < len(dictionary.bytesList):
            raise ValueError(f"Invalid marker ID {marker_id!r} for {name}.")
        groups.setdefault(name, set()).add(marker_id)
    return [
        (name, cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))), ids)
        for name, ids in groups.items()
    ]


def detect_markers(frame, detectors):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    matches = []
    for name, detector, saved_ids in detectors:
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None:
            for points, marker_id in zip(corners, ids.flatten()):
                if int(marker_id) in saved_ids:
                    matches.append((name, int(marker_id), points))
    return matches


def draw_label(image, text, position):
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.9
    (width, height), baseline = cv2.getTextSize(text, font, scale, 1)
    x = max(3, min(int(position[0]), image.shape[1] - width - 4))
    y = max(height + 3, min(int(position[1]), image.shape[0] - baseline - 4))
    cv2.rectangle(image, (x - 3, y - height - 3), (x + width + 3, y + baseline + 3), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), font, scale, (0, 255, 255), 1, cv2.LINE_AA)


def preview_points(points, frame, preview):
    points = numpy.asarray(points, dtype=numpy.float32).reshape(-1, 2).copy()
    scale_x, scale_y = preview.shape[1] / frame.shape[1], preview.shape[0] / frame.shape[0]
    points[:, 0] = (points[:, 0] + 0.5) * scale_x - 0.5
    points[:, 1] = (points[:, 1] + 0.5) * scale_y - 0.5
    return points


@dataclasses.dataclass(frozen=True)
class PieceView:
    index: int
    color: str
    contour: numpy.ndarray
    center: numpy.ndarray
    board_position: numpy.ndarray | None  # Base contact point in ROS world metres.


@dataclasses.dataclass(frozen=True)
class OffsetMarker:
    record: dict
    center: numpy.ndarray


@dataclasses.dataclass(frozen=True)
class BoardProjection:
    pose: tuple | None
    camera_matrix: numpy.ndarray
    distortion: numpy.ndarray
    frame_size: tuple
    preview_size: tuple

    def position_at(self, point):
        """Undo preview scaling before intersecting the board plane."""
        width, height = self.frame_size
        preview_width, preview_height = self.preview_size
        x, y = point
        pixel = ((x + 0.5) * width / preview_width - 0.5,
                 (y + 0.5) * height / preview_height - 0.5)
        return position_on_board(pixel, self.pose, self.camera_matrix, self.distortion)

    def preview_at(self, position):
        """Project a world position onto the displayed camera frame."""
        if self.pose is None:
            return None
        rotation, translation, _error = self.pose
        position = numpy.asarray(position, dtype=float).reshape(3)
        rotation_matrix, _ = cv2.Rodrigues(rotation)
        camera_position = rotation_matrix @ position + numpy.asarray(translation).reshape(3)
        if not numpy.isfinite(camera_position).all() or camera_position[2] <= 0:
            return None
        pixel, _ = cv2.projectPoints(position.reshape(1, 3), rotation, translation,
                                     self.camera_matrix, self.distortion)
        point = (pixel.reshape(2) + 0.5) * (numpy.asarray(self.preview_size) / self.frame_size) - 0.5
        return point if numpy.isfinite(point).all() else None


def make_preview(frame, matches, camera_matrix, distortion,
                 *, pose, mapping, mask_enabled=False, show_fields=True, show_arucos=True,
                 show_pieces=True, piece_views=None, saved_offsets=(), offset_markers=None, offset_mapping=None,
                 field_points=None, camera_label="Approximate camera", piece_settings=None,
                 show_joint_offsets=True):
    annotated = frame.copy()
    pieces = []
    contour_count = axis_count = 0
    if show_pieces:
        if piece_settings is None:
            piece_settings = setup.calibrate_pieces.load_settings(setup.calibrate_pieces.SETTINGS_FILE)
        # Detection always uses the board region; M only changes the displayed crop.
        if mapping is not None:
            region = numpy.zeros(frame.shape[:2], dtype=numpy.uint8)
            cv2.fillConvexPoly(region, numpy.asarray(mapping[1]).round().astype(numpy.int32), 255)
            detection, pieces, contour_count, axis_count = setup.calibrate_pieces.detection_preview(
                frame, piece_settings["colors"], region=region,
                display_elements=piece_settings.get("display_elements"),
                enabled_colors=piece_settings.get("enabled_colors"),
                blend_percent=piece_settings.get("blend_percent", 100))
            annotated[region != 0] = detection[region != 0]
    if pose is not None:
        board_mapping.draw_pose_overlay(annotated, BASE_CORNERS, pose, camera_matrix, distortion)
    # Keep the camera orientation for both recognition and display.
    preview = annotated
    if show_arucos:
        for _name, marker_id, corners in matches:
            points = preview_points(corners, frame, preview)
            cv2.polylines(preview, [points.round().astype("int32")], True, (0, 255, 0), 2, cv2.LINE_AA)
            center = points.mean(axis=0)
            for corner_id, point in enumerate(points):
                position = tuple(int(round(value)) for value in point)
                cv2.circle(preview, position, 5, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(preview, position, 3, (255, 255, 0), -1, cv2.LINE_AA)
                x = position[0] + 9 if point[0] >= center[0] else position[0] - 21
                y = position[1] + 23 if point[1] >= center[1] else position[1] - 9
                draw_label(preview, str(corner_id), (x, y))
            draw_label(preview, f"ID {marker_id}", center)
    rectangle = None
    if field_points is not None:
        field_points.clear()
    if mapping is not None:
        fields, rectangle = mapping
        rectangle = preview_points(rectangle, frame, preview)
        if show_fields:
            points = preview_points(fields, frame, preview)
            if field_points is not None:
                field_points.extend(points)
            for index, point in enumerate(points):
                position = tuple(point.round().astype(int))
                cv2.circle(preview, position, 4, (0, 255, 0), 1, cv2.LINE_AA)
                cv2.putText(preview, str(index), (position[0] + 6, position[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 255, 0), 3, cv2.LINE_AA)
    board_positions = []
    for _color, _contour, center in pieces:
        board_position = position_on_board(center, pose, camera_matrix, distortion)
        board_positions.append(board_position)
    status = (f" | {contour_count} contours | {axis_count} axes | {len(pieces)} pieces"
              if show_pieces else "")
    if show_arucos:
        pose_status = "Pose: unavailable" if pose is None else f"Pose RMS: {pose[2]:.1f} px"
        status += f" | {len(matches)} markers | {pose_status}"
    status += " | " + camera_label
    mapping_status = "Board mapped" if mapping is not None else "Board mapping unavailable"
    title = (f"Game | Camera: {frame.shape[1]}x{frame.shape[0]} | {mapping_status}{status}"
             f" | M: mask {'on' if mask_enabled else 'off'}"
             f" | F: fields {'on' if show_fields else 'off'}"
             f" | A: ArUco {'on' if show_arucos else 'off'}"
             f" | P: pieces {'on' if show_pieces else 'off'}"
             f" | B: joint offsets {'on' if show_joint_offsets else 'off'}"
             f" | Q: quit")
    if mask_enabled:
        preview = board_mapping.mask_rectangle(preview, rectangle)
    if piece_views is not None:
        piece_views[:] = [PieceView(index, color,
                                   preview_points(contour, frame, preview),
                                   preview_points([center], frame, preview)[0], position)
                         for index, ((color, contour, center), position) in enumerate(zip(pieces, board_positions))]
    projection = BoardProjection(pose, camera_matrix, distortion, frame.shape[1::-1], preview.shape[1::-1])
    markers = []
    if show_joint_offsets:
        if offset_mapping is None:
            offset_mapping = map_offset.OffsetMap(saved_offsets, FIELD_POSITIONS)
        map_offset.draw(preview, offset_mapping, projection.preview_at, BOARD_HEIGHT)
        for record in saved_offsets:
            point = projection.preview_at(FIELD_POSITIONS[record["field_id"]])
            if point is None or not (0 <= point[0] < preview.shape[1] and 0 <= point[1] < preview.shape[0]):
                continue
            x, y = point.round().astype(int)
            size = OFFSET_MARKER_HALF_SIZE
            cv2.rectangle(preview, (x - size, y - size), (x + size, y + size), (0, 0, 0), cv2.FILLED)
            markers.append(OffsetMarker(record, numpy.array([x, y])))
    if offset_markers is not None:
        offset_markers[:] = markers
    return preview, title, projection


def draw_bend_circle(image, projection, shoulder, radius):
    angles = numpy.linspace(0, 2 * numpy.pi, 181)
    points = [projection.preview_at([shoulder.x + radius * numpy.cos(angle),
                                     shoulder.y + radius * numpy.sin(angle), BOARD_HEIGHT])
              for angle in angles]
    height, width = image.shape[:2]
    for start, end in zip(points, points[1:]):
        if start is None or end is None:
            continue
        segment = numpy.asarray([start, end])
        if not numpy.isfinite(segment).all() or numpy.abs(segment).max() > 1e8:
            continue
        start, end = (tuple(map(int, point)) for point in segment.round())
        visible, start, end = cv2.clipLine((0, 0, width, height), start, end)
        if visible:
            cv2.line(image, start, end, (0, 0, 0), 2, cv2.LINE_AA)


class GameImagePreview(preview_dialog.ImagePreview):
    context_menu = QtCore.pyqtSignal(object, object, object)

    def __init__(self):
        super().__init__()
        self.pieces = []
        self.offset_markers = []
        self.field_points = []
        self.projection = None

    def set_targets(self, pieces, projection, offset_markers=(), field_points=()):
        self.pieces = list(pieces)
        self.offset_markers = list(offset_markers)
        self.field_points = list(field_points)
        self.projection = projection

    def field_at(self, position):
        if not self.field_points:
            return None
        distances = numpy.linalg.norm(numpy.asarray(self.field_points) - [position.x(), position.y()], axis=1)
        index = int(numpy.argmin(distances))
        return index if distances[index] <= 12 else None

    def piece_at(self, position):
        point = (float(position.x()), float(position.y()))
        for piece in reversed(self.pieces):
            contour = piece.contour.astype(numpy.float32).reshape(-1, 1, 2)
            if (cv2.pointPolygonTest(contour, point, False) >= 0
                    or numpy.linalg.norm(piece.center - point) <= 10):
                return piece
        return None

    def marker_at(self, position):
        point = numpy.array([position.x(), position.y()], dtype=float)
        for marker in reversed(self.offset_markers):
            if numpy.max(numpy.abs(marker.center - point)) <= OFFSET_MARKER_HALF_SIZE + 2:
                return marker
        return None

    def contextMenuEvent(self, event):
        position = QtCore.QPointF(
            (event.pos().x() + 0.5) / self.display_scale[0] - 0.5,
            (event.pos().y() + 0.5) / self.display_scale[1] - 0.5)
        piece = self.piece_at(position)
        self.context_menu.emit(piece, position, event.globalPos())
        event.accept()


class GameWindow(preview_dialog.PreviewWindow):
    def __init__(self, source, sender):
        super().__init__("Game", GAME_PREVIEW_JSON, image=GameImagePreview())
        self.source = source
        self.calibration = camera_calibration.CameraModel()
        self.sender = sender
        self.debug_dialog = debug_dialog.DebugDialog(self)
        self.sender.attempt_logger = self.debug_dialog
        self.debug_dialog.run_again_requested.connect(self.run_attempt_again)
        self.sender.prepare_bend_ranges(BEND_TABLE_HEIGHTS)
        self.detectors = load_detectors()
        self.mapper = board_mapping.BoardMapping(BOARD_YAML)
        self.set_saved_offsets(load_joint_offsets())
        self.camera_model = None
        self.camera_size = None
        self.last_four_marker_pose = None
        self.last_four_marker_mapping = None
        self.tracking_status = "Pose: waiting | Board: waiting"
        self.sequence = 0
        self.frame = None
        self.current_pose = None
        self.current_mapping = None
        display_state = self.saved_settings.get("display_state", {})
        if not isinstance(display_state, dict):
            display_state = {}
        for name, default in DISPLAY_DEFAULTS.items():
            value = display_state.get(name, default)
            setattr(self, name, value if isinstance(value, bool) else default)
        self.menu_open = False
        self.preview_dirty = False
        self.last_frame_time = time.perf_counter()
        self.fps = 0.0
        piece_settings = setup.calibrate_pieces.default_settings()
        piece_message = "Using defaults. Press S to save them."
        if setup.calibrate_pieces.SETTINGS_FILE.exists():
            try:
                piece_settings = setup.calibrate_pieces.load_settings(setup.calibrate_pieces.SETTINGS_FILE)
                piece_message = "Loaded saved piece settings."
            except (OSError, ValueError) as error:
                piece_message = f"Could not load piece settings; using defaults: {error}"
        self.piece_controls = setup.calibrate_pieces.ControlsDialog(
            piece_settings, setup.calibrate_pieces.SETTINGS_FILE, parent=self,
            display_settings=display_state)
        self.piece_controls.status.setText(piece_message)
        self.piece_dock = QtWidgets.QDockWidget("Piece calibration", self)
        self.piece_dock.setWidget(self.piece_controls)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.piece_dock)
        self.piece_controls.settings_changed.connect(self.invalidate_pieces)
        self.piece_controls.save_requested.connect(self.save_piece_settings)
        self.piece_controls.reload_requested.connect(self.reload_piece_settings)
        self.image.context_menu.connect(self.show_context_menu)
        self.legend = QtWidgets.QLabel()
        self.legend.setMargin(8)
        controls = QtWidgets.QLabel("Space: pause/resume | M: mask | F: fields | "
                                   "A: ArUco | P: pieces | B: joint offsets | S: save pieces | R: reload pieces | Ctrl+ / Ctrl-: zoom | "
                                   "Left/Right: step paused recording | "
                                   "Right-click: Send / Move piece to same place / Move piece to field / Move robot / delete marker | "
                                   "Q / Esc: quit")
        controls.setWordWrap(True)
        controls.setMargin(8)
        layout = self.controls_layout
        self.offset_controls = joint_offset_controls.JointOffsetControls(
            sender, bend_for_position=self.automatic_bend, parent=self)
        self.offset_controls.message.connect(self.statusBar().showMessage)
        self.offset_controls.save_button.clicked.connect(self.save_offsets)
        layout.addWidget(self.offset_controls)
        layout.addWidget(self.legend)
        layout.addWidget(controls)
        self.frame_buttons = []
        self.frame_shortcuts = []
        self.frame_position = None
        if source.play_from_recording:
            playback_controls = QtWidgets.QHBoxLayout()
            for label, key, direction in (("← Previous frame", "Left", -1), ("Next frame →", "Right", 1)):
                button = QtWidgets.QPushButton(label)
                button.setFocusPolicy(QtCore.Qt.NoFocus)
                button.clicked.connect(lambda _checked=False, direction=direction: self.step_frame(direction))
                playback_controls.addWidget(button)
                self.frame_buttons.append(button)
                shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
                shortcut.setAutoRepeat(False)
                shortcut.activated.connect(lambda direction=direction: self.step_frame(direction))
                self.frame_shortcuts.append(shortcut)
            self.frame_position = QtWidgets.QLabel()
            playback_controls.addWidget(self.frame_position)
            playback_controls.addStretch()
            layout.addLayout(playback_controls)
        blend_controls = QtWidgets.QHBoxLayout()
        blend_controls.addWidget(QtWidgets.QLabel("Mask"))
        self.piece_blend = setup.calibrate_pieces.BlendSlider()
        mask_percent = display_state.get("blend_percent", 100)
        self.piece_blend.setValue(mask_percent if type(mask_percent) is int and 0 <= mask_percent <= 100 else 100)
        blend_controls.addWidget(self.piece_blend, 1)
        self.piece_blend_value = QtWidgets.QLabel(f"{self.piece_blend.value()}%")
        blend_controls.addWidget(self.piece_blend_value)
        self.piece_blend.valueChanged.connect(self.on_piece_blend_changed)
        self.piece_controls.display_layout.addLayout(blend_controls)
        gripper_controls = QtWidgets.QHBoxLayout()
        self.update_ros_button = QtWidgets.QPushButton("update ros pieces")
        self.update_ros_button.setFocusPolicy(QtCore.Qt.NoFocus)
        self.update_ros_button.clicked.connect(self.update_ros_pieces)
        gripper_controls.addWidget(self.update_ros_button)
        default_button = QtWidgets.QPushButton("default")
        default_button.setFocusPolicy(QtCore.Qt.NoFocus)
        default_button.clicked.connect(
            lambda checked=False: self.statusBar().showMessage(self.sender.default_pose()))
        gripper_controls.addWidget(default_button)
        for label, posture in (("open", "piece_open"), ("close", "close")):
            button = QtWidgets.QPushButton(label)
            button.setFocusPolicy(QtCore.Qt.NoFocus)
            button.clicked.connect(lambda checked=False, posture=posture:
                                   self.statusBar().showMessage(self.sender.gripper(posture)))
            gripper_controls.addWidget(button)
        attempts_button = QtWidgets.QPushButton("Attempts")
        attempts_button.setFocusPolicy(QtCore.Qt.NoFocus)
        attempts_button.clicked.connect(self.show_attempts)
        gripper_controls.addWidget(attempts_button)
        gripper_controls.addStretch()
        layout.addLayout(gripper_controls)
        self.statusBar().showMessage(sender.error or "Right-click to Send a piece or move the robot to a piece or position.")
        self.pause_changed.connect(self.on_pause_changed)
        for key in ("M", "F", "A", "P", "B"):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(lambda key=key: self.handle_key(key))
            self.shortcuts.append(shortcut)
        for key, callback in (("S", self.save_piece_settings), ("R", self.reload_piece_settings)):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        self.update_legend()

    def invalidate_pieces(self):
        self.preview_dirty = True

    def update_ros_controls(self):
        self.update_ros_button.setEnabled(
            self.sender.node is not None and self.sender.pending is None
            and self.current_pose is not None and self.current_mapping is not None)

    def update_ros_pieces(self):
        if self.sender.node is None:
            self.statusBar().showMessage(self.sender.error)
            return
        if self.sender.pending is not None:
            self.statusBar().showMessage("Waiting for the previous ROS request.")
            return
        if (self.frame is None or self.current_pose is None or self.current_mapping is None
                or self.camera_model is None):
            self.statusBar().showMessage("Board position unavailable. Keep the ArUco markers visible.")
            return
        try:
            # Use a fresh detection snapshot even when piece overlays are hidden.
            settings = self.piece_settings()
            region = numpy.zeros(self.frame.shape[:2], dtype=numpy.uint8)
            cv2.fillConvexPoly(region, numpy.asarray(self.current_mapping[1]).round().astype(numpy.int32), 255)
            _preview, detections, _contours, _axes = setup.calibrate_pieces.detection_preview(
                self.frame, settings["colors"], region=region,
                display_elements=dict.fromkeys((key for key, _label in setup.calibrate_pieces.DISPLAY_ELEMENTS), False),
                enabled_colors=settings["enabled_colors"], blend_percent=0)
            pieces, offsets, bends = [], [], []
            for color, contour, center in detections:
                position = position_on_board(center, self.current_pose, *self.camera_model)
                if position is None or not numpy.isfinite(position).all():
                    continue
                target = position.copy()
                target[2] += PICKUP_HEIGHT
                bends.append(self.sender.automatic_bend_degrees(target, BEND_TABLE_HEIGHTS[0]))
                offsets.append(numpy.round(map_offset.interpolate(position, self.offset_mapping), 3))
                pieces.append(PieceView(len(pieces), color, contour, center, position))
            if detections and not pieces:
                raise ValueError("Detected base centers could not be mapped to world positions.")
            self.statusBar().showMessage(self.sender.update_pieces(
                pieces, joint_offsets=offsets, bends=bends, grasp_height=PICKUP_HEIGHT))
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.statusBar().showMessage(f"Cannot update ROS pieces: {error}")
        self.update_ros_controls()

    def on_piece_blend_changed(self, percent):
        self.piece_blend_value.setText(f"{percent}%")
        self.invalidate_pieces()

    def piece_settings(self):
        settings = self.piece_controls.settings()
        settings.update(self.piece_controls.display_settings())
        settings["blend_percent"] = self.piece_blend.value()
        return settings

    def save_piece_settings(self):
        try:
            setup.calibrate_pieces.save_settings(setup.calibrate_pieces.SETTINGS_FILE, self.piece_controls.settings())
        except (OSError, ValueError) as error:
            self.piece_controls.status.setText(f"Could not save piece settings: {error}")
        else:
            self.piece_controls.status.setText("Saved color and algorithm settings for all four colors.")

    def reload_piece_settings(self):
        try:
            settings = setup.calibrate_pieces.load_settings(setup.calibrate_pieces.SETTINGS_FILE)
        except (OSError, ValueError) as error:
            self.piece_controls.status.setText(f"Could not reload piece settings: {error}")
        else:
            self.piece_controls.apply_settings(settings)
            self.piece_controls.status.setText("Reloaded color and algorithm settings for all four colors.")

    def run_attempt_again(self, record):
        message = self.sender.run_again(record)
        self.statusBar().showMessage(message)
        self.debug_dialog.status_label.setText(message)
        self.offset_controls.update_offsets()

    def show_attempts(self):
        self.debug_dialog.show()
        self.debug_dialog.raise_()
        self.debug_dialog.activateWindow()

    def update_legend(self):
        self.legend.setText(
            f"{'PAUSED' if self.paused else 'LIVE'} | FPS: {self.fps:.1f} | "
            f"{self.tracking_status} | "
            f"Mask: {'on' if self.mask_enabled else 'off'} | Fields: {'on' if self.show_fields else 'off'} | "
            f"ArUco: {'on' if self.show_arucos else 'off'} | Pieces: {'on' if self.show_pieces else 'off'} | "
            f"Joint offsets: {'on' if self.show_joint_offsets else 'off'}")
        self.update_playback_controls()
        self.update_ros_controls()

    def update_playback_controls(self):
        if self.frame_position is None:
            return
        index, count = self.source.frame_index, self.source.frame_count
        self.frame_position.setText(f"Frame {index + 1}" + (f" / {count}" if count else ""))
        self.frame_buttons[0].setEnabled(self.paused and index > 0)
        self.frame_buttons[1].setEnabled(self.paused and (not count or index < count - 1))
        for shortcut in self.frame_shortcuts:
            shortcut.setEnabled(self.paused)

    def step_frame(self, direction):
        if not self.paused or not self.source.play_from_recording or self.menu_open:
            return
        try:
            sample = self.source.step(direction, after_sequence=self.sequence)
            self.sequence, self.frame = sample.sequence, sample.image
            # Recalculate camera geometry for the selected frame after seeking.
            self.last_four_marker_pose = None
            self.last_four_marker_mapping = None
            self.preview_dirty = True
            self.tick()
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.statusBar().showMessage(str(error))

    def on_pause_changed(self, paused):
        self.last_frame_time = time.perf_counter()
        self.update_legend()

    def handle_key(self, key):
        attribute = {"M": "mask_enabled", "F": "show_fields",
                     "A": "show_arucos", "P": "show_pieces", "B": "show_joint_offsets"}.get(key)
        if attribute is not None:
            setattr(self, attribute, not getattr(self, attribute))
            self.preview_dirty = True
        self.update_legend()

    def automatic_bend(self, position):
        try:
            return self.sender.automatic_bend_degrees(position, BEND_TABLE_HEIGHTS[0])
        except ValueError as error:
            self.statusBar().showMessage(f"Cannot move robot: {error}.")
            return None

    def set_saved_offsets(self, records, *, persist=False):
        mapping = map_offset.OffsetMap(records, FIELD_POSITIONS)
        if persist:
            write_joint_offsets(records)
        self.offset_mapping = mapping
        self.saved_offsets = records
        self.preview_dirty = True

    def move_robot_to(self, position, *, piece_id=None):
        bend = self.automatic_bend(position)
        if bend is None:
            return
        target = numpy.asarray(position, dtype=float).copy()
        target[2] += PICKUP_HEIGHT
        lifted = target.copy()
        lifted[2] += LIFT_HEIGHT
        try:
            lifted_bend = self.sender.automatic_bend_degrees(lifted, BEND_TABLE_HEIGHTS[1])
        except ValueError as error:
            self.statusBar().showMessage(f"Cannot move robot: {error}.")
            return
        # Match the three decimals displayed by the degree controls.
        offsets = numpy.round(map_offset.interpolate(target, self.offset_mapping), 3)
        previous = self.sender.pending
        message = self.sender.move(target, lifted, pickup_bend=bend, lifted_bend=lifted_bend,
                                   joint_offsets=offsets, just_move_to=True, piece_id=piece_id)
        self.statusBar().showMessage(message)
        if self.sender.pending is not previous:
            self.offset_controls.update_offsets()
            for edit, value in zip(self.offset_controls.edits, offsets):
                edit.blockSignals(True)
                edit.setText(f"{value:.3f}")
                edit.blockSignals(False)

    def move_piece_to_field(self, piece):
        field_id, accepted = QtWidgets.QInputDialog.getInt(
            self, "Move piece to field", "Destination field ID:", 0, 0, len(FIELD_POSITIONS) - 1)
        if accepted:
            self.move_piece(piece, field_id=field_id)

    def move_piece(self, piece, field_id=None):
        if piece.board_position is None:
            self.statusBar().showMessage("Piece position unavailable. Keep the ArUco markers visible.")
            return
        pickup = numpy.asarray(piece.board_position, dtype=float).copy()
        pickup[2] += PICKUP_HEIGHT
        lifted = pickup.copy()
        lifted[2] += LIFT_HEIGHT
        destination_args = {}
        try:
            destination, lifted_destination = pickup, lifted
            if field_id is not None:
                destination = FIELD_POSITIONS[field_id].copy()
                destination[2] += PICKUP_HEIGHT
                lifted_destination = destination.copy()
                lifted_destination[2] += LIFT_HEIGHT
            pickup_bend = self.sender.common_bend_degrees(
                [(pickup, BEND_TABLE_HEIGHTS[0]), (destination, BEND_TABLE_HEIGHTS[0])])
            lifted_bend = self.sender.common_bend_degrees(
                [(lifted, BEND_TABLE_HEIGHTS[1]), (lifted_destination, BEND_TABLE_HEIGHTS[1])])
            if field_id is not None:
                destination_args = dict(
                    destination_position=destination, lifted_destination_position=lifted_destination,
                    destination_bend=pickup_bend, lifted_destination_bend=lifted_bend,
                    destination_joint_offsets=numpy.round(map_offset.interpolate(destination, self.offset_mapping), 3))
        except ValueError as error:
            self.statusBar().showMessage(f"Cannot move piece: {error}.")
            return
        offsets = numpy.round(map_offset.interpolate(pickup, self.offset_mapping), 3)
        message = self.sender.move(pickup, lifted, pickup_bend=pickup_bend,
                                   lifted_bend=lifted_bend, joint_offsets=offsets,
                                   piece_id=self.sender.synced_piece_id(piece), **destination_args)
        self.statusBar().showMessage(message)
        self.offset_controls.update_offsets()

    def save_offsets(self):
        self.offset_controls.update_offsets()
        if not self.offset_controls.save_button.isEnabled():
            self.statusBar().showMessage("Wait for the requested offset position to be reached before saving.")
            return
        measured = self.offset_controls.last_move_position[:2].copy()
        offsets = self.sender.joint_offsets.copy()
        try:
            distances = numpy.linalg.norm(FIELD_POSITIONS[:, :2] - measured, axis=1)
            field_id = int(numpy.argmin(distances))
            if distances[field_id] > OFFSET_MATCH_DISTANCE:
                raise ValueError("Move the robot to a field before saving offsets.")
            pairs = load_joint_offsets()
            existing = next((index for index, pair in enumerate(pairs) if pair["field_id"] == field_id), None)
            pair = {"field_id": field_id,
                    "joint_offsets_deg": dict(zip(ARM_JOINTS, offsets.tolist()))}
            if existing is not None:
                answer = QtWidgets.QMessageBox.question(
                    self, "Overwrite offsets?",
                    f"Overwrite saved offsets for field {field_id}?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
                if answer != QtWidgets.QMessageBox.Yes:
                    return
                pairs[existing] = pair
            else:
                pairs.append(pair)
            self.set_saved_offsets(pairs, persist=True)
            self.statusBar().showMessage(f"Saved offsets for field {field_id} to {BOARD_YAML.name}.")
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.statusBar().showMessage(f"Could not save offsets: {error}")

    def delete_marker(self, marker):
        try:
            records = load_joint_offsets()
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
            marker = self.image.marker_at(image_position)
            delete = menu.addAction("delete marker") if marker is not None else None
            if delete is not None:
                menu.addSeparator()
            projection = self.image.projection
            field = self.image.field_at(image_position)
            field_target = (projection.position_at(self.image.field_points[field])
                            if field is not None and projection is not None else None)
            move_field = None
            if field is not None:
                move_field = menu.addAction(f"Move robot to field {field}")
                move_field.setEnabled(field_target is not None)
            target = (projection.position_at((image_position.x(), image_position.y()))
                      if projection is not None else None)
            if target is None:
                move_position = menu.addAction("Position unavailable — keep the ArUco markers visible")
            else:
                x, y, z = target * 1000.0
                move_position = menu.addAction(f"Move robot to X={x:.1f} Y={y:.1f} Z={z:.1f} mm")
            move_position.setEnabled(target is not None)
            range_position = piece.board_position if piece is not None else target
            distance = self.sender.robot_distance(range_position)
            distance_text = "unavailable" if distance is None else f"{distance * 1000:.1f} mm"
            menu.addAction(f"Distance to robot: {distance_text}").setEnabled(False)
            for label, height in zip(("board", "lifted"), BEND_TABLE_HEIGHTS):
                bend_range = self.sender.bend_range_text(range_position, height)
                menu.addAction(f"Bend range ({label}, Z={height * 1000:g} mm): {bend_range}").setEnabled(False)
            menu.addSeparator()
            send = move_robot = move_piece_action = move_piece_field_action = None
            if piece is not None:
                send = menu.addAction("Send")
                send.setEnabled(piece.board_position is not None)
                move_robot = menu.addAction("Move robot to piece")
                move_robot.setEnabled(piece.board_position is not None)
                move_piece_action = menu.addAction("Move piece to same place")
                move_piece_action.setEnabled(piece.board_position is not None)
                move_piece_field_action = menu.addAction("Move piece to field…")
                move_piece_field_action.setEnabled(piece.board_position is not None)
            selected = menu.exec_(global_position)
            if delete is not None and selected == delete:
                self.delete_marker(marker)
            elif move_field is not None and selected == move_field:
                self.move_robot_to(field_target)
            elif target is not None and selected == move_position:
                self.move_robot_to(target)
            elif send is not None and selected == send:
                self.statusBar().showMessage(self.sender.send(piece))
            elif move_robot is not None and selected == move_robot:
                self.move_robot_to(piece.board_position, piece_id=self.sender.synced_piece_id(piece))
            elif move_piece_action is not None and selected == move_piece_action:
                self.move_piece(piece)
            elif move_piece_field_action is not None and selected == move_piece_field_action:
                self.move_piece_to_field(piece)
        finally:
            self.menu_open = False

    def tick(self):
        try:
            previous_ranges = self.sender.bend_ranges
            message = self.sender.check_updates()
            if self.sender.bend_ranges is not previous_ranges:
                self.preview_dirty = True
            if message:
                self.statusBar().showMessage(message)
            self.update_ros_controls()
            self.offset_controls.update_offsets()
            if self.menu_open:
                return
            if not self.paused:
                sample = self.source.latest(after_sequence=self.sequence)
                if sample is not None:
                    self.sequence, self.frame = sample.sequence, sample.image
                    now = time.perf_counter()
                    instant = 1.0 / max(now - self.last_frame_time, 1e-9)
                    self.fps = instant if not self.fps else 0.9 * self.fps + 0.1 * instant
                    self.last_frame_time = now
                    self.preview_dirty = True
            if self.frame is None or not self.preview_dirty:
                return
            size = (self.frame.shape[1], self.frame.shape[0])
            if self.camera_size != size:
                self.last_four_marker_pose = None
                self.last_four_marker_mapping = None
                self.camera_model = self.calibration.for_size(size)
                self.camera_size = size
                print(f"{self.calibration.description} for {size[0]}x{size[1]} frames.")
            views = []
            markers = []
            fields = []
            matches = detect_markers(self.frame, self.detectors)
            marker_count = len({marker_id for _name, marker_id, _corners in matches if marker_id in ARUCOS})
            has_four_markers = marker_count >= 4
            if not has_four_markers and self.last_four_marker_pose is not None:
                pose = self.last_four_marker_pose
                pose_source = "stored"
            else:
                pose = estimate_pose(matches, *self.camera_model)
                pose_source = "recalculated" if pose is not None else "recalculated (unavailable)"
                if has_four_markers and pose is not None:
                    self.last_four_marker_pose = pose
            if not has_four_markers and self.last_four_marker_mapping is not None:
                mapping = self.last_four_marker_mapping
                mapping_source = "stored"
            else:
                mapping = self.mapper.map_to_frame(matches)
                mapping_source = "recalculated" if mapping is not None else "recalculated (unavailable)"
                if has_four_markers and mapping is not None:
                    self.last_four_marker_mapping = mapping
            self.tracking_status = (f"Pose: {pose_source} | Board: {mapping_source} | "
                                    f"Markers: {marker_count}/4")
            preview, title, projection = make_preview(
                self.frame, matches, *self.camera_model, pose=pose, mapping=mapping,
                mask_enabled=self.mask_enabled, show_fields=self.show_fields,
                show_arucos=self.show_arucos, show_pieces=self.show_pieces,
                piece_views=views, saved_offsets=self.saved_offsets, offset_markers=markers,
                offset_mapping=self.offset_mapping, field_points=fields, camera_label=self.calibration.description,
                piece_settings=self.piece_settings(), show_joint_offsets=self.show_joint_offsets)
            radius = self.sender.zero_bend_distances.get(BEND_TABLE_HEIGHTS[0])
            if radius is not None:
                draw_bend_circle(preview, projection, self.sender.bend_ranges.shoulder, radius)
            self.image.set_targets(views, projection, markers, fields)
            self.current_pose, self.current_mapping = pose, mapping
            self.show_frame(preview)
            self.setWindowTitle(title)
            self.preview_dirty = False
            self.update_legend()
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            print(error, file=sys.stderr)
            self.current_pose = self.current_mapping = None
            self.update_ros_controls()
            self.timer.stop()
            self.statusBar().showMessage(str(error))

    def closeEvent(self, event):
        self.timer.stop()
        self.debug_dialog.close()
        piece_settings = self.piece_settings()
        self.saved_settings["display_state"] = {
            **{name: getattr(self, name) for name in DISPLAY_DEFAULTS},
            "display_elements": piece_settings["display_elements"],
            "blend_percent": piece_settings["blend_percent"],
            "active_color": piece_settings["active_color"],
            "enabled_colors": piece_settings["enabled_colors"],
        }
        super().closeEvent(event)


def main():
    app = preview_dialog.create_application()
    video_file = RECORDING_FILE.parent / PLAY_FROM_RECORDING if PLAY_FROM_RECORDING else RECORDING_FILE
    with preview_dialog.VideoSource(CAMERA_URL, do_record=DO_RECORD, play_from_recording=bool(PLAY_FROM_RECORDING),
                                    recording_file=video_file) as source:
        sender = ros_scene.PieceSender()
        try:
            window = GameWindow(source, sender)
            window.show()
            return app.exec_()
        finally:
            sender.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
