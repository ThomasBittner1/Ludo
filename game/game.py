"""Show saved ArUco markers, the robot origin axes, and the base outline."""

import dataclasses
import json
import os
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
import detect_pieces
import debug_dialog
import iphone_camera
import map_offset
import ros_scene

BOARD_YAML = pathlib.Path(__file__).resolve().parent / "setup" / "board.yaml"
BOARD_DATA = board_config.load(BOARD_YAML)
CALIBRATION_JSON = None # pathlib.Path(__file__).resolve().parent / "setup" / "camera.json"
JOINT_OFFSETS_JSON = pathlib.Path(__file__).resolve().parent / "setup" / "joint_offsets.json"
GAME_JSON = pathlib.Path(__file__).resolve().parent / "_game.json"
OFFSET_MATCH_DISTANCE = 0.01  # metres
ARM_JOINTS = map_offset.ARM_JOINTS
OFFSET_MARKER_HALF_SIZE = 4  # Preview pixels, independent of preview scaling.
WINDOW_NAME = "Game - saved ArUco markers"
AXIS_LENGTH = 0.05  # metres, like the coordinates in ARUCOS
BOARD_X_OFFSET = 0.012  # Board is this much farther from the robot in +X, metres.

DO_RECORD = False
PLAY_FROM_RECORDING = False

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
    records = json.loads(JOINT_OFFSETS_JSON.read_text()) if JOINT_OFFSETS_JSON.exists() else []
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
    temporary = JOINT_OFFSETS_JSON.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    temporary.replace(JOINT_OFFSETS_JSON)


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
    if pose is None:
        return None
    rotation, translation, _error = pose
    rotation_matrix, _ = cv2.Rodrigues(rotation)
    pixel = numpy.asarray(center, dtype=numpy.float64).reshape(1, 1, 2)
    normalized = cv2.undistortPoints(pixel, camera_matrix, distortion).reshape(2)
    camera_origin = -rotation_matrix.T @ numpy.asarray(translation).reshape(3)
    direction = rotation_matrix.T @ numpy.array([*normalized, 1.0])
    if not numpy.isfinite(direction).all() or abs(direction[2]) < 1e-9:
        return None
    distance = (BOARD_HEIGHT - camera_origin[2]) / direction[2]
    if not numpy.isfinite(distance) or distance <= 0:
        return None
    position = camera_origin + distance * direction
    if not numpy.isfinite(position).all():
        return None
    position[2] = BOARD_HEIGHT
    return position


def draw_pose_overlay(image, pose, camera_matrix, distortion):
    rotation, translation, _error = pose
    rectangle = BASE_CORNERS
    # Skip the overlay if the base or any axis endpoint is behind the camera.
    axes = numpy.array([(0, 0, 0), (AXIS_LENGTH, 0, 0), (0, AXIS_LENGTH, 0),
                     (0, 0, AXIS_LENGTH)], dtype=numpy.float64)
    rotation_matrix, _ = cv2.Rodrigues(rotation)
    if numpy.any((numpy.vstack((rectangle, axes)) @ rotation_matrix.T + translation.reshape(1, 3))[:, 2] <= 0):
        return
    points, _ = cv2.projectPoints(rectangle, rotation, translation, camera_matrix, distortion)
    cv2.polylines(image, [points.reshape(4, 2).round().astype(numpy.int32)],
                  True, (0, 255, 0), 3, cv2.LINE_AA)
    cv2.drawFrameAxes(image, camera_matrix, distortion, rotation, translation, AXIS_LENGTH, 3)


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


def make_preview(frame, matches, mapper, camera_matrix, distortion, approximate=False,
                 *, pose, mapping, mask_enabled=False, show_fields=True, show_arucos=True,
                 show_pieces=True, piece_views=None, saved_offsets=(), offset_markers=None, offset_mapping=None,
                 field_points=None):
    pieces = (detect_pieces.detect_pieces(frame, mapping[1] if mapping is not None else None, ['blue'])
              if show_pieces else [])
    annotated = frame.copy()
    if pose is not None:
        draw_pose_overlay(annotated, pose, camera_matrix, distortion)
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
    for index, piece in enumerate(pieces):
        contour = preview_points(piece.contour, frame, preview).round().astype(numpy.int32)
        cv2.polylines(preview, [contour], True, (0, 255, 0), 1, cv2.LINE_AA)
        center = preview_points([piece.center], frame, preview)[0].round().astype(int)
        position = tuple(center)
        cv2.circle(preview, position, 6, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(preview, position, 4, (255, 255, 255), -1, cv2.LINE_AA)
        board_position = position_on_board(piece.center, pose, camera_matrix, distortion)
        board_positions.append(board_position)
    status = f" | {len(pieces)} pieces" if show_pieces else ""
    if show_arucos:
        pose_status = "Pose: unavailable" if pose is None else f"Pose RMS: {pose[2]:.1f} px"
        status += f" | {len(matches)} markers | {pose_status}"
    if approximate:
        status += " | Approximate camera"
    else:
        status += " | Calibrated camera"
    mapping_status = "Board mapped" if mapping is not None else "Board mapping unavailable"
    title = (f"Game | Camera: {frame.shape[1]}x{frame.shape[0]} | {mapping_status}{status}"
             f" | M: mask {'on' if mask_enabled else 'off'}"
             f" | F: fields {'on' if show_fields else 'off'}"
             f" | A: ArUco {'on' if show_arucos else 'off'}"
             f" | P: pieces {'on' if show_pieces else 'off'}"
             f" | Q: quit")
    if mask_enabled:
        preview = board_mapping.mask_rectangle(preview, rectangle)
    if piece_views is not None:
        piece_views[:] = [PieceView(index, piece.color,
                                   preview_points(piece.contour, frame, preview),
                                   preview_points([piece.center], frame, preview)[0], position)
                         for index, (piece, position) in enumerate(zip(pieces, board_positions))]
    projection = BoardProjection(pose, camera_matrix, distortion, frame.shape[1::-1], preview.shape[1::-1])
    if offset_mapping is None:
        offset_mapping = map_offset.OffsetMap(saved_offsets, FIELD_POSITIONS)
    map_offset.draw(preview, offset_mapping, projection.preview_at, BOARD_HEIGHT)
    markers = []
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


def create_application():
    # OpenCV wheels can select an incompatible Qt plugin; use PyQt's own plugin.
    plugin_path = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath)
    try:
        return QtWidgets.QApplication([])
    finally:
        if plugin_path is None:
            os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        else:
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = plugin_path


class ImagePreview(QtWidgets.QLabel):
    context_menu = QtCore.pyqtSignal(object, object, object)

    def __init__(self):
        super().__init__()
        self.pieces = []
        self.offset_markers = []
        self.field_points = []
        self.projection = None
        self.display_scale = (1.0, 1.0)
        self.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.setStyleSheet("background: black;")

    def show_frame(self, frame, pieces, projection, offset_markers=(), image_scale=1.0, field_points=()):
        original_height, original_width = frame.shape[:2]
        if image_scale != 1.0:
            size = (max(1, round(original_width * image_scale)),
                    max(1, round(original_height * image_scale)))
            frame = cv2.resize(frame, size, interpolation=(
                cv2.INTER_AREA if image_scale < 1 else cv2.INTER_LINEAR))
        height, width = frame.shape[:2]
        self.display_scale = (width / original_width, height / original_height)
        image = QtGui.QImage(frame.data, width, height, frame.strides[0], QtGui.QImage.Format_BGR888)
        self.setPixmap(QtGui.QPixmap.fromImage(image.copy()))
        self.resize(width, height)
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


class GameWindow(QtWidgets.QMainWindow):
    def __init__(self, source, sender):
        super().__init__()
        self.source = source
        self.writer = None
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
        self.startup_deadline = time.monotonic() + iphone_camera.STARTUP_TIMEOUT
        self.mask_enabled = False
        self.show_fields = self.show_arucos = self.show_pieces = True
        self.paused = False
        self.menu_open = False
        self.last_move_position = None
        self.preview_dirty = False
        self.last_frame_time = time.perf_counter()
        self.fps = 0.0
        self.image_scale = 1.0
        self.saved_scroll = [0, 0]
        window_size = [1600, 1000]
        try:
            settings = json.loads(GAME_JSON.read_text()) if GAME_JSON.exists() else {}
            image_scale = float(settings.get("image_scale", 1.0))
            scroll_position = [max(0, int(value)) for value in settings.get("scroll_position", [0, 0])]
            saved_size = [int(value) for value in settings.get("window_size", window_size)]
            if not numpy.isfinite(image_scale) or not 0.1 <= image_scale <= 4.0 or len(scroll_position) != 2:
                raise ValueError("Invalid image size or scroll position")
            if len(saved_size) != 2 or min(saved_size) <= 0:
                raise ValueError("Invalid window size")
            self.image_scale = image_scale
            self.saved_scroll = scroll_position
            window_size = saved_size
        except (OSError, ValueError, TypeError, AttributeError, OverflowError) as error:
            print(f"Cannot load {GAME_JSON}: {error}", file=sys.stderr)
        self.image = ImagePreview()
        self.image.context_menu.connect(self.show_context_menu)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidget(self.image)
        self.legend = QtWidgets.QLabel()
        self.legend.setMargin(8)
        controls = QtWidgets.QLabel("Space: pause/resume | M: mask | F: fields | "
                                   "A: ArUco | P: pieces | Ctrl+ / Ctrl-: zoom | "
                                   "Right-click: Send / Move piece to same place / Move piece to field / Move robot / delete marker | "
                                   "Q / Esc: quit")
        controls.setWordWrap(True)
        controls.setMargin(8)
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        offsets = QtWidgets.QHBoxLayout()
        self.move_position_label = QtWidgets.QLabel("Last move to position: —")
        offsets.addWidget(self.move_position_label, 1)
        self.offset_timer = QtCore.QTimer(self)
        self.offset_timer.setSingleShot(True)
        self.offset_timer.setInterval(350)
        self.offset_timer.timeout.connect(self.apply_offsets)
        self.offset_edits = []
        for joint in ARM_JOINTS:
            offsets.addWidget(QtWidgets.QLabel(f"{joint} offset (°)"))
            edit = QtWidgets.QLineEdit("0")
            edit.setObjectName(f"offset_{joint}")
            edit.setMaximumWidth(90)
            validator = QtGui.QDoubleValidator(edit)
            validator.setDecimals(3)
            validator.setNotation(QtGui.QDoubleValidator.StandardNotation)
            validator.setLocale(QtCore.QLocale.c())
            edit.setValidator(validator)
            edit.setEnabled(False)
            edit.textChanged.connect(lambda _text: self.offset_timer.start())
            offsets.addWidget(edit)
            self.offset_edits.append(edit)
        self.save_offsets_button = QtWidgets.QPushButton("save offsets")
        self.save_offsets_button.setEnabled(False)
        self.save_offsets_button.clicked.connect(self.save_offsets)
        offsets.addWidget(self.save_offsets_button)
        layout.addLayout(offsets)
        layout.addWidget(self.legend)
        layout.addWidget(controls)
        gripper_controls = QtWidgets.QHBoxLayout()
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
        layout.addWidget(self.scroll)
        self.setCentralWidget(content)
        self.resize(*window_size)
        self.setWindowTitle("Game")
        self.statusBar().showMessage(sender.error or "Right-click to Send a piece or move the robot to a piece or position.")
        self.shortcuts = []
        for key in ("Space", "M", "F", "A", "P", "Q", "Esc"):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(lambda key=key: self.handle_key(key))
            self.shortcuts.append(shortcut)
        for key, factor in (("Ctrl++", 1.1), ("Ctrl+=", 1.1), ("Ctrl+-", 1 / 1.1)):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.activated.connect(lambda factor=factor: self.zoom_image(factor))
            self.shortcuts.append(shortcut)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        self.update_legend()

    def zoom_image(self, factor):
        self.image_scale = min(4.0, max(0.1, self.image_scale * factor))
        self.preview_dirty = True

    def restore_scroll(self):
        if self.saved_scroll is not None:
            self.scroll.horizontalScrollBar().setValue(self.saved_scroll[0])
            self.scroll.verticalScrollBar().setValue(self.saved_scroll[1])
            self.saved_scroll = None

    def run_attempt_again(self, record):
        message = self.sender.run_again(record)
        self.statusBar().showMessage(message)
        self.debug_dialog.status_label.setText(message)
        self.update_offsets()

    def show_attempts(self):
        self.debug_dialog.show()
        self.debug_dialog.raise_()
        self.debug_dialog.activateWindow()

    def update_legend(self):
        self.legend.setText(
            f"{'PAUSED' if self.paused else 'LIVE'} | FPS: {self.fps:.1f} | "
            f"{self.tracking_status} | "
            f"Mask: {'on' if self.mask_enabled else 'off'} | Fields: {'on' if self.show_fields else 'off'} | "
            f"ArUco: {'on' if self.show_arucos else 'off'} | Pieces: {'on' if self.show_pieces else 'off'}")

    def handle_key(self, key):
        if key in ("Q", "Esc"):
            self.close()
            return
        if key == "Space":
            self.paused = not self.paused
            self.last_frame_time = time.perf_counter()
        else:
            attribute = {"M": "mask_enabled", "F": "show_fields",
                         "A": "show_arucos", "P": "show_pieces"}.get(key)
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

    def joint_offsets(self):
        if self.last_move_position is None or not all(edit.hasAcceptableInput() for edit in self.offset_edits):
            return None
        try:
            values = numpy.array([float(edit.text()) for edit in self.offset_edits])
        except ValueError:
            return None
        return values if numpy.isfinite(values).all() else None

    def update_offsets(self):
        if self.last_move_position is not self.sender.last_move_position:
            self.last_move_position = self.sender.last_move_position
            self.offset_timer.stop()
            values = self.sender.joint_offsets
            for index, edit in enumerate(self.offset_edits):
                edit.blockSignals(True)
                edit.setText("0" if values is None else f"{values[index]:.3f}")
                edit.blockSignals(False)
                edit.setEnabled(self.last_move_position is not None)
            text = "Last move to position: —"
            if self.last_move_position is not None:
                x, y, z = self.last_move_position * 1000.0
                text = f"Last move to position (mm): X={x:.2f} Y={y:.2f} Z={z:.2f}"
            self.move_position_label.setText(text)
        offsets = self.joint_offsets()
        confirmed = self.sender.joint_offsets
        self.save_offsets_button.setEnabled(
            self.sender.pending is None and not self.offset_timer.isActive()
            and offsets is not None and confirmed is not None
            and numpy.allclose(offsets, confirmed, rtol=0, atol=1e-9))

    def apply_offsets(self):
        offsets = self.joint_offsets()
        if offsets is None or self.last_move_position is not self.sender.last_move_position:
            return
        if self.sender.pending is not None or self.menu_open:
            self.offset_timer.start()
            return
        if self.sender.joint_offsets is not None and numpy.allclose(
                offsets, self.sender.joint_offsets, rtol=0, atol=1e-9):
            return
        bend = self.automatic_bend(self.last_move_position)
        if bend is None:
            return
        self.statusBar().showMessage(self.sender.adjust(self.last_move_position, bend=bend, joint_offsets=offsets))
        self.update_offsets()

    def set_saved_offsets(self, records, *, persist=False):
        mapping = map_offset.OffsetMap(records, FIELD_POSITIONS)
        if persist:
            write_joint_offsets(records)
        self.offset_mapping = mapping
        self.saved_offsets = records
        self.preview_dirty = True

    def move_robot_to(self, position):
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
                                   joint_offsets=offsets, just_move_to=True)
        self.statusBar().showMessage(message)
        if self.sender.pending is not previous:
            self.update_offsets()
            for edit, value in zip(self.offset_edits, offsets):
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
                                   lifted_bend=lifted_bend, joint_offsets=offsets, **destination_args)
        self.statusBar().showMessage(message)
        self.update_offsets()

    def save_offsets(self):
        self.update_offsets()
        if not self.save_offsets_button.isEnabled():
            self.statusBar().showMessage("Wait for the requested offset position to be reached before saving.")
            return
        measured = self.last_move_position[:2].copy()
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
            self.statusBar().showMessage(f"Saved offsets for field {field_id} to {JOINT_OFFSETS_JSON.name}.")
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
                self.move_robot_to(piece.board_position)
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
            self.update_offsets()
            if self.menu_open:
                return
            if not self.paused:
                if PLAY_FROM_RECORDING:
                    success, frame = self.source.read()
                    if not success:
                        self.source.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        success, frame = self.source.read()
                    if not success:
                        raise RuntimeError(f"Cannot read recording: {RECORDING_FILE}")
                    sample = iphone_camera.CameraFrame(frame, self.sequence + 1, 0, 0)
                else:
                    sample = self.source.latest(after_sequence=self.sequence)
                if sample is not None:
                    self.sequence, self.frame = sample.sequence, sample.image
                    if DO_RECORD:
                        if self.writer is None:
                            self.writer = cv2.VideoWriter(str(RECORDING_FILE), cv2.VideoWriter_fourcc(*"mp4v"),
                                                          30, self.frame.shape[1::-1])
                            if not self.writer.isOpened():
                                raise RuntimeError(f"Cannot write recording: {RECORDING_FILE}")
                        self.writer.write(self.frame)
                    now = time.perf_counter()
                    instant = 1.0 / max(now - self.last_frame_time, 1e-9)
                    self.fps = instant if not self.fps else 0.9 * self.fps + 0.1 * instant
                    self.last_frame_time = now
                    self.preview_dirty = True
                else:
                    error = self.source.stats()["last_error"]
                    if error == "HTTP 401":
                        raise RuntimeError("HTTP 401: check credentials in iphone_camera.py")
                    if self.frame is None and time.monotonic() >= self.startup_deadline:
                        raise RuntimeError(f"No GuardianEyeWebCamera frame: {error or 'stream stalled'}")
            if self.frame is None or not self.preview_dirty:
                return
            size = (self.frame.shape[1], self.frame.shape[0])
            if self.camera_size != size:
                self.last_four_marker_pose = None
                self.last_four_marker_mapping = None
                if CALIBRATION_JSON is None:
                    width, height = size
                    focal_length = float(max(size))
                    matrix = numpy.array([[focal_length, 0, (width - 1) / 2],
                                          [0, focal_length, (height - 1) / 2],
                                          [0, 0, 1]], dtype=numpy.float64)
                    self.camera_model = matrix, numpy.zeros(5), True
                else:
                    # Calibration must match the raw frame's resolution and orientation.
                    calibration = json.loads(CALIBRATION_JSON.read_text(encoding="utf-8"))
                    self.camera_model = (
                        numpy.asarray(calibration["camera_matrix"], dtype=numpy.float64),
                        numpy.asarray(calibration["distortion_coefficients"], dtype=numpy.float64).ravel(),
                        False)
                self.camera_size = size
                print(f"{'Approximate' if self.camera_model[2] else 'Calibrated'} camera for {size[0]}x{size[1]} frames.")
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
                pose = estimate_pose(matches, *self.camera_model[:2])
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
                self.frame, matches, self.mapper, *self.camera_model, pose=pose, mapping=mapping,
                mask_enabled=self.mask_enabled, show_fields=self.show_fields,
                show_arucos=self.show_arucos, show_pieces=self.show_pieces,
                piece_views=views, saved_offsets=self.saved_offsets, offset_markers=markers,
                offset_mapping=self.offset_mapping, field_points=fields)
            radius = self.sender.zero_bend_distances.get(BEND_TABLE_HEIGHTS[0])
            if radius is not None:
                draw_bend_circle(preview, projection, self.sender.bend_ranges.shoulder, radius)
            self.image.show_frame(preview, views, projection, markers, self.image_scale, fields)
            if self.saved_scroll is not None:
                QtCore.QTimer.singleShot(0, self.restore_scroll)
            self.setWindowTitle(title + (" | PAUSED" if self.paused else ""))
            self.preview_dirty = False
            self.update_legend()
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            print(error, file=sys.stderr)
            self.timer.stop()
            self.statusBar().showMessage(str(error))

    def closeEvent(self, event):
        self.timer.stop()
        self.debug_dialog.close()
        settings = {"image_scale": self.image_scale,
                    "window_size": [self.width(), self.height()],
                    "scroll_position": self.saved_scroll if self.saved_scroll is not None else [
                        self.scroll.horizontalScrollBar().value(), self.scroll.verticalScrollBar().value()]}
        try:
            temporary = GAME_JSON.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(settings, indent=2) + "\n")
            temporary.replace(GAME_JSON)
        except OSError as error:
            print(f"Cannot save {GAME_JSON}: {error}", file=sys.stderr)
        super().closeEvent(event)


def main():
    if DO_RECORD and PLAY_FROM_RECORDING:
        raise ValueError("DO_RECORD and PLAY_FROM_RECORDING cannot both be True.")
    app = create_application()
    source = cv2.VideoCapture(str(RECORDING_FILE)) if PLAY_FROM_RECORDING else iphone_camera.IPhoneCamera()
    sender = ros_scene.PieceSender()
    window = None
    try:
        if not PLAY_FROM_RECORDING:
            source.start()
        window = GameWindow(source, sender)
        window.show()
        return app.exec_()
    finally:
        if window is not None and window.writer is not None:
            window.writer.release()
        source.release()
        sender.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
