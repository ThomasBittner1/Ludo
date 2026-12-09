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

import yaml_helpers
import board_mapping
import camera_calibration
import joint_offsets
import preview_dialog
import ros_scene
import setup.piece_detection

BOARD_YAML = pathlib.Path(__file__).resolve().parent / "setup" / "board.yaml"
BOARD_DATA = yaml_helpers.load(BOARD_YAML)
GAME_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_game_preview.json"
DISPLAY_DEFAULTS = {
    "mask_enabled": False,
    "show_fields": True,
    "show_arucos": True,
    "show_pieces": True,
    "show_piece_labels": True,
    "show_joint_offsets": True,
    "show_fps": True,
}
OFFSET_MATCH_DISTANCE = 0.01  # metres
ARM_JOINTS = joint_offsets.ARM_JOINTS
OFFSET_MARKER_HALF_SIZE = 4  # Preview pixels, independent of preview scaling.
BOARD_Y_OFFSET = -0.012  # Board is 12 mm farther away in -Y after the 180-degree base turn.
COLORS = False
PLAYER_COLORS = ((210, 139, 22), (64, 68, 215), (21, 173, 224), (91, 150, 36))  # BGR

DO_RECORD = False
PLAY_FROM_RECORDING = False # "early_morning.mp4"  # Or a filename in setup, e.g. "morning_darkness.mp4".
CAMERA_URL = "http://192.168.178.105:8080/mjpeg"  # Board iPhone's MJPEG address.

RECORDING_FILE = pathlib.Path(__file__).resolve().parent / "setup" / "recording.mp4"

BASE_CORNERS = numpy.asarray(BOARD_DATA["robot_coordinates"]["robot_base_corners"], dtype=numpy.float64)
BOARD_HEIGHT = BOARD_DATA["robot_coordinates"]["board_height_mm"] / 1000
FIELD_POSITIONS = numpy.asarray(BOARD_DATA["robot_coordinates"]["field_positions"], dtype=float).copy()
FIELD_POSITIONS[:, 1] += BOARD_Y_OFFSET
PICKUP_HEIGHT = 0.020  # Grasp-frame height above the detected board contact point, metres.
LIFT_HEIGHT = 0.030  # Vertical lift in metres.
TILT_TABLE_HEIGHTS = (BOARD_HEIGHT + PICKUP_HEIGHT,
                     BOARD_HEIGHT + PICKUP_HEIGHT + LIFT_HEIGHT)

# ROS world coordinates in metres: X forward, Y left, Z up.
# Left and right follow the robot's current base orientation.
ARUCOS = {marker["id"]: marker["corners"]
          for marker in BOARD_DATA["robot_coordinates"]["aruco_markers"]}



def load_joint_offsets():
    records = yaml_helpers.load(BOARD_YAML).get("joint_offsets", [])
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
    data = yaml_helpers.load(BOARD_YAML)
    data["joint_offsets"] = records
    yaml_helpers.save(BOARD_YAML, data)


def estimate_pose(matches, camera_matrix, distortion):
    # Each ARUCOS entry follows the detector's corner order (0, 1, 2, 3).
    known = [(ARUCOS[marker_id], corners) for _name, marker_id, corners in matches
             if marker_id in ARUCOS]
    if not known:
        return None
    object_points = numpy.concatenate([numpy.asarray(points, dtype=numpy.float64) for points, _ in known])
    # Express marker coordinates in robot space before solving the pose.
    object_points[:, 1] += BOARD_Y_OFFSET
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
    data = yaml_helpers.load(path)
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


@dataclasses.dataclass(frozen=True)
class PieceView:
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

    def position_at(self, point):
        """Intersect an original-frame pixel with the board plane."""
        return position_on_board(point, self.pose, self.camera_matrix, self.distortion)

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
        point = pixel.reshape(2)
        return point if numpy.isfinite(point).all() else None


def field_color(index):
    if not COLORS:
        return (0, 255, 0)
    if index < 40 and index % 10 == 0:
        return PLAYER_COLORS[index // 10]
    if 40 <= index < 56:
        return PLAYER_COLORS[(index - 40) // 4]
    if 56 <= index < 72:
        return PLAYER_COLORS[(index - 56) // 4]
    return (113, 97, 83)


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
            piece_settings = setup.piece_detection.load_settings(setup.piece_detection.SETTINGS_FILE)
        # Exclude marker polygons before contour and shape checks; the view mask only crops the display.
        if mapping is not None:
            region = numpy.zeros(frame.shape[:2], dtype=numpy.uint8)
            cv2.fillConvexPoly(region, numpy.asarray(mapping[1]).round().astype(numpy.int32), 255)
            for _name, _marker_id, corners in matches:
                points = numpy.asarray(corners).reshape(-1, 2).round().astype(numpy.int32)
                cv2.fillConvexPoly(region, points, 0)
            detection, pieces, contour_count, axis_count = setup.piece_detection.detection_preview(
                frame, piece_settings["colors"], region=region,
                display_elements=piece_settings.get("display_elements"),
                enabled_colors=piece_settings.get("enabled_colors"),
                blend_percents=piece_settings.get("blend_percents"))
            annotated[region != 0] = detection[region != 0]
    if pose is not None:
        board_mapping.draw_pose_overlay(annotated, BASE_CORNERS, pose, camera_matrix, distortion)
    # Keep the camera orientation for both recognition and display.
    preview = annotated
    if show_arucos:
        for _name, marker_id, corners in matches:
            points = numpy.asarray(corners, dtype=numpy.float32).reshape(-1, 2).copy()
            cv2.polylines(preview, [points.round().astype("int32")], True, (0, 255, 0), 2, cv2.LINE_AA)
            center = points.mean(axis=0)
            for corner_id, point in enumerate(points):
                position = tuple(int(round(value)) for value in point)
                cv2.circle(preview, position, 5, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(preview, position, 3, (255, 255, 0), -1, cv2.LINE_AA)
                x = position[0] + 9 if point[0] >= center[0] else position[0] - 21
                y = position[1] + 23 if point[1] >= center[1] else position[1] - 9
                preview_dialog.draw_label(preview, str(corner_id), (x, y))
            preview_dialog.draw_label(preview, f"ID {marker_id}", center)
    rectangle = None
    if field_points is not None:
        field_points.clear()
    if mapping is not None:
        fields, rectangle = mapping
        rectangle = numpy.asarray(rectangle, dtype=numpy.float32).reshape(-1, 2).copy()
        points = numpy.asarray(fields, dtype=numpy.float32).reshape(-1, 2).copy()
        if field_points is not None:
            field_points.extend(points)
        if show_fields:
            for index, point in enumerate(points):
                position = tuple(point.round().astype(int))
                color = field_color(index)
                cv2.circle(preview, position, 4, color, 1, cv2.LINE_AA)
                cv2.putText(preview, str(index), (position[0] + 6, position[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.05, color, 3, cv2.LINE_AA)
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
    title = f"Game | Camera: {frame.shape[1]}x{frame.shape[0]} | {mapping_status}{status}"
    if mask_enabled:
        preview = board_mapping.mask_rectangle(preview, rectangle)
    if piece_views is not None:
        piece_views[:] = [PieceView(color,
                                   numpy.asarray(contour, dtype=numpy.float32).reshape(-1, 2).copy(),
                                   numpy.asarray(center, dtype=numpy.float32).reshape(2).copy(), position)
                         for (color, contour, center), position in zip(pieces, board_positions)]
    projection = BoardProjection(pose, camera_matrix, distortion)
    markers = []
    if show_joint_offsets:
        if offset_mapping is None:
            offset_mapping = joint_offsets.OffsetMap(saved_offsets, FIELD_POSITIONS)
        joint_offsets.draw(preview, offset_mapping, projection.preview_at, BOARD_HEIGHT)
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


def draw_tilt_circle(image, projection, shoulder, radius):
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
    def __init__(self, source, sender, *, calibration_mode=True,
                 settings_path=GAME_PREVIEW_JSON, title="Game"):
        super().__init__(title, settings_path, image=GameImagePreview(), source=source)
        self.observation_sequence = 0
        self.observation_received_timestamp = None
        self.calibration_mode = calibration_mode
        self.window_title = title
        self.calibration = camera_calibration.CameraModel()
        self.sender = sender
        tilt_error = self.sender.request_tilt_ranges(TILT_TABLE_HEIGHTS)
        self.detectors = load_detectors()
        self.mapper = board_mapping.BoardMapping(BOARD_YAML)
        self.set_saved_offsets(load_joint_offsets())
        self.camera_model = None
        self.camera_size = None
        self.last_four_marker_pose = None
        self.last_four_marker_mapping = None
        self.tracking_status = "Pose: waiting | Board: waiting"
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
        piece_settings = setup.piece_detection.default_settings()
        piece_message = "Using default piece settings."
        if setup.piece_detection.SETTINGS_FILE.exists():
            try:
                piece_settings = setup.piece_detection.load_settings(setup.piece_detection.SETTINGS_FILE)
                piece_message = "Loaded saved piece settings."
            except (OSError, ValueError) as error:
                piece_message = f"Could not load piece settings; using defaults: {error}"
        self._piece_settings = {**piece_settings,
                                **setup.piece_detection.normalize_display_settings(display_state)}
        if self.calibration_mode:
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
                sender, tilt_degrees_for_position=self.automatic_tilt_degrees,
                is_menu_open=lambda: self.menu_open, compact=True, parent=self.offset_window)
            self.offset_controls.message.connect(self.statusBar().showMessage)
            self.offset_controls.save_button.clicked.connect(self.save_offsets)
            offset_layout = QtWidgets.QVBoxLayout(self.offset_window)
            offset_layout.addWidget(self.offset_controls)
        self.create_menus()
        self.statusBar().showMessage(tilt_error or ("Ready." if self.calibration_mode else piece_message))
        self.pause_changed.connect(self.on_pause_changed)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        self.update_menu_state()

    def create_menus(self):
        self.create_file_menu()
        if self.calibration_mode:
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

        self.create_view_menu((("Mask", "mask_enabled", "M"),
                               ("Fields", "show_fields", "F"),
                               ("ArUco markers", "show_arucos", "A"),
                               ("Pieces", "show_pieces", "P"),
                               ("Piece labels", "show_piece_labels", None),
                               ("Joint offset markers", "show_joint_offsets", "B"),
                               ("FPS", "show_fps", None)))
        if self.calibration_mode:
            windows_menu = self.menuBar().addMenu("&Windows")
            self.window_actions = {}
            for label, dialog in (("Piece calibration", self.piece_calibration_window),
                                   ("Joint offsets", self.offset_window)):
                action = windows_menu.addAction(label)
                action.triggered.connect(lambda _checked=False, dialog=dialog, action=action:
                                         self.show_window(dialog, action))
                dialog.finished.connect(lambda _result, action=action: action.setEnabled(True))
                self.window_actions[label] = action

    def set_display_option(self, attribute, enabled):
        setattr(self, attribute, enabled)
        self.preview_dirty = True

    def invalidate_pieces(self):
        self.preview_dirty = True

    def piece_ids(self):
        """Number each color by its nearest field until the game assigns model slots."""
        fields = numpy.asarray(self.image.field_points, dtype=float).reshape(-1, 2)

        def field_order(piece):
            if len(fields):
                return int(numpy.argmin(numpy.linalg.norm(fields - piece.center, axis=1)))
            return tuple(float(value) for value in piece.center)

        identifiers = {}
        for color in setup.piece_detection.COLORS:
            pieces = sorted((piece for piece in self.image.pieces if piece.color == color), key=field_order)
            identifiers.update({id(piece): index + 1 for index, piece in enumerate(pieces)})
        return identifiers

    def piece_name(self, piece):
        identifier = self.piece_ids().get(id(piece))
        return f"{piece.color.capitalize()} #{identifier}" if identifier is not None else f"{piece.color.capitalize()} piece"

    def draw_model(self, frame):
        if not self.show_pieces or not self.show_piece_labels or not self.image.pieces:
            return frame
        preview = frame.copy()
        identifiers = self.piece_ids()
        for piece in self.image.pieces:
            identifier = identifiers.get(id(piece))
            if identifier is not None:
                preview_dialog.draw_label(preview, f"{piece.color.capitalize()} #{identifier}", piece.center + [12, -12])
        return preview

    def piece_snapshot(self, selected, pickup_tilt_degrees, *, pieces=None):
        """Use the supplied or displayed detections, with the selected object first."""
        pieces = self.image.pieces if pieces is None else pieces
        if not any(piece is selected for piece in pieces):
            raise ValueError("The selected piece is no longer in the displayed frame.")
        ordered = [selected] + [piece for piece in pieces if piece is not selected]
        snapshot = []
        for piece in ordered:
            if piece.board_position is None:
                continue
            position = numpy.asarray(piece.board_position, dtype=float)
            if position.shape != (3,) or not numpy.isfinite(position).all():
                raise ValueError("Detected pieces need finite world positions.")
            target = position.copy()
            target[2] += PICKUP_HEIGHT
            piece_tilt_degrees = (
                pickup_tilt_degrees if piece is selected else
                self.sender.automatic_tilt_degrees(target, TILT_TABLE_HEIGHTS[0]))
            offsets = numpy.round(joint_offsets.interpolate(target, self.offset_mapping), 3)
            snapshot.append((piece, offsets, piece_tilt_degrees))
        if not snapshot or snapshot[0][0] is not selected:
            raise ValueError("The selected piece needs a valid world position.")
        return snapshot

    def piece_settings(self):
        if not self.calibration_mode:
            return self._piece_settings
        settings = self.piece_controls.settings()
        settings.update(self.piece_controls.display_settings())
        return settings

    def save_piece_settings(self):
        try:
            setup.piece_detection.save_settings(setup.piece_detection.SETTINGS_FILE, self.piece_controls.settings())
        except (OSError, ValueError) as error:
            self.piece_controls.status.setText(f"Could not save piece settings: {error}")
        else:
            self.piece_controls.status.setText("Saved color and algorithm settings for all four colors.")

    def reload_piece_settings(self):
        try:
            settings = setup.piece_detection.load_settings(setup.piece_detection.SETTINGS_FILE)
        except (OSError, ValueError) as error:
            self.piece_controls.status.setText(f"Could not reload piece settings: {error}")
        else:
            self.piece_controls.apply_settings(settings)
            self.piece_controls.status.setText("Reloaded color and algorithm settings for all four colors.")

    def show_window(self, dialog, action):
        action.setEnabled(False)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def update_menu_state(self):
        if self.calibration_mode:
            self.pause_action.setChecked(self.paused)

    def on_frame_stepped(self):
        # Recalculate camera geometry for the selected frame after seeking.
        self.last_four_marker_pose = None
        self.last_four_marker_mapping = None
        self.preview_dirty = True
        self.tick()

    def on_pause_changed(self, _paused):
        self.last_frame_time = time.perf_counter()
        self.preview_dirty = True
        self.update_menu_state()

    def automatic_tilt_degrees(self, position):
        try:
            return self.sender.automatic_tilt_degrees(position, TILT_TABLE_HEIGHTS[0])
        except ValueError as error:
            self.statusBar().showMessage(f"Cannot move robot: {error}.")
            return None

    def set_saved_offsets(self, records, *, persist=False):
        mapping = joint_offsets.OffsetMap(records, FIELD_POSITIONS)
        if persist:
            write_joint_offsets(records)
        self.offset_mapping = mapping
        self.saved_offsets = records
        self.preview_dirty = True

    def move_robot_to(self, position, *, piece=None):
        gripper_tilt_degrees = self.automatic_tilt_degrees(position)
        if gripper_tilt_degrees is None:
            return
        target = numpy.asarray(position, dtype=float).copy()
        target[2] += PICKUP_HEIGHT
        lifted = target.copy()
        lifted[2] += LIFT_HEIGHT
        try:
            lifted_tilt_degrees = self.sender.automatic_tilt_degrees(lifted, TILT_TABLE_HEIGHTS[1])
            pieces = self.piece_snapshot(piece, gripper_tilt_degrees) if piece is not None else ()
        except ValueError as error:
            self.statusBar().showMessage(f"Cannot move robot: {error}.")
            return
        # Match the three decimals displayed by the degree controls.
        offsets = numpy.round(joint_offsets.interpolate(target, self.offset_mapping), 3)
        previous = self.sender.pending
        message = self.sender.plan(target, lifted, pickup_tilt_degrees=gripper_tilt_degrees,
                                   lifted_tilt_degrees=lifted_tilt_degrees, joint_offsets=offsets,
                                   move_to_pickup_only=True,
                                   pieces=pieces, grasp_height=PICKUP_HEIGHT)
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

    def piece_move_parameters(self, piece, *, field_id, pieces=None):
        """Build a complete piece-plan request without starting a robot request."""
        if piece.board_position is None:
            raise ValueError("Piece position unavailable. Keep the ArUco markers visible.")
        pickup = numpy.asarray(piece.board_position, dtype=float).copy()
        if pickup.shape != (3,) or not numpy.isfinite(pickup).all():
            raise ValueError("Cannot move piece: expected three finite world coordinates.")
        pickup[2] += PICKUP_HEIGHT
        lifted = pickup.copy()
        lifted[2] += LIFT_HEIGHT
        try:
            destination = FIELD_POSITIONS[field_id].copy()
            destination[2] += PICKUP_HEIGHT
            lifted_destination = destination.copy()
            lifted_destination[2] += LIFT_HEIGHT
            pickup_tilt_degrees = self.sender.common_tilt_degrees(
                [(pickup, TILT_TABLE_HEIGHTS[0]), (destination, TILT_TABLE_HEIGHTS[0])])
            lifted_tilt_degrees = self.sender.common_tilt_degrees(
                [(lifted, TILT_TABLE_HEIGHTS[1]), (lifted_destination, TILT_TABLE_HEIGHTS[1])])
            destination_offsets = numpy.round(joint_offsets.interpolate(destination, self.offset_mapping), 3)
            snapshot = self.piece_snapshot(piece, pickup_tilt_degrees, pieces=pieces)
            offsets = numpy.round(joint_offsets.interpolate(pickup, self.offset_mapping), 3)
        except ValueError as error:
            raise ValueError(f"Cannot move piece: {error}.") from error
        return {
            "pickup_position": pickup,
            "lifted_position": lifted,
            "pickup_tilt_degrees": pickup_tilt_degrees,
            "lifted_tilt_degrees": lifted_tilt_degrees,
            "joint_offsets": offsets,
            "pieces": snapshot,
            "grasp_height": PICKUP_HEIGHT,
            "destination_position": destination,
            "lifted_destination_position": lifted_destination,
            "destination_tilt_degrees": pickup_tilt_degrees,
            "lifted_destination_tilt_degrees": lifted_tilt_degrees,
            "destination_joint_offsets": destination_offsets,
            "description": f"Move {self.piece_name(piece)} to field {field_id}",
        }

    def move_piece(self, piece, *, field_id):
        try:
            parameters = self.piece_move_parameters(piece, field_id=field_id)
        except ValueError as error:
            self.statusBar().showMessage(f"Move {self.piece_name(piece)} to field {field_id}: {error}")
            return False
        previous = self.sender.pending
        message = self.sender.plan(**parameters)
        self.statusBar().showMessage(message)
        if self.calibration_mode:
            self.offset_controls.update_offsets()
        return self.sender.pending is not None and self.sender.pending is not previous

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
            moves = {}

            def add_move_action(label, callback, enabled):
                action = menu.addAction(label)
                action.setEnabled(enabled)
                moves[action] = callback

            marker = self.image.marker_at(image_position)
            delete = menu.addAction("delete marker") if marker is not None else None
            if delete is not None:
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
            else:
                x, y, z = target * 1000.0
                add_move_action(f"Move robot to X={x:.1f} Y={y:.1f} Z={z:.1f} mm",
                                lambda: self.move_robot_to(target), True)
            range_position = piece.board_position if piece is not None else target
            distance = self.sender.robot_distance(range_position)
            distance_text = "unavailable" if distance is None else f"{distance * 1000:.1f} mm"
            menu.addAction(f"Distance to robot: {distance_text}").setEnabled(False)
            for label, height in zip(("board", "lifted"), TILT_TABLE_HEIGHTS):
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

    def tick(self):
        try:
            previous_ranges = self.sender.tilt_ranges
            message = self.sender.process_ros_events()
            if self.sender.tilt_ranges is not previous_ranges:
                self.preview_dirty = True
            if message:
                self.statusBar().showMessage(message)
            if self.calibration_mode:
                self.offset_controls.update_offsets()
            if self.menu_open:
                return
            if not self.paused:
                sample = self.source.latest(after_sequence=self.sequence)
                if sample is not None:
                    self.sequence, self.frame = sample.sequence, sample.image
                    self.frame_received_timestamp = sample.received_timestamp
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
            if self.calibration_mode:
                radius = self.sender.zero_tilt_distances.get(TILT_TABLE_HEIGHTS[0])
                if radius is not None:
                    draw_tilt_circle(preview, projection, self.sender.tilt_ranges.shoulder, radius)
            if self.show_fps:
                preview_dialog.draw_label(preview, f"FPS: {0.0 if self.paused else self.fps:.1f}", (10, 30))
            self.image.set_targets(views, projection, markers, fields)
            self.show_frame(preview)
            self.observation_sequence = self.sequence
            self.observation_received_timestamp = self.frame_received_timestamp
            self.setWindowTitle(f"{self.window_title}{title.removeprefix('Game')} | {self.tracking_status}")
            self.preview_dirty = False
            self.update_menu_state()
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            print(error, file=sys.stderr)
            self.timer.stop()
            self.statusBar().showMessage(str(error))

    def closeEvent(self, event):
        self.timer.stop()
        if self.calibration_mode:
            self.piece_calibration_window.close()
            self.offset_window.close()
        piece_settings = self.piece_settings()
        self.saved_settings["display_state"] = {
            **{name: getattr(self, name) for name in DISPLAY_DEFAULTS},
            "display_elements": piece_settings["display_elements"],
            "blend_percents": piece_settings["blend_percents"],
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
