"""Shared board geometry, observed-piece types, and camera coordinate helpers."""

import dataclasses
import pathlib

import cv2
import numpy

import camera_mapping
import joint_offsets
import yaml_helpers


BOARD_YAML = pathlib.Path(__file__).resolve().parent / "setup" / "board.yaml"
BOARD_DATA = yaml_helpers.load(BOARD_YAML)
ARM_JOINTS = joint_offsets.ARM_JOINTS
OFFSET_MARKER_HALF_SIZE = 4  # Preview pixels, independent of preview scaling.
BOARD_Y_OFFSET = -0.012  # Board is 12 mm farther away in -Y after the 180-degree base turn.
COLORS = False
PLAYER_COLORS = ((210, 139, 22), (64, 68, 215), (21, 173, 224), (91, 150, 36))  # BGR
BASE_CORNERS = numpy.asarray(BOARD_DATA["robot_coordinates"]["robot_base_corners"], dtype=numpy.float64)
BOARD_HEIGHT = BOARD_DATA["robot_coordinates"]["board_height_mm"] / 1000
FIELD_POSITIONS = numpy.asarray(BOARD_DATA["robot_coordinates"]["field_positions"], dtype=float).copy()
FIELD_POSITIONS[:, 1] += BOARD_Y_OFFSET
PICKUP_HEIGHT = 0.020  # Grasp-frame height above the detected board contact point, metres.
LIFT_HEIGHT = 0.030  # Vertical lift in metres.
TILT_TABLE_HEIGHTS = (BOARD_HEIGHT + PICKUP_HEIGHT,
                     BOARD_HEIGHT + PICKUP_HEIGHT + LIFT_HEIGHT)

# ROS world coordinates in metres: X forward, Y left, Z up.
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
    return camera_mapping.position_on_plane(center, pose, camera_matrix, distortion, BOARD_HEIGHT)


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
