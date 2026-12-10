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
        joint_offsets_degrees = numpy.asarray([record["joint_offsets_deg"][joint] for joint in ARM_JOINTS], dtype=float)
        if joint_offsets_degrees.shape != (4,) or not numpy.isfinite(joint_offsets_degrees).all():
            raise ValueError("Each record needs four finite joint offsets in degrees.")
    return records


def estimate_pose(matches, camera_matrix, distortion):
    # Each ARUCOS entry follows the detector's corner order (0, 1, 2, 3).
    matched_marker_pairs = [(ARUCOS[marker_id], corners) for _name, marker_id, corners in matches
             if marker_id in ARUCOS]
    if matched_marker_pairs:
        marker_world_points_m = numpy.concatenate([numpy.asarray(points, dtype=numpy.float64) for points, _ in matched_marker_pairs])
        # Express marker coordinates in robot space before solving the pose.
        marker_world_points_m[:, 1] += BOARD_Y_OFFSET
        marker_image_points_px = numpy.concatenate([corners.reshape(4, 2) for _, corners in matched_marker_pairs]).astype(numpy.float64)
        try:
            success, rotation_vector, translation_vector_m = cv2.solvePnP(
                marker_world_points_m, marker_image_points_px, camera_matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            return None
        else:  # Pose solving completed without an OpenCV exception.
            if success and numpy.isfinite(rotation_vector).all() and numpy.isfinite(translation_vector_m).all():
                rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
                if (not numpy.any((marker_world_points_m @ rotation_matrix.T + translation_vector_m.reshape(1, 3))[:, 2] <= 0)):
                    projected_marker_points_px, _ = cv2.projectPoints(marker_world_points_m, rotation_vector, translation_vector_m, camera_matrix, distortion)
                    reprojection_error_px = numpy.sqrt(numpy.mean(numpy.sum((projected_marker_points_px.reshape(-1, 2) - marker_image_points_px) ** 2, axis=1)))
                    return rotation_vector, translation_vector_m, float(reprojection_error_px)
                else:  # At least one marker lies behind the camera.
                    return None
            else:  # Pose solving failed or produced nonfinite coordinates.
                return None
    else:  # No detected markers have known world coordinates.
        return None


def position_on_board(center, pose, camera_matrix, distortion):
    """Intersect an original-frame pixel ray with the marker plane, in ROS world metres."""
    return camera_mapping.position_on_plane(center, pose, camera_matrix, distortion, BOARD_HEIGHT)


def load_detectors(path=BOARD_YAML):
    board_configuration = yaml_helpers.load(path)
    markers = board_configuration.get("robot_coordinates", board_configuration).get("aruco_markers")
    if not isinstance(markers, list) or not markers:
        raise ValueError(f"No saved ArUco markers in {path}. Save the board annotations first.")
    marker_ids_by_dictionary = {}
    for marker in markers:
        if not isinstance(marker, dict):
            raise ValueError("Each saved marker needs a dictionary and an integer ID.")
        dictionary_name, marker_id = marker.get("dictionary"), marker.get("id")
        if not isinstance(dictionary_name, str) or not dictionary_name.startswith("DICT_") or not hasattr(cv2.aruco, dictionary_name):
            raise ValueError(f"Unknown ArUco dictionary: {dictionary_name!r}")
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
        if type(marker_id) is not int or not 0 <= marker_id < len(dictionary.bytesList):
            raise ValueError(f"Invalid marker ID {marker_id!r} for {dictionary_name}.")
        marker_ids_by_dictionary.setdefault(dictionary_name, set()).add(marker_id)
    return [
        (dictionary_name, cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))), marker_ids)
        for dictionary_name, marker_ids in marker_ids_by_dictionary.items()
    ]


def detect_markers(frame, detectors):
    grayscale_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    matches = []
    for dictionary_name, detector, saved_ids in detectors:
        corners, detected_marker_ids, _ = detector.detectMarkers(grayscale_frame)
        if detected_marker_ids is not None:
            for points, marker_id in zip(corners, detected_marker_ids.flatten()):
                if int(marker_id) in saved_ids:
                    matches.append((dictionary_name, int(marker_id), points))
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
        if self.pose is not None:
            rotation_vector, translation_vector_m, _error = self.pose
            position = numpy.asarray(position, dtype=float).reshape(3)
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
            camera_position_m = rotation_matrix @ position + numpy.asarray(translation_vector_m).reshape(3)
            if numpy.isfinite(camera_position_m).all() and (camera_position_m[2] > 0):
                projected_pixel, _ = cv2.projectPoints(position.reshape(1, 3), rotation_vector, translation_vector_m,
                                             self.camera_matrix, self.distortion)
                image_point_px = projected_pixel.reshape(2)
                return image_point_px if numpy.isfinite(image_point_px).all() else None
            else:  # The world position is nonfinite or behind the camera.
                return None
        else:  # There is no camera pose for this projection.
            return None


def field_color(index):
    if COLORS:
        if index < 40 and index % 10 == 0:
            color = PLAYER_COLORS[index // 10]
        elif 40 <= index < 56:
            color = PLAYER_COLORS[(index - 40) // 4]
        elif 56 <= index < 72:
            color = PLAYER_COLORS[(index - 56) // 4]
        else:  # Ordinary track fields use the neutral board color.
            color = (113, 97, 83)
    else:  # The preview uses a single field color.
        color = (0, 255, 0)
    return color
