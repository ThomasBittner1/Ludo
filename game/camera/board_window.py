"""Board geometry, observations, tracking, and the board camera window."""

import dataclasses
import itertools
import pathlib
import sys
import time

import cv2
import numpy
import scipy.optimize
from PyQt5 import QtCore

import camera.camera_calibration
import camera.camera_mapping
import game_rules
import helpers
import robot.joint_offsets
import robot.motion_safety_controls
import robot.tilt_ranges
import camera.preview_dialog
import camera.piece_detection


BOARD_YAML = pathlib.Path(__file__).resolve().parents[1] / "config" / "board.yaml"
BOARD_DATA = helpers.load_yaml(BOARD_YAML)
ARM_JOINTS = robot.joint_offsets.ARM_JOINTS
OFFSET_MARKER_HALF_SIZE = 4  # Preview pixels, independent of preview scaling.
BOARD_Y_OFFSET = -0.012  # Board is 12 mm farther away in -Y after the 180-degree base turn.
FIELD_COLOR = (0, 255, 0)  # BGR
BASE_CORNERS = numpy.asarray(BOARD_DATA["robot_coordinates"]["robot_base_corners"], dtype=numpy.float64)
FIELD_POSITIONS = numpy.asarray(BOARD_DATA["robot_coordinates"]["field_positions"], dtype=float).copy()
FIELD_POSITIONS[:, 1] += BOARD_Y_OFFSET
PICKUP_HEIGHT = 0.020  # Grasp-frame height above the detected board contact point, metres.
LIFT_HEIGHT = 0.025  # Vertical lift in metres.
TILT_TABLE_HEIGHTS = (PICKUP_HEIGHT, PICKUP_HEIGHT + LIFT_HEIGHT)

# ROS world coordinates in metres: X forward, Y left, Z up.
ARUCOS = {marker["id"]: marker["corners"]
          for marker in BOARD_DATA["robot_coordinates"]["aruco_markers"]}


def estimate_robot_to_camera_pose(matches, camera_matrix, distortion):
    """Estimate the robot-to-camera pose from known board marker coordinates."""
    # Each ARUCOS entry follows the detector's corner order (0, 1, 2, 3).
    matched_marker_pairs = [(ARUCOS[marker_id], corners) for _name, marker_id, corners in matches
             if marker_id in ARUCOS]
    if matched_marker_pairs:
        marker_world_points = numpy.concatenate([numpy.asarray(points, dtype=numpy.float64) for points, _ in matched_marker_pairs])
        # Express marker coordinates in robot space before solving the robot-to-camera pose.
        marker_world_points[:, 1] += BOARD_Y_OFFSET
        marker_image_points_px = numpy.concatenate([corners.reshape(4, 2) for _, corners in matched_marker_pairs]).astype(numpy.float64)
        try:
            success, rotation_vector, translation_vector = cv2.solvePnP(
                marker_world_points, marker_image_points_px, camera_matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            return None
        else:  # Pose solving completed without an exception.
            if success and numpy.isfinite(rotation_vector).all() and numpy.isfinite(translation_vector).all():
                rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
                if (not numpy.any((marker_world_points @ rotation_matrix.T + translation_vector.reshape(1, 3))[:, 2] <= 0)):
                    projected_marker_points_px, _ = cv2.projectPoints(marker_world_points, rotation_vector, translation_vector, camera_matrix, distortion)
                    reprojection_error_px = numpy.sqrt(numpy.mean(numpy.sum((projected_marker_points_px.reshape(-1, 2) - marker_image_points_px) ** 2, axis=1)))
                    return rotation_vector, translation_vector, float(reprojection_error_px)
                else:  # At least one marker lies behind the camera.
                    return None
            else:  # Pose solving failed or produced nonfinite coordinates.
                return None
    else:  # No detected markers have known world coordinates.
        return None


def position_on_board(center, robot_to_camera_pose, camera_matrix, distortion):
    """Intersect an original-frame pixel ray with the Z = 0 board plane, in ROS world metres."""
    return camera.camera_mapping.position_on_plane(center, robot_to_camera_pose, camera_matrix, distortion, 0.0)


def load_detectors(path=BOARD_YAML):
    board_configuration = helpers.load_yaml(path)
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


def measure_aruco_rgb_channels(frame, marker_matches):
    """Average raw RGB channels over the detected board markers' quadrilaterals."""
    marker_region_mask = numpy.zeros(frame.shape[:2], dtype=numpy.uint8)
    for _dictionary_name, marker_id, marker_corners_px in marker_matches:
        if marker_id in ARUCOS:
            marker_polygon_px = marker_corners_px.reshape(-1, 2).round().astype(numpy.int32)
            cv2.fillConvexPoly(marker_region_mask, marker_polygon_px, 255)
    if cv2.countNonZero(marker_region_mask) > 0:
        mean_blue_value, mean_green_value, mean_red_value, _alpha = cv2.mean(frame, mask=marker_region_mask)
        calibration_measurements = {"aruco_mean_red": mean_red_value, "aruco_mean_green": mean_green_value,
                                    "aruco_mean_blue": mean_blue_value}
    else:  # No detected board marker covers any image pixels.
        calibration_measurements = {"aruco_mean_red": None, "aruco_mean_green": None, "aruco_mean_blue": None}
    return calibration_measurements


@dataclasses.dataclass(frozen=True)
class PieceView:
    color: str
    contour: numpy.ndarray
    center: numpy.ndarray
    board_position: numpy.ndarray | None  # Base contact point in ROS world metres.


def remove_excess_nearby_pieces(pieces, *, distance_threshold=camera.piece_detection.DEFAULT_NEARBY_PIECE_DISTANCE,
                               fresh_piece_ids=()):
    """Remove excess detections closer than the configured different-color threshold."""
    piece_counts_by_color = {}
    for piece in pieces:
        piece_counts_by_color[piece.color] = piece_counts_by_color.get(piece.color, 0) + 1
    retained_piece_indices = set(range(len(pieces)))
    if any(piece_count > game_rules.PIECES_PER_COLOR for piece_count in piece_counts_by_color.values()):
        piece_positions_xy = {
            piece_index: numpy.asarray(piece.board_position)[:2]
            for piece_index, piece in enumerate(pieces)
            if helpers.is_finite_vector(piece.board_position, 3)
        }
        # If both colors have excess pieces, prefer a current observation, then the larger contour.
        piece_priorities = {
            piece_index: (id(pieces[piece_index]) in fresh_piece_ids,
                          cv2.contourArea(pieces[piece_index].contour))
            for piece_index in piece_positions_xy
        }
        nearby_piece_pairs = []
        for first_piece_index, second_piece_index in itertools.combinations(piece_positions_xy, 2):
            if pieces[first_piece_index].color != pieces[second_piece_index].color:
                piece_distance = numpy.linalg.norm(
                    piece_positions_xy[first_piece_index] - piece_positions_xy[second_piece_index])
                if piece_distance < distance_threshold:
                    nearby_piece_pairs.append((piece_distance, first_piece_index, second_piece_index))
        for _piece_distance, first_piece_index, second_piece_index in sorted(nearby_piece_pairs):
            if first_piece_index in retained_piece_indices and second_piece_index in retained_piece_indices:
                first_color = pieces[first_piece_index].color
                second_color = pieces[second_piece_index].color
                first_color_has_excess_pieces = piece_counts_by_color[first_color] > game_rules.PIECES_PER_COLOR
                second_color_has_excess_pieces = piece_counts_by_color[second_color] > game_rules.PIECES_PER_COLOR
                if first_color_has_excess_pieces or second_color_has_excess_pieces:
                    if first_color_has_excess_pieces and second_color_has_excess_pieces:
                        if piece_priorities[first_piece_index] >= piece_priorities[second_piece_index]:
                            duplicate_piece_index = second_piece_index
                        else:  # Keep the fresher observation or larger contour of this pair.
                            duplicate_piece_index = first_piece_index
                    elif first_color_has_excess_pieces:
                        duplicate_piece_index = first_piece_index
                    else:  # Only the second color has more than four pieces.
                        duplicate_piece_index = second_piece_index
                    retained_piece_indices.remove(duplicate_piece_index)
                    piece_counts_by_color[pieces[duplicate_piece_index].color] -= 1
    return [piece for piece_index, piece in enumerate(pieces) if piece_index in retained_piece_indices]


@dataclasses.dataclass(frozen=True)
class OffsetMarker:
    record: dict
    center: numpy.ndarray


@dataclasses.dataclass(frozen=True)
class BoardProjection:
    robot_to_camera_pose: tuple | None
    camera_matrix: numpy.ndarray
    distortion: numpy.ndarray

    def position_at(self, point):
        """Intersect an original-frame pixel with the board plane."""
        return position_on_board(point, self.robot_to_camera_pose, self.camera_matrix, self.distortion)

    def preview_at(self, position):
        """Project a world position onto the displayed camera frame."""
        if self.robot_to_camera_pose is not None:
            rotation_vector, translation_vector, _error = self.robot_to_camera_pose
            position = numpy.asarray(position, dtype=float).reshape(3)
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
            camera_position = rotation_matrix @ position + numpy.asarray(translation_vector).reshape(3)
            if numpy.isfinite(camera_position).all() and (camera_position[2] > 0):
                projected_pixel, _ = cv2.projectPoints(position.reshape(1, 3), rotation_vector, translation_vector,
                                             self.camera_matrix, self.distortion)
                image_point_px = projected_pixel.reshape(2)
                return image_point_px if numpy.isfinite(image_point_px).all() else None
            else:  # The world position is nonfinite or behind the camera.
                return None
        else:  # There is no robot-to-camera pose for this projection.
            return None


CAMERA_URL = "http://192.168.178.109:8080/mjpeg"  # Board iPhone's MJPEG address.
DISPLAY_DEFAULTS = {
    "mask_enabled": False,
    "show_fields": True,
    "show_arucos": True,
    "show_pieces": True,
    "show_piece_labels": True,
    "show_joint_offsets": True,
    "show_fps": True,
}


@dataclasses.dataclass
class BoardObservation:
    """One processed board frame, independent of the window's image widget."""

    detected_pieces: list[PieceView] = dataclasses.field(default_factory=list)
    tracked_pieces: list[PieceView] = dataclasses.field(default_factory=list)
    projection: BoardProjection | None = None
    marker_matches: list = dataclasses.field(default_factory=list)
    calibration_measurements: dict[str, float | None] = dataclasses.field(default_factory=dict)
    field_centers_px: list[numpy.ndarray] = dataclasses.field(default_factory=list)
    board_rectangle_px: numpy.ndarray | None = None
    detection_image: numpy.ndarray | None = None
    contour_count: int = 0
    axis_count: int = 0
    detection_enabled: bool = True


def detect_board_observation(frame, matches, camera_matrix, distortion, *, robot_to_camera_pose, mapping,
                             piece_settings=None, piece_detection_enabled=True, frame_crop=None):
    """Measure pieces and geometry, retaining the detector's diagnostic image."""
    annotated_frame = frame.copy()
    calibration_measurements = measure_aruco_rgb_channels(frame, matches)
    pieces = []
    contour_count = axis_count = 0
    if piece_detection_enabled:
        if piece_settings is None:
            piece_settings = camera.piece_detection.load_settings(camera.piece_detection.SETTINGS_FILE)
        effective_piece_settings = camera.piece_detection.apply_parameter_connections(
            piece_settings, calibration_measurements)
        nearby_piece_distance = effective_piece_settings["shared"].get(
            "nearby_piece_distance", camera.piece_detection.DEFAULT_NEARBY_PIECE_DISTANCE)
        # Crop before color conversion and mask cleanup, then restore source-image coordinates.
        if mapping is not None:
            detection_frame = frame
            detection_origin_px = numpy.zeros(2, dtype=numpy.int32)
            if frame_crop is not None:
                detection_frame = frame_crop.extract(frame)
                detection_origin_px = numpy.asarray(frame_crop.origin_px, dtype=numpy.int32)

            def filter_piece_detections(detections):
                piece_views_by_detection_id = {
                    id(detection): PieceView(
                        detection.color, detection.contour, detection.center,
                        position_on_board(detection.center + detection_origin_px,
                                          robot_to_camera_pose, camera_matrix, distortion))
                    for detection in detections if detection.center is not None
                }
                unfiltered_pieces = list(piece_views_by_detection_id.values())
                retained_piece_ids = {id(piece) for piece in remove_excess_nearby_pieces(
                    unfiltered_pieces, distance_threshold=nearby_piece_distance)}
                return [detection for detection in detections
                        if detection.center is None or id(piece_views_by_detection_id[id(detection)]) in retained_piece_ids]

            detection_matches = [(dictionary_name, marker_id, corners - detection_origin_px)
                                 for dictionary_name, marker_id, corners in matches]
            region = camera.camera_mapping.create_piece_detection_region(
                detection_frame.shape, numpy.asarray(mapping[1]) - detection_origin_px, detection_matches)
            detection, pieces, contour_count, axis_count = camera.piece_detection.detection_preview(
                detection_frame, effective_piece_settings["colors"],
                shared_settings=effective_piece_settings["shared"], region=region,
                field_centers_px=numpy.asarray(mapping[0]) - detection_origin_px,
                display_elements=effective_piece_settings.get("display_elements"),
                enabled_colors=effective_piece_settings.get("enabled_colors"),
                blend_percents=effective_piece_settings.get("blend_percents"),
                filter_detections=filter_piece_detections)
            detection_left_px, detection_top_px = detection_origin_px
            detection_height_px, detection_width_px = detection_frame.shape[:2]
            annotated_region = annotated_frame[
                detection_top_px:detection_top_px + detection_height_px,
                detection_left_px:detection_left_px + detection_width_px]
            annotated_region[region != 0] = detection[region != 0]
            pieces = [(color, contour + detection_origin_px, center + detection_origin_px)
                      for color, contour, center in pieces]
    observed_pieces = []
    for color, contour, center in pieces:
        observed_position = position_on_board(center, robot_to_camera_pose, camera_matrix, distortion)
        observed_pieces.append(PieceView(
            color, numpy.asarray(contour, dtype=numpy.float32).reshape(-1, 2).copy(),
            numpy.asarray(center, dtype=numpy.float32).reshape(2).copy(), observed_position))
    field_centers_px = []
    board_rectangle_px = None
    if mapping is not None:
        field_centers_px = list(numpy.asarray(mapping[0], dtype=numpy.float32).reshape(-1, 2).copy())
        board_rectangle_px = numpy.asarray(mapping[1], dtype=numpy.float32).reshape(-1, 2).copy()
    return BoardObservation(
        detected_pieces=observed_pieces, projection=BoardProjection(robot_to_camera_pose, camera_matrix, distortion),
        marker_matches=list(matches), calibration_measurements=calibration_measurements,
        field_centers_px=field_centers_px, board_rectangle_px=board_rectangle_px,
        detection_image=annotated_frame, contour_count=contour_count, axis_count=axis_count,
        detection_enabled=piece_detection_enabled)


def draw_board_observation(frame, observation, *, mask_enabled=False, show_fields=True, show_arucos=True,
                           saved_offsets=(), calibration_positions=(), calibration_edge_indices=(), camera_label="Approximate camera",
                           show_joint_offsets=True, show_pieces=True):
    """Draw one measured observation without detecting or changing its piece data."""
    projection = observation.projection
    robot_to_camera_pose = projection.robot_to_camera_pose
    camera_matrix, distortion = projection.camera_matrix, projection.distortion
    matches = observation.marker_matches
    mapping = ((observation.field_centers_px, observation.board_rectangle_px)
               if observation.board_rectangle_px is not None else None)
    if show_pieces:
        annotated_frame = observation.detection_image.copy()
    else:  # Hide detector overlays while retaining the measured piece data.
        annotated_frame = frame.copy()
    pieces = observation.detected_pieces
    contour_count, axis_count = observation.contour_count, observation.axis_count
    piece_detection_enabled = observation.detection_enabled
    if robot_to_camera_pose is not None:
        camera.camera_mapping.draw_robot_to_camera_pose_overlay(annotated_frame, BASE_CORNERS, robot_to_camera_pose, camera_matrix, distortion)
    # Keep the camera orientation for both recognition and display.
    preview = annotated_frame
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
                camera.preview_dialog.draw_label(preview, str(corner_id), (x, y))
            camera.preview_dialog.draw_label(preview, f"ID {marker_id}", center)
    rectangle = None
    if mapping is not None:
        field_centers_px, rectangle = mapping
        rectangle = numpy.asarray(rectangle, dtype=numpy.float32).reshape(-1, 2).copy()
        points = numpy.asarray(field_centers_px, dtype=numpy.float32).reshape(-1, 2).copy()
        if show_fields:
            for index, point in enumerate(points):
                position = tuple(point.round().astype(int))
                color = FIELD_COLOR
                cv2.circle(preview, position, 4, color, 1, cv2.LINE_AA)
                cv2.putText(preview, str(index), (position[0] + 6, position[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.05, color, 3, cv2.LINE_AA)
    status = (f" | {contour_count} contours | {axis_count} axes | {len(pieces)} pieces"
              if piece_detection_enabled else "")
    if show_arucos:
        robot_to_camera_pose_status = "Pose: unavailable" if robot_to_camera_pose is None else f"Pose RMS: {robot_to_camera_pose[2]:.1f} px"
        status += f" | {len(matches)} markers | {robot_to_camera_pose_status}"
    status += " | " + camera_label
    mapping_status = "Board mapped" if mapping is not None else "Board mapping unavailable"
    title = f"Game | Camera: {frame.shape[1]}x{frame.shape[0]} | {mapping_status}{status}"
    if mask_enabled:
        preview = camera.camera_mapping.mask_rectangle(preview, rectangle)
    offset_marker_views = []
    if show_joint_offsets:
        robot.joint_offsets.draw(preview, calibration_positions, calibration_edge_indices, projection.preview_at, 0.0)
        for record in saved_offsets:
            point = projection.preview_at([*record["position"][:2], 0.0])
            if point is not None and (0 <= point[0] < preview.shape[1] and 0 <= point[1] < preview.shape[0]):
                x, y = point.round().astype(int)
                size = OFFSET_MARKER_HALF_SIZE
                cv2.rectangle(preview, (x - size, y - size), (x + size, y + size), (0, 0, 0), cv2.FILLED)
                joint_offsets_text = "(" + ",".join(
                    f"{record['joint_offsets_deg'][joint_name]:.2f}" for joint_name in ARM_JOINTS) + ")"
                camera.preview_dialog.draw_label(preview, joint_offsets_text, (x + size + 5, y - size - 5))
                offset_marker_views.append(OffsetMarker(record, numpy.array([x, y])))
    return preview, title, offset_marker_views


@dataclasses.dataclass
class _PieceTrack:
    piece: PieceView
    last_seen_timestamp: float
    visible: bool = True


class PieceTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.piece_tracks = []
        self.last_checked_observation_sequence = -1
        self.last_observation_timestamp = 0.0
        self.enabled_colors = set()

    def update(self, detected_pieces, *, observation_sequence, observation_timestamp,
               disappear_time_seconds, enabled_colors,
               nearby_piece_distance=camera.piece_detection.DEFAULT_NEARBY_PIECE_DISTANCE):
        """Return tracked pieces; redraws cannot refresh their last-seen timestamps."""
        enabled_color_names = set(enabled_colors)
        self.piece_tracks = [track for track in self.piece_tracks if track.piece.color in enabled_color_names]
        if (observation_sequence != self.last_checked_observation_sequence
                or enabled_color_names != self.enabled_colors):
            # Previously missing tracks must expire before they can be matched again.
            self.piece_tracks = [track for track in self.piece_tracks
                                 if track.visible or observation_timestamp - track.last_seen_timestamp < disappear_time_seconds]
            for track in self.piece_tracks:
                track.visible = False
            for color in enabled_colors:
                color_tracks = [track for track in self.piece_tracks if track.piece.color == color]
                color_detections = [piece for piece in detected_pieces
                                    if piece.color == color and helpers.is_finite_vector(piece.center, 2)]
                matched_detection_indices = set()
                if color_tracks and color_detections:
                    tracked_centers_px = numpy.asarray([track.piece.center for track in color_tracks])
                    detected_centers_px = numpy.asarray([piece.center for piece in color_detections])
                    center_distances_px = numpy.linalg.norm(
                        tracked_centers_px[:, None, :] - detected_centers_px[None, :, :], axis=2)
                    track_indices, detection_indices = scipy.optimize.linear_sum_assignment(center_distances_px)
                    for track_index, detection_index in zip(track_indices, detection_indices):
                        track = color_tracks[track_index]
                        track.piece = color_detections[detection_index]
                        track.last_seen_timestamp = observation_timestamp
                        track.visible = True
                        matched_detection_indices.add(detection_index)
                for detection_index, piece in enumerate(color_detections):
                    if detection_index not in matched_detection_indices:
                        self.piece_tracks.append(_PieceTrack(piece, observation_timestamp))
            self.last_checked_observation_sequence = observation_sequence
            self.last_observation_timestamp = observation_timestamp
            self.enabled_colors = enabled_color_names
        # A timeout slider change also applies to missing tracks on a paused frame.
        self.piece_tracks = [track for track in self.piece_tracks
                             if track.visible or self.last_observation_timestamp - track.last_seen_timestamp < disappear_time_seconds]
        tracked_pieces = remove_excess_nearby_pieces(
            [track.piece for track in self.piece_tracks],
            distance_threshold=nearby_piece_distance,
            fresh_piece_ids={id(track.piece) for track in self.piece_tracks if track.visible})
        retained_piece_ids = {id(piece) for piece in tracked_pieces}
        self.piece_tracks = [track for track in self.piece_tracks if id(track.piece) in retained_piece_ids]
        return tracked_pieces


class BoardImageWidget(camera.preview_dialog.ImagePreview):
    context_menu = QtCore.pyqtSignal(object, object, object)

    def __init__(self):
        super().__init__()
        self.pieces = []
        self.offset_markers = []
        self.field_points = []

    def set_targets(self, pieces, offset_markers=(), field_points=()):
        self.pieces = list(pieces)
        self.offset_markers = list(offset_markers)
        self.field_points = list(field_points)

    def field_at(self, position):
        if self.field_points:
            field_distances_px = numpy.linalg.norm(numpy.asarray(self.field_points) - [position.x(), position.y()], axis=1)
            index = int(numpy.argmin(field_distances_px))
            return index if field_distances_px[index] <= 12 else None
        else:  # No projected board fields are available.
            return None

    def piece_at(self, position):
        selected_piece = None
        point = (float(position.x()), float(position.y()))
        for piece in reversed(self.pieces):
            contour = piece.contour.astype(numpy.float32).reshape(-1, 1, 2)
            if (cv2.pointPolygonTest(contour, point, False) >= 0
                    or numpy.linalg.norm(piece.center - point) <= 10):
                selected_piece = piece
                break
        return selected_piece

    def marker_at(self, position):
        selected_marker = None
        point = numpy.array([position.x(), position.y()], dtype=float)
        for marker in reversed(self.offset_markers):
            if numpy.max(numpy.abs(marker.center - point)) <= OFFSET_MARKER_HALF_SIZE + 2:
                selected_marker = marker
                break
        return selected_marker

    def contextMenuEvent(self, event):
        position = self.source_position(event.pos())
        piece = self.piece_at(position)
        self.context_menu.emit(piece, position, event.globalPos())
        event.accept()


class BoardWindow(camera.preview_dialog.PreviewWindow):
    def __init__(self, source, sender, *, settings_path, title="Board"):
        super().__init__(title, settings_path, image=BoardImageWidget(), source=source)
        self.board_observation = BoardObservation()
        self.observation_sequence = 0
        self.board_observation_received_timestamp = None
        self.recognition_enabled = True
        self.recognition_resume_cutoff_timestamp = 0.0
        self.piece_tracker = PieceTracker()
        self.piece_detection_settings_at_tracking = None
        self.window_title = title
        self.calibration = camera.camera_calibration.CameraModel()
        self.sender = sender
        tilt_error = self.sender.request_tilt_ranges(TILT_TABLE_HEIGHTS)
        self.detectors = load_detectors()
        self.mapper = camera.camera_mapping.BoardMapping(BOARD_YAML)
        self.saved_offsets = []
        self.calibration_positions = []
        self.calibration_edge_indices = []
        self.calibration_file_signature = None
        self.camera_model = None
        self.camera_size = None
        self.last_four_marker_robot_to_camera_pose = None
        self.last_four_marker_mapping = None
        self.tracking_status = "Pose: waiting | Board: waiting"
        display_state = self.saved_settings.get("display_state", {})
        if not isinstance(display_state, dict):
            display_state = {}
        if "show_pieces" not in display_state and "piece_detection_enabled" in display_state:
            display_state = dict(display_state, show_pieces=display_state["piece_detection_enabled"])
        for name, default in self.display_defaults().items():
            value = display_state.get(name, default)
            setattr(self, name, value if isinstance(value, bool) else default)
        self.menu_open = False
        self.preview_dirty = False
        self.last_frame_timestamp = time.perf_counter()
        self.fps = 0.0
        piece_settings = camera.piece_detection.default_settings()
        piece_message = "Using default piece settings."
        if camera.piece_detection.SETTINGS_FILE.exists():
            try:
                piece_settings = camera.piece_detection.load_settings(camera.piece_detection.SETTINGS_FILE)
                piece_message = "Loaded saved piece settings."
            except (OSError, ValueError) as error:
                piece_message = f"Could not load piece settings; using defaults: {error}"
        self._piece_settings = {**piece_settings,
                                **camera.piece_detection.normalize_display_settings(display_state)}
        ready_message = self.create_controls(piece_settings, piece_message, display_state)
        self.motion_safety_controls = robot.motion_safety_controls.MotionSafetyControls(self.sender, self)
        self.motion_safety_controls.message.connect(self.statusBar().showMessage)
        self.controls_layout.addWidget(self.motion_safety_controls)
        self.create_menus()
        self.statusBar().showMessage(tilt_error or ready_message)
        self.pause_changed.connect(self.on_pause_changed)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        self.update_menu_state()

    def create_controls(self, piece_settings, piece_message, display_state):
        """Add optional controls and return the initial status message."""
        return piece_message

    def display_defaults(self):
        return DISPLAY_DEFAULTS

    def display_settings(self):
        piece_settings = self.piece_settings()
        return {
            **{name: getattr(self, name) for name in self.display_defaults()},
            "display_elements": piece_settings["display_elements"],
            "blend_percents": piece_settings["blend_percents"],
            "active_color": piece_settings["active_color"],
            "enabled_colors": piece_settings["enabled_colors"],
        }

    def create_menus(self):
        self.create_file_menu()
        self.create_board_view_menu()

    def create_board_view_menu(self):
        options = (("Mask", "mask_enabled", "M"),
                   ("Fields", "show_fields", "F"),
                   ("ArUco markers", "show_arucos", "A"),
                   ("Pieces", "show_pieces", "P"),
                   ("Piece labels", "show_piece_labels", "L"),
                   ("Joint offset markers", "show_joint_offsets", "J"),
                   ("FPS", "show_fps", None))
        self.create_view_menu(tuple(option for option in options if option[1] in self.display_defaults()))

    def set_recognition_enabled(self, enabled):
        """Keep the preview live while requiring new observations after recognition resumes."""
        if enabled != self.recognition_enabled:
            self.recognition_enabled = enabled
            if enabled:
                self.recognition_resume_cutoff_timestamp = time.monotonic()
            self.board_observation_received_timestamp = None
            self.piece_tracker.reset()
            self.last_four_marker_robot_to_camera_pose = None
            self.last_four_marker_mapping = None
            self.board_observation = BoardObservation()
            self.image.set_targets([])
            self.preview_dirty = True

    def set_display_option(self, attribute, enabled):
        setattr(self, attribute, enabled)
        self.preview_dirty = True

    def invalidate_pieces(self):
        self.preview_dirty = True

    def piece_ids(self):
        """Number each color by its nearest field until the game assigns model slots."""
        fields = numpy.asarray(self.board_observation.field_centers_px, dtype=float).reshape(-1, 2)

        def field_order(piece):
            if len(fields):
                return int(numpy.argmin(numpy.linalg.norm(fields - piece.center, axis=1)))
            else:  # Without projected fields, order pieces by their image centers.
                return tuple(float(value) for value in piece.center)

        identifiers = {}
        for color in camera.piece_detection.COLORS:
            pieces = sorted((piece for piece in self.board_observation.tracked_pieces if piece.color == color), key=field_order)
            identifiers.update({id(piece): index + 1 for index, piece in enumerate(pieces)})
        return identifiers

    def piece_name(self, piece):
        identifier = self.piece_ids().get(id(piece))
        return f"{piece.color.capitalize()} #{identifier}" if identifier is not None else f"{piece.color.capitalize()} piece"

    def draw_model(self, frame):
        if self.show_pieces and self.show_piece_labels and self.board_observation.tracked_pieces:
            preview = frame.copy()
            identifiers = self.piece_ids()
            for piece in self.board_observation.tracked_pieces:
                identifier = identifiers.get(id(piece))
                if identifier is not None:
                    camera.preview_dialog.draw_label(preview, f"{piece.color[0].lower()}{identifier}", piece.center + [12, -12])
            return preview
        else:  # Piece labels are disabled or there are no observed pieces.
            return frame

    def piece_snapshot(self, selected, *, pieces=None):
        """Use measured piece bases, with the selected object first."""
        pieces = self.board_observation.tracked_pieces if pieces is None else pieces
        if not any(piece is selected for piece in pieces):
            raise ValueError("The selected piece is no longer in the displayed frame.")
        snapshot = [selected] + [piece for piece in pieces if piece is not selected]
        for piece in snapshot:
            if not helpers.is_finite_vector(piece.board_position, 3):
                raise ValueError("Detected pieces need finite world positions.")
        return snapshot

    def piece_settings(self):
        return self._piece_settings

    def update_menu_state(self):
        """Allow calibration windows to refresh their action states."""

    def reset_frame_processing(self):
        """Discard frame-dependent detection state while preserving the fixed crop."""
        self.last_four_marker_robot_to_camera_pose = None
        self.last_four_marker_mapping = None
        self.piece_tracker.reset()
        self.board_observation = BoardObservation()
        self.board_observation_received_timestamp = None
        self.image.set_targets([])
        self.preview_dirty = True

    def on_pause_changed(self, _paused):
        self.last_frame_timestamp = time.perf_counter()
        self.preview_dirty = True
        self.update_menu_state()

    def synchronize_joint_calibration(self):
        try:
            settings = self.sender.joint_calibration_settings
            file_status = settings.configuration_path.stat()
            calibration_file_signature = (settings.configuration_path, file_status.st_mtime_ns, file_status.st_size)
            if self.calibration_file_signature != calibration_file_signature:
                configuration = settings.read()
                self.saved_offsets = settings.records("board", configuration)
                self.calibration_positions, self.calibration_edge_indices = settings.get_mesh(configuration)
                self.calibration_file_signature = calibration_file_signature
                self.preview_dirty = True
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(f"Cannot read joint calibration: {error}")

    def track_piece_observations(self, detected_piece_views, piece_settings, *, calibration_measurements=None):
        detection_settings = {
            "shared": {key: value for key, value in piece_settings["shared"].items()
                       if key != "tracking_disappear_time_ms"},
            "colors": {color: dict(values) for color, values in piece_settings["colors"].items()},
            "parameter_connections": camera.piece_detection.parse_parameter_connections(piece_settings),
        }
        if detection_settings != self.piece_detection_settings_at_tracking:
            self.piece_tracker.reset()
            self.piece_detection_settings_at_tracking = detection_settings
        enabled_colors = tuple(color for color in piece_settings["colors"]
                               if piece_settings["enabled_colors"].get(color, True))
        effective_piece_settings = camera.piece_detection.apply_parameter_connections(
            piece_settings, calibration_measurements if calibration_measurements is not None else {})
        disappear_time_seconds = effective_piece_settings["shared"]["tracking_disappear_time_ms"] / 1000.0
        tracked_piece_views = self.piece_tracker.update(
            detected_piece_views, observation_sequence=self.sequence,
            observation_timestamp=self.frame_received_timestamp,
            disappear_time_seconds=disappear_time_seconds, enabled_colors=enabled_colors,
            nearby_piece_distance=effective_piece_settings["shared"].get(
                "nearby_piece_distance", camera.piece_detection.DEFAULT_NEARBY_PIECE_DISTANCE))
        return tracked_piece_views

    def piece_move_parameters(self, piece, *, field_id, pieces=None):
        """Build a complete piece-plan request without starting a robot request."""
        if piece.board_position is None:
            raise ValueError("Piece position unavailable. Keep the ArUco markers visible.")
        pickup_position = numpy.asarray(piece.board_position, dtype=float).copy()
        if pickup_position.shape != (3,) or not numpy.isfinite(pickup_position).all():
            raise ValueError("Cannot move piece: expected three finite world coordinates.")
        pickup_position[2] += PICKUP_HEIGHT
        lifted_position = pickup_position.copy()
        lifted_position[2] += LIFT_HEIGHT
        try:
            destination_position = FIELD_POSITIONS[field_id].copy()
            destination_position[2] += PICKUP_HEIGHT
            lifted_destination_position = destination_position.copy()
            lifted_destination_position[2] += LIFT_HEIGHT
            shared_grasp_tilt_d = robot.tilt_ranges.choose_tilt_d(
                [pickup_position[:2], destination_position[:2]], TILT_TABLE_HEIGHTS[0])
            lifted_tilt_d = robot.tilt_ranges.choose_tilt_d(
                [lifted_position[:2]], TILT_TABLE_HEIGHTS[1],
                preferred_tilt_d=shared_grasp_tilt_d)
            lifted_destination_tilt_d = robot.tilt_ranges.choose_tilt_d(
                [lifted_destination_position[:2]], TILT_TABLE_HEIGHTS[1],
                preferred_tilt_d=shared_grasp_tilt_d)
            snapshot = self.piece_snapshot(piece, pieces=pieces)
        except robot.tilt_ranges.NoCommonTiltError as error:
            raise robot.tilt_ranges.NoCommonTiltError(f"Cannot move piece: {error}") from error
        except ValueError as error:
            raise ValueError(f"Cannot move piece: {error}.") from error
        return {
            "pickup_position": pickup_position,
            "lifted_position": lifted_position,
            "pickup_tilt_d": shared_grasp_tilt_d,
            "lifted_tilt_d": lifted_tilt_d,
            "pieces": snapshot,
            "destination_position": destination_position,
            "lifted_destination_position": lifted_destination_position,
            "destination_tilt_d": shared_grasp_tilt_d,
            "lifted_destination_tilt_d": lifted_destination_tilt_d,
        }

    def move_piece(self, piece, *, field_id):
        try:
            piece_move_parameters = self.piece_move_parameters(piece, field_id=field_id)
        except ValueError as error:
            self.statusBar().showMessage(f"Move {self.piece_name(piece)} to field {field_id}: {error}")
        else:  # The piece move parameters are ready for planning.
            message = self.sender.plan(
                operation_description=f"Move {self.piece_name(piece)} to field {field_id}", **piece_move_parameters)
            self.statusBar().showMessage(message)
            self.update_robot_controls()

    def update_robot_controls(self):
        """Allow calibration windows to update manual robot controls."""

    def draw_robot_overlay(self, preview, projection):
        """Allow calibration windows to draw robot calibration guides."""

    def tick(self):
        try:
            previous_tilt_range_tables = robot.tilt_ranges.tilt_range_tables
            message = self.sender.process_ros_events()
            self.synchronize_joint_calibration()
            if robot.tilt_ranges.tilt_range_tables is not previous_tilt_range_tables:
                self.preview_dirty = True
            if message:
                self.statusBar().showMessage(message)
            self.update_robot_controls()
            if not self.menu_open:
                if not self.paused:
                    camera_frame = self.source.latest(after_sequence=self.sequence)
                    if camera_frame is not None:
                        self.sequence, self.frame = camera_frame.sequence, camera_frame.image
                        self.frame_received_timestamp = camera_frame.received_timestamp
                        current_timestamp = time.perf_counter()
                        instantaneous_fps = 1.0 / max(current_timestamp - self.last_frame_timestamp, 1e-9)
                        self.fps = instantaneous_fps if not self.fps else 0.9 * self.fps + 0.1 * instantaneous_fps
                        self.last_frame_timestamp = current_timestamp
                        self.preview_dirty = True
                if self.frame is not None and self.preview_dirty:
                    self.process_frame(self.frame, self.sequence, self.frame_received_timestamp)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            print(error, file=sys.stderr)
            self.timer.stop()
            self.statusBar().showMessage(str(error))

    def process_frame(self, frame, sequence, observation_timestamp, *, reset_detection=False):
        """Process a live, saved, or recorded frame through the same board pipeline."""
        if reset_detection:
            self.reset_frame_processing()
        self.frame, self.sequence = frame, sequence
        self.frame_received_timestamp = observation_timestamp
        try:
            frame_size = (self.frame.shape[1], self.frame.shape[0])
            if self.camera_size != frame_size:
                self.last_four_marker_robot_to_camera_pose = None
                self.last_four_marker_mapping = None
                self.piece_tracker.reset()
                self.camera_model = self.calibration.for_size(frame_size)
                self.camera_size = frame_size
                print(f"{self.calibration.description} for {frame_size[0]}x{frame_size[1]} frames.")
            if (self.recognition_enabled and self.frame_received_timestamp is not None
                    and self.frame_received_timestamp > self.recognition_resume_cutoff_timestamp):
                marker_frame = self.frame_crop.extract(self.frame)
                crop_matches = detect_markers(marker_frame, self.detectors)
                matches = [(dictionary_name, marker_id, self.frame_crop.to_source_points(corners))
                           for dictionary_name, marker_id, corners in crop_matches]
                marker_count = len({marker_id for _name, marker_id, _corners in matches if marker_id in ARUCOS})
                has_four_markers = marker_count >= 4
                if not has_four_markers and self.last_four_marker_robot_to_camera_pose is not None:
                    robot_to_camera_pose = self.last_four_marker_robot_to_camera_pose
                    robot_to_camera_pose_source = "stored"
                else:  # Recalculate the robot-to-camera pose from the currently available markers.
                    robot_to_camera_pose = estimate_robot_to_camera_pose(matches, *self.camera_model)
                    robot_to_camera_pose_source = "recalculated" if robot_to_camera_pose is not None else "recalculated (unavailable)"
                    if has_four_markers and robot_to_camera_pose is not None:
                        self.last_four_marker_robot_to_camera_pose = robot_to_camera_pose
                if not has_four_markers and self.last_four_marker_mapping is not None:
                    mapping = self.last_four_marker_mapping
                    mapping_source = "stored"
                else:  # Recalculate the board mapping from the available markers.
                    mapping = self.mapper.map_to_frame(matches)
                    mapping_source = "recalculated" if mapping is not None else "recalculated (unavailable)"
                    if has_four_markers and mapping is not None:
                        self.last_four_marker_mapping = mapping
                if (self.frame_crop.bounds_px is None and has_four_markers
                        and robot_to_camera_pose is not None and mapping is not None):
                    marker_corners_px = [corners for _dictionary_name, marker_id, corners in matches
                                         if marker_id in ARUCOS]
                    self.frame_crop.establish(self.frame, mapping[1], marker_corners_px)
                self.tracking_status = (f"Pose: {robot_to_camera_pose_source} | Board: {mapping_source} | "
                                        f"Markers: {marker_count}/4")
                piece_settings = self.piece_settings()
                observation = detect_board_observation(
                    self.frame, matches, *self.camera_model, robot_to_camera_pose=robot_to_camera_pose, mapping=mapping,
                    piece_settings=piece_settings, frame_crop=self.frame_crop)
                observation.tracked_pieces = self.track_piece_observations(
                    observation.detected_pieces, piece_settings,
                    calibration_measurements=observation.calibration_measurements)
                self.board_observation = observation
                self.synchronize_joint_calibration()
                preview, title, markers = draw_board_observation(
                    self.frame, observation, mask_enabled=self.mask_enabled, show_fields=self.show_fields,
                    show_arucos=self.show_arucos, saved_offsets=self.saved_offsets,
                    calibration_positions=self.calibration_positions,
                    calibration_edge_indices=self.calibration_edge_indices,
                    camera_label=self.calibration.description, show_joint_offsets=self.show_joint_offsets,
                    show_pieces=self.show_pieces)
                projection = observation.projection
                tracked_piece_views = observation.tracked_pieces
                if self.show_pieces and piece_settings["display_elements"]["tracked_base_centers"]:
                    for piece in tracked_piece_views:
                        center_px = tuple(int(round(coordinate)) for coordinate in piece.center)
                        cv2.circle(preview, center_px, 9, (0, 0, 0), 4, cv2.LINE_AA)
                        cv2.circle(preview, center_px, 9, camera.piece_detection.COLOR_BGR[piece.color], 2, cv2.LINE_AA)
                self.draw_robot_overlay(preview, projection)
                if self.show_fps:
                    crop_left_px, crop_top_px = self.frame_crop.origin_px
                    camera.preview_dialog.draw_label(preview, f"FPS: {0.0 if self.paused else self.fps:.1f}",
                                              (crop_left_px + 10, crop_top_px + 30))
                self.image.set_targets(tracked_piece_views, markers, observation.field_centers_px)
                self.show_frame(preview)
                self.observation_sequence = self.sequence
                self.board_observation_received_timestamp = self.frame_received_timestamp
                self.setWindowTitle(f"{self.window_title}{title.removeprefix('Game')} | {self.tracking_status}")
            else:  # Keep showing current frames without turning them into board observations.
                preview = self.frame.copy()
                if self.show_fps:
                    crop_left_px, crop_top_px = self.frame_crop.origin_px
                    camera.preview_dialog.draw_label(preview, f"FPS: {0.0 if self.paused else self.fps:.1f}",
                                              (crop_left_px + 10, crop_top_px + 30))
                self.show_frame(preview)
                recognition_status = "Detection paused" if not self.recognition_enabled else "Waiting for a fresh frame"
                self.setWindowTitle(f"{self.window_title} | {recognition_status}")
            self.preview_dirty = False
            self.update_menu_state()
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            print(error, file=sys.stderr)
            self.timer.stop()
            self.statusBar().showMessage(str(error))

    def closeEvent(self, event):
        self.timer.stop()
        self.settings_to_save["display_state"] = self.display_settings()
        super().closeEvent(event)
