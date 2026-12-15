"""Shared board camera preview and piece-movement support."""

import dataclasses
import sys
import time

import cv2
import numpy
import scipy.optimize
from PyQt5 import QtCore

import board_helpers
import camera_mapping
import camera_calibration
import helpers
import joint_offsets
import motion_safety_controls
import preview_dialog
import setup.piece_detection


CAMERA_URL = "http://192.168.178.104:8080/mjpeg"  # Board iPhone's MJPEG address.
DISPLAY_DEFAULTS = {
    "always_calculate": False,
    "mask_enabled": False,
    "show_fields": True,
    "show_arucos": True,
    "piece_detection_enabled": True,
    "show_piece_labels": True,
    "show_joint_offsets": True,
    "show_fps": True,
}


def make_preview(frame, matches, camera_matrix, distortion,
                 *, pose, mapping, mask_enabled=False, show_fields=True, show_arucos=True,
                 piece_detection_enabled=True, detected_piece_views=None, saved_offsets=(), offset_markers=None, offset_mapping=None,
                 field_points=None, camera_label="Approximate camera", piece_settings=None,
                 show_joint_offsets=True, frame_crop=None):
    annotated_frame = frame.copy()
    pieces = []
    contour_count = axis_count = 0
    if piece_detection_enabled:
        if piece_settings is None:
            piece_settings = setup.piece_detection.load_settings(setup.piece_detection.SETTINGS_FILE)
        # Crop before color conversion and mask cleanup, then restore source-image coordinates.
        if mapping is not None:
            detection_frame = frame
            detection_origin_px = numpy.zeros(2, dtype=numpy.int32)
            if frame_crop is not None:
                detection_frame = frame_crop.extract(frame)
                detection_origin_px = numpy.asarray(frame_crop.origin_px, dtype=numpy.int32)
            detection_matches = [(dictionary_name, marker_id, corners - detection_origin_px)
                                 for dictionary_name, marker_id, corners in matches]
            region = camera_mapping.create_piece_detection_region(
                detection_frame.shape, numpy.asarray(mapping[1]) - detection_origin_px, detection_matches)
            detection, pieces, contour_count, axis_count = setup.piece_detection.detection_preview(
                detection_frame, piece_settings["colors"], region=region,
                field_centers_px=numpy.asarray(mapping[0]) - detection_origin_px,
                display_elements=piece_settings.get("display_elements"),
                enabled_colors=piece_settings.get("enabled_colors"),
                blend_percents=piece_settings.get("blend_percents"),
                isolated_group_selection=piece_settings.get("isolated_group_selection"))
            detection_left_px, detection_top_px = detection_origin_px
            detection_height_px, detection_width_px = detection_frame.shape[:2]
            annotated_region = annotated_frame[
                detection_top_px:detection_top_px + detection_height_px,
                detection_left_px:detection_left_px + detection_width_px]
            annotated_region[region != 0] = detection[region != 0]
            pieces = [(color, contour + detection_origin_px, center + detection_origin_px)
                      for color, contour, center in pieces]
    if pose is not None:
        camera_mapping.draw_pose_overlay(annotated_frame, board_helpers.BASE_CORNERS, pose, camera_matrix, distortion)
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
                preview_dialog.draw_label(preview, str(corner_id), (x, y))
            preview_dialog.draw_label(preview, f"ID {marker_id}", center)
    rectangle = None
    if field_points is not None:
        field_points.clear()
    if mapping is not None:
        field_centers_px, rectangle = mapping
        rectangle = numpy.asarray(rectangle, dtype=numpy.float32).reshape(-1, 2).copy()
        points = numpy.asarray(field_centers_px, dtype=numpy.float32).reshape(-1, 2).copy()
        if field_points is not None:
            field_points.extend(points)
        if show_fields:
            for index, point in enumerate(points):
                position = tuple(point.round().astype(int))
                color = board_helpers.FIELD_COLOR
                cv2.circle(preview, position, 4, color, 1, cv2.LINE_AA)
                cv2.putText(preview, str(index), (position[0] + 6, position[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.05, color, 3, cv2.LINE_AA)
    observed_positions_m = []
    for _color, _contour, center in pieces:
        observed_position_m = board_helpers.position_on_board(center, pose, camera_matrix, distortion)
        observed_positions_m.append(observed_position_m)
    status = (f" | {contour_count} contours | {axis_count} axes | {len(pieces)} pieces"
              if piece_detection_enabled else "")
    if show_arucos:
        pose_status = "Pose: unavailable" if pose is None else f"Pose RMS: {pose[2]:.1f} px"
        status += f" | {len(matches)} markers | {pose_status}"
    status += " | " + camera_label
    mapping_status = "Board mapped" if mapping is not None else "Board mapping unavailable"
    title = f"Game | Camera: {frame.shape[1]}x{frame.shape[0]} | {mapping_status}{status}"
    if mask_enabled:
        preview = camera_mapping.mask_rectangle(preview, rectangle)
    if detected_piece_views is not None:
        detected_piece_views[:] = [
            board_helpers.PieceView(
                color, numpy.asarray(contour, dtype=numpy.float32).reshape(-1, 2).copy(),
                numpy.asarray(center, dtype=numpy.float32).reshape(2).copy(), position)
            for (color, contour, center), position in zip(pieces, observed_positions_m)
        ]
    projection = board_helpers.BoardProjection(pose, camera_matrix, distortion)
    offset_marker_views = []
    if show_joint_offsets:
        if offset_mapping is None:
            offset_mapping = joint_offsets.OffsetMap(saved_offsets, board_helpers.FIELD_POSITIONS)
        joint_offsets.draw(preview, offset_mapping, projection.preview_at, board_helpers.BOARD_HEIGHT)
        for record in saved_offsets:
            point = projection.preview_at(board_helpers.FIELD_POSITIONS[record["field_id"]])
            if point is not None and (0 <= point[0] < preview.shape[1] and 0 <= point[1] < preview.shape[0]):
                x, y = point.round().astype(int)
                size = board_helpers.OFFSET_MARKER_HALF_SIZE
                cv2.rectangle(preview, (x - size, y - size), (x + size, y + size), (0, 0, 0), cv2.FILLED)
                joint_offsets_text = "(" + ",".join(
                    f"{record['joint_offsets_deg'][joint_name]:.2f}" for joint_name in board_helpers.ARM_JOINTS) + ")"
                preview_dialog.draw_label(preview, joint_offsets_text, (x + size + 5, y - size - 5))
                offset_marker_views.append(board_helpers.OffsetMarker(record, numpy.array([x, y])))
    if offset_markers is not None:
        offset_markers[:] = offset_marker_views
    return preview, title, projection


@dataclasses.dataclass
class _PieceTrack:
    piece: board_helpers.PieceView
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
               disappear_time_seconds, enabled_colors):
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
        return [track.piece for track in self.piece_tracks]


class BoardImagePreview(preview_dialog.ImagePreview):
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
            if numpy.max(numpy.abs(marker.center - point)) <= board_helpers.OFFSET_MARKER_HALF_SIZE + 2:
                selected_marker = marker
                break
        return selected_marker

    def contextMenuEvent(self, event):
        position = self.source_position(event.pos())
        piece = self.piece_at(position)
        self.context_menu.emit(piece, position, event.globalPos())
        event.accept()


class BoardWindow(preview_dialog.PreviewWindow):
    def __init__(self, source, sender, *, settings_path, title="Board"):
        super().__init__(title, settings_path, image=BoardImagePreview(), source=source)
        self.observation_sequence = 0
        self.board_observation_received_timestamp = None
        self.recognition_enabled = True
        self.recognition_resume_cutoff_timestamp = 0.0
        self.piece_tracker = PieceTracker()
        self.piece_detection_settings_at_tracking = None
        self.window_title = title
        self.calibration = camera_calibration.CameraModel()
        self.sender = sender
        tilt_error = self.sender.request_tilt_ranges(board_helpers.TILT_TABLE_HEIGHTS)
        self.detectors = board_helpers.load_detectors()
        self.mapper = camera_mapping.BoardMapping(board_helpers.BOARD_YAML)
        self.set_saved_offsets(board_helpers.load_joint_offsets())
        self.camera_model = None
        self.camera_size = None
        self.last_four_marker_pose = None
        self.last_four_marker_mapping = None
        self.tracking_status = "Pose: waiting | Board: waiting"
        display_state = self.saved_settings.get("display_state", {})
        if not isinstance(display_state, dict):
            display_state = {}
        if "piece_detection_enabled" not in display_state and "show_pieces" in display_state:
            display_state = dict(display_state, piece_detection_enabled=display_state["show_pieces"])
        for name, default in DISPLAY_DEFAULTS.items():
            value = display_state.get(name, default)
            setattr(self, name, value if isinstance(value, bool) else default)
        self.menu_open = False
        self.preview_dirty = False
        self.last_frame_timestamp = time.perf_counter()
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
        ready_message = self.create_controls(piece_settings, piece_message, display_state)
        self.motion_safety_controls = motion_safety_controls.MotionSafetyControls(self.sender, self)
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

    def create_menus(self):
        self.create_file_menu()
        self.create_board_view_menu()

    def create_board_view_menu(self):
        self.create_view_menu((("Always calculate", "always_calculate", None),
                               ("Mask", "mask_enabled", "M"),
                               ("Fields", "show_fields", "F"),
                               ("ArUco markers", "show_arucos", "A"),
                               ("Pieces", "piece_detection_enabled", "P"),
                               ("Piece labels", "show_piece_labels", None),
                               ("Joint offset markers", "show_joint_offsets", "B"),
                               ("FPS", "show_fps", None)))

    def set_recognition_enabled(self, enabled):
        """Keep the preview live while requiring new observations after recognition resumes."""
        if enabled != self.recognition_enabled:
            self.recognition_enabled = enabled
            if enabled:
                self.recognition_resume_cutoff_timestamp = time.monotonic()
            self.board_observation_received_timestamp = None
            self.piece_tracker.reset()
            self.last_four_marker_pose = None
            self.last_four_marker_mapping = None
            self.image.set_targets([], None)
            self.preview_dirty = True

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
            else:  # Without projected fields, order pieces by their image centers.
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
        if self.piece_detection_enabled and self.show_piece_labels and self.image.pieces:
            preview = frame.copy()
            identifiers = self.piece_ids()
            for piece in self.image.pieces:
                identifier = identifiers.get(id(piece))
                if identifier is not None:
                    preview_dialog.draw_label(preview, f"{piece.color[0].lower()}{identifier}", piece.center + [12, -12])
            return preview
        else:  # Piece labels are disabled or there are no observed pieces.
            return frame

    def piece_snapshot(self, selected, pickup_tilt_degrees, *, pieces=None):
        """Use the supplied or displayed detections, with the selected object first."""
        pieces = self.image.pieces if pieces is None else pieces
        if not any(piece is selected for piece in pieces):
            raise ValueError("The selected piece is no longer in the displayed frame.")
        ordered = [selected] + [piece for piece in pieces if piece is not selected]
        snapshot = []
        for piece in ordered:
            if piece.board_position is not None:
                piece_position_m = numpy.asarray(piece.board_position, dtype=float)
                if piece_position_m.shape != (3,) or not numpy.isfinite(piece_position_m).all():
                    raise ValueError("Detected pieces need finite world positions.")
                pickup_position_m = piece_position_m.copy()
                pickup_position_m[2] += board_helpers.PICKUP_HEIGHT
                if piece is selected:
                    piece_tilt_degrees = pickup_tilt_degrees
                else:  # Surrounding pieces use their own table tilt.
                    piece_tilt_degrees = self.sender.choose_tilt_degrees([
                        (pickup_position_m, board_helpers.TILT_TABLE_HEIGHTS[0])])
                joint_offsets_degrees = numpy.round(joint_offsets.interpolate(pickup_position_m, self.offset_mapping), 3)
                snapshot.append((piece, joint_offsets_degrees, piece_tilt_degrees))
        if not snapshot or snapshot[0][0] is not selected:
            raise ValueError("The selected piece needs a valid world position.")
        return snapshot

    def piece_settings(self):
        return self._piece_settings

    def update_menu_state(self):
        """Allow calibration windows to refresh their action states."""

    def on_frame_stepped(self):
        # Recalculate camera geometry for the selected frame after seeking.
        self.last_four_marker_pose = None
        self.last_four_marker_mapping = None
        self.piece_tracker.reset()
        self.preview_dirty = True
        self.tick()

    def on_pause_changed(self, _paused):
        self.last_frame_timestamp = time.perf_counter()
        self.preview_dirty = True
        self.update_menu_state()

    def set_saved_offsets(self, records):
        self.offset_mapping = joint_offsets.OffsetMap(records, board_helpers.FIELD_POSITIONS)
        self.saved_offsets = records
        self.preview_dirty = True

    def track_piece_observations(self, detected_piece_views, piece_settings):
        detection_settings = {
            color: {key: value for key, value in values.items() if key != "tracking_disappear_time_ms"}
            for color, values in piece_settings["colors"].items()
        }
        if detection_settings != self.piece_detection_settings_at_tracking:
            self.piece_tracker.reset()
            self.piece_detection_settings_at_tracking = detection_settings
        enabled_colors = tuple(color for color in piece_settings["colors"]
                               if self.piece_detection_enabled and piece_settings["enabled_colors"].get(color, True))
        isolated_group_selection = piece_settings.get("isolated_group_selection")
        if isolated_group_selection is not None:
            self.piece_tracker.reset()
            enabled_colors = (isolated_group_selection["color"],)
        disappear_time_seconds = (
            piece_settings["colors"][setup.piece_detection.COLORS[0]]["tracking_disappear_time_ms"] / 1000.0)
        tracked_piece_views = self.piece_tracker.update(
            detected_piece_views, observation_sequence=self.sequence,
            observation_timestamp=self.frame_received_timestamp,
            disappear_time_seconds=disappear_time_seconds, enabled_colors=enabled_colors)
        return tracked_piece_views

    def piece_move_parameters(self, piece, *, field_id, pieces=None):
        """Build a complete piece-plan request without starting a robot request."""
        if piece.board_position is None:
            raise ValueError("Piece position unavailable. Keep the ArUco markers visible.")
        pickup_position_m = numpy.asarray(piece.board_position, dtype=float).copy()
        if pickup_position_m.shape != (3,) or not numpy.isfinite(pickup_position_m).all():
            raise ValueError("Cannot move piece: expected three finite world coordinates.")
        pickup_position_m[2] += board_helpers.PICKUP_HEIGHT
        lifted_position_m = pickup_position_m.copy()
        lifted_position_m[2] += board_helpers.LIFT_HEIGHT
        try:
            destination_position_m = board_helpers.FIELD_POSITIONS[field_id].copy()
            destination_position_m[2] += board_helpers.PICKUP_HEIGHT
            lifted_destination_position_m = destination_position_m.copy()
            lifted_destination_position_m[2] += board_helpers.LIFT_HEIGHT
            shared_grasp_tilt_degrees = self.sender.choose_tilt_degrees([
                (pickup_position_m, board_helpers.TILT_TABLE_HEIGHTS[0]),
                (destination_position_m, board_helpers.TILT_TABLE_HEIGHTS[0]),
            ])
            lifted_tilt_degrees = self.sender.choose_tilt_degrees(
                [(lifted_position_m, board_helpers.TILT_TABLE_HEIGHTS[1])],
                preferred_tilt_degrees=shared_grasp_tilt_degrees)
            lifted_destination_tilt_degrees = self.sender.choose_tilt_degrees(
                [(lifted_destination_position_m, board_helpers.TILT_TABLE_HEIGHTS[1])],
                preferred_tilt_degrees=shared_grasp_tilt_degrees)
            destination_offsets_degrees = numpy.round(joint_offsets.interpolate(destination_position_m, self.offset_mapping), 3)
            snapshot = self.piece_snapshot(piece, shared_grasp_tilt_degrees, pieces=pieces)
            pickup_offsets_degrees = numpy.round(joint_offsets.interpolate(pickup_position_m, self.offset_mapping), 3)
        except ValueError as error:
            raise ValueError(f"Cannot move piece: {error}.") from error
        return {
            "pickup_position_m": pickup_position_m,
            "lifted_position_m": lifted_position_m,
            "pickup_tilt_degrees": shared_grasp_tilt_degrees,
            "lifted_tilt_degrees": lifted_tilt_degrees,
            "joint_offsets_degrees": pickup_offsets_degrees,
            "pieces": snapshot,
            "grasp_height": board_helpers.PICKUP_HEIGHT,
            "destination_position_m": destination_position_m,
            "lifted_destination_position_m": lifted_destination_position_m,
            "destination_tilt_degrees": shared_grasp_tilt_degrees,
            "lifted_destination_tilt_degrees": lifted_destination_tilt_degrees,
            "destination_joint_offsets_degrees": destination_offsets_degrees,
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
            previous_tilt_range_tables = self.sender.tilt_range_tables
            message = self.sender.process_ros_events()
            if self.sender.tilt_range_tables is not previous_tilt_range_tables:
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
                    frame_size = (self.frame.shape[1], self.frame.shape[0])
                    if self.camera_size != frame_size:
                        self.last_four_marker_pose = None
                        self.last_four_marker_mapping = None
                        self.piece_tracker.reset()
                        self.camera_model = self.calibration.for_size(frame_size)
                        self.camera_size = frame_size
                        print(f"{self.calibration.description} for {frame_size[0]}x{frame_size[1]} frames.")
                    if (self.recognition_enabled and self.frame_received_timestamp is not None
                            and self.frame_received_timestamp > self.recognition_resume_cutoff_timestamp):
                        detected_piece_views = []
                        markers = []
                        field_centers_px = []
                        marker_frame = self.frame_crop.extract(self.frame)
                        crop_matches = board_helpers.detect_markers(marker_frame, self.detectors)
                        matches = [(dictionary_name, marker_id, self.frame_crop.to_source_points(corners))
                                   for dictionary_name, marker_id, corners in crop_matches]
                        marker_count = len({marker_id for _name, marker_id, _corners in matches if marker_id in board_helpers.ARUCOS})
                        has_four_markers = marker_count >= 4
                        if not has_four_markers and self.last_four_marker_pose is not None:
                            pose = self.last_four_marker_pose
                            pose_source = "stored"
                        else:  # Recalculate the pose from the currently available markers.
                            pose = board_helpers.estimate_pose(matches, *self.camera_model)
                            pose_source = "recalculated" if pose is not None else "recalculated (unavailable)"
                            if has_four_markers and pose is not None:
                                self.last_four_marker_pose = pose
                        if not has_four_markers and self.last_four_marker_mapping is not None:
                            mapping = self.last_four_marker_mapping
                            mapping_source = "stored"
                        else:  # Recalculate the board mapping from the available markers.
                            mapping = self.mapper.map_to_frame(matches)
                            mapping_source = "recalculated" if mapping is not None else "recalculated (unavailable)"
                            if has_four_markers and mapping is not None:
                                self.last_four_marker_mapping = mapping
                        if (self.frame_crop.bounds_px is None and has_four_markers
                                and pose is not None and mapping is not None):
                            marker_corners_px = [corners for _dictionary_name, marker_id, corners in matches
                                                 if marker_id in board_helpers.ARUCOS]
                            self.frame_crop.establish(self.frame, mapping[1], marker_corners_px)
                        self.tracking_status = (f"Pose: {pose_source} | Board: {mapping_source} | "
                                                f"Markers: {marker_count}/4")
                        piece_settings = self.piece_settings()
                        preview, title, projection = make_preview(
                            self.frame, matches, *self.camera_model, pose=pose, mapping=mapping,
                            mask_enabled=self.mask_enabled, show_fields=self.show_fields,
                            show_arucos=self.show_arucos, piece_detection_enabled=self.piece_detection_enabled,
                            detected_piece_views=detected_piece_views, saved_offsets=self.saved_offsets, offset_markers=markers,
                            offset_mapping=self.offset_mapping, field_points=field_centers_px, camera_label=self.calibration.description,
                            piece_settings=piece_settings, show_joint_offsets=self.show_joint_offsets,
                            frame_crop=self.frame_crop)
                        tracked_piece_views = self.track_piece_observations(detected_piece_views, piece_settings)
                        if piece_settings["display_elements"]["tracked_base_centers"]:
                            for piece in tracked_piece_views:
                                center_px = tuple(int(round(coordinate)) for coordinate in piece.center)
                                cv2.circle(preview, center_px, 9, (0, 0, 0), 4, cv2.LINE_AA)
                                cv2.circle(preview, center_px, 9, setup.piece_detection.COLOR_BGR[piece.color], 2, cv2.LINE_AA)
                        self.draw_robot_overlay(preview, projection)
                        if self.show_fps:
                            crop_left_px, crop_top_px = self.frame_crop.origin_px
                            preview_dialog.draw_label(preview, f"FPS: {0.0 if self.paused else self.fps:.1f}",
                                                      (crop_left_px + 10, crop_top_px + 30))
                        self.image.set_targets(tracked_piece_views, projection, markers, field_centers_px)
                        self.show_frame(preview)
                        self.observation_sequence = self.sequence
                        self.board_observation_received_timestamp = self.frame_received_timestamp
                        self.setWindowTitle(f"{self.window_title}{title.removeprefix('Game')} | {self.tracking_status}")
                    else:  # Keep showing current frames without turning them into board observations.
                        preview = self.frame.copy()
                        if self.show_fps:
                            crop_left_px, crop_top_px = self.frame_crop.origin_px
                            preview_dialog.draw_label(preview, f"FPS: {0.0 if self.paused else self.fps:.1f}",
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
        piece_settings = self.piece_settings()
        self.saved_settings["display_state"] = {
            **{name: getattr(self, name) for name in DISPLAY_DEFAULTS},
            "display_elements": piece_settings["display_elements"],
            "blend_percents": piece_settings["blend_percents"],
            "active_color": piece_settings["active_color"],
            "enabled_colors": piece_settings["enabled_colors"],
        }
        super().closeEvent(event)
