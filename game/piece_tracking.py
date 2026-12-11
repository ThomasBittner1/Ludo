"""Match piece detections across camera observations and retain brief losses."""

import dataclasses

import numpy
import scipy.optimize

import board_helpers
import helpers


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
