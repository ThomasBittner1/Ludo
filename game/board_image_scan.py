"""Mark saved board images with nonzero piece counts other than four."""

import copy
import pathlib

import cv2
from PyQt5 import QtCore

import board_helpers
import camera_mapping
import setup.piece_detection


class BadCountScanThread(QtCore.QThread):
    image_processed = QtCore.pyqtSignal(int, object, bool)

    def __init__(self, image_paths, color_settings, board_configuration_path,
                 expected_piece_count=4, parent=None):
        super().__init__(parent)
        self.image_paths = list(image_paths)
        self.color_settings = copy.deepcopy(color_settings)
        self.board_configuration_path = pathlib.Path(board_configuration_path)
        self.expected_piece_count = expected_piece_count
        self.processed_image_counter = 0
        self.key_image_paths = set()
        self.skipped_image_errors_by_path = {}
        self.scan_error = None
        self.scan_was_cancelled = False

    def count_image_pieces(self, image_path, mapper, detectors):
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Cannot decode image: {image_path}")
        marker_matches = board_helpers.detect_markers(frame, detectors)
        board_mapping = mapper.map_to_frame(marker_matches)
        if board_mapping is None:
            raise ValueError("Board mapping unavailable: saved ArUco markers are needed.")
        detection_region = camera_mapping.create_piece_detection_region(
            frame.shape, board_mapping[1], marker_matches)
        _preview_frame, detected_pieces, _contour_count, _axis_count = setup.piece_detection.detection_preview(
            frame, self.color_settings, region=detection_region, field_centers_px=board_mapping[0],
            display_elements={key: False for key, _label in setup.piece_detection.DISPLAY_ELEMENTS},
            blend_percents={color: 0 for color in setup.piece_detection.COLORS})
        piece_counts_by_color = {
            color: sum(piece[0] == color for piece in detected_pieces)
            for color in setup.piece_detection.COLORS}
        return piece_counts_by_color

    def run(self):
        try:
            mapper = camera_mapping.BoardMapping(self.board_configuration_path)
            detectors = board_helpers.load_detectors(self.board_configuration_path)
            while self.processed_image_counter < len(self.image_paths) and not self.isInterruptionRequested():
                image_path = self.image_paths[self.processed_image_counter]
                has_bad_piece_count = False
                try:
                    piece_counts_by_color = self.count_image_pieces(image_path, mapper, detectors)
                except (OSError, ValueError, RuntimeError, cv2.error) as error:
                    self.skipped_image_errors_by_path[image_path] = str(error)
                else:  # Zero pieces is allowed; any visible color should have four pieces.
                    has_bad_piece_count = any(
                        piece_count > 0 and piece_count != self.expected_piece_count
                        for piece_count in piece_counts_by_color.values())
                    if has_bad_piece_count:
                        self.key_image_paths.add(image_path)
                self.processed_image_counter += 1
                self.image_processed.emit(self.processed_image_counter, image_path, has_bad_piece_count)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.scan_error = str(error)
        finally:
            self.scan_was_cancelled = self.isInterruptionRequested()
