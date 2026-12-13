"""Local snapshot of the calibration tool's saved-marker detection."""

import cv2

import yaml_helpers


def load_detectors(path):
    board_configuration = yaml_helpers.load(path)
    markers = board_configuration.get("robot_coordinates", board_configuration).get("aruco_markers")
    if not isinstance(markers, list) or not markers:
        raise ValueError(f"No saved ArUco markers in {path}.")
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
