"""Show saved ArUco markers, the robot origin axes, and the base outline."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import board_mapping
import detect_pieces

CAMERA_INDEX = 4
BOARD_JSON = Path(__file__).resolve().parent / "captures" / "board.json"
CALIBRATION_JSON = None # Path(__file__).resolve().parent / "calibration" / "camera.json"
WINDOW_NAME = "Game - saved ArUco markers"
AXIS_LENGTH = 0.05  # metres, like the coordinates in ARUCOS

BASE_FRONT = 0.02325
BASE_BACK = -0.02325
BASE_LEFT = 0.01425
BASE_RIGHT = -0.01425
BOARD_HEIGHT = 0.001

# left and right are in robot arm space (opposite to us)
ARUCOS = {44: [(BASE_LEFT + 0.092, BASE_FRONT + 0.056, BOARD_HEIGHT), # left closer
               (BASE_LEFT + 0.115, BASE_FRONT + 0.056, BOARD_HEIGHT),
               (BASE_LEFT + 0.115, BASE_FRONT + 0.033, BOARD_HEIGHT),
               (BASE_LEFT + 0.092, BASE_FRONT + 0.033, BOARD_HEIGHT)],
          43: [(BASE_RIGHT - 0.111, BASE_FRONT + 0.052, BOARD_HEIGHT), # right closer
               (BASE_RIGHT - 0.088, BASE_FRONT + 0.052, BOARD_HEIGHT),
               (BASE_RIGHT - 0.088, BASE_FRONT + 0.029, BOARD_HEIGHT),
               (BASE_RIGHT - 0.111, BASE_FRONT + 0.029, BOARD_HEIGHT)],
          42: [(BASE_LEFT + 0.088, BASE_FRONT + 0.287, BOARD_HEIGHT), # left further
               (BASE_LEFT + 0.112, BASE_FRONT + 0.287, BOARD_HEIGHT),
               (BASE_LEFT + 0.112, BASE_FRONT + 0.264, BOARD_HEIGHT),
               (BASE_LEFT + 0.088, BASE_FRONT + 0.264, BOARD_HEIGHT)],
          41: [(BASE_RIGHT - 0.112, BASE_FRONT + 0.271, BOARD_HEIGHT), # right further
               (BASE_RIGHT - 0.089, BASE_FRONT + 0.271, BOARD_HEIGHT),
               (BASE_RIGHT - 0.089, BASE_FRONT + 0.247, BOARD_HEIGHT),
               (BASE_RIGHT - 0.112, BASE_FRONT + 0.247, BOARD_HEIGHT)]}



def load_camera_model(image_size, path=CALIBRATION_JSON):
    width, height = image_size
    if path is None or not path.is_file():
        # Approximation until this camera has been calibrated at the capture resolution.
        focal_length = float(max(width, height))
        matrix = np.array([[focal_length, 0, (width - 1) / 2],
                           [0, focal_length, (height - 1) / 2],
                           [0, 0, 1]], dtype=np.float64)
        return matrix, np.zeros(5), True

    # JSON keys: camera_matrix, distortion_coefficients, image_size: [width, height].
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
        distortion = np.asarray(data["distortion_coefficients"], dtype=np.float64).ravel()
        calibration_size = np.asarray(data["image_size"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid camera calibration in {path}.") from error
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all()
            or calibration_size.shape != (2,) or not np.isfinite(calibration_size).all()
            or np.any(calibration_size <= 0)):
        raise ValueError(f"Invalid camera calibration in {path}.")
    matrix = matrix.copy()
    if data.get("image_mirrored", False):
        # Calibration used a horizontal flip; detection uses the original image.
        matrix[0, 2] = calibration_size[0] - 1 - matrix[0, 2]
        distortion = distortion.copy()
        distortion[3] *= -1  # Horizontal tangential distortion (p2).
    matrix[0, :] *= width / calibration_size[0]
    matrix[1, :] *= height / calibration_size[1]
    return matrix, distortion, False


def estimate_pose(matches, camera_matrix, distortion):
    # Each ARUCOS entry follows the detector's corner order (0, 1, 2, 3).
    known = [(ARUCOS[marker_id], corners) for _name, marker_id, corners in matches
             if marker_id in ARUCOS]
    if not known:
        return None
    object_points = np.concatenate([np.asarray(points, dtype=np.float64) for points, _ in known])
    image_points = np.concatenate([corners.reshape(4, 2) for _, corners in known]).astype(np.float64)
    try:
        success, rotation, translation = cv2.solvePnP(
            object_points, image_points, camera_matrix, distortion, flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error:
        return None
    if not success or not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        return None
    rotation_matrix, _ = cv2.Rodrigues(rotation)
    if np.any((object_points @ rotation_matrix.T + translation.reshape(1, 3))[:, 2] <= 0):
        return None
    projected, _ = cv2.projectPoints(object_points, rotation, translation, camera_matrix, distortion)
    error = np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - image_points) ** 2, axis=1)))
    return rotation, translation, float(error)


def draw_pose_overlay(image, pose, camera_matrix, distortion):
    rotation, translation, _error = pose
    rectangle = np.array([(BASE_LEFT, BASE_FRONT, 0), (BASE_RIGHT, BASE_FRONT, 0),
                          (BASE_RIGHT, BASE_BACK, 0), (BASE_LEFT, BASE_BACK, 0)], dtype=np.float64)
    # Skip the overlay if the base or any axis endpoint is behind the camera.
    axes = np.array([(0, 0, 0), (AXIS_LENGTH, 0, 0), (0, AXIS_LENGTH, 0),
                     (0, 0, AXIS_LENGTH)], dtype=np.float64)
    rotation_matrix, _ = cv2.Rodrigues(rotation)
    if np.any((np.vstack((rectangle, axes)) @ rotation_matrix.T + translation.reshape(1, 3))[:, 2] <= 0):
        return
    points, _ = cv2.projectPoints(rectangle, rotation, translation, camera_matrix, distortion)
    cv2.polylines(image, [points.reshape(4, 2).round().astype(np.int32)],
                  True, (0, 255, 255), 3, cv2.LINE_AA)
    cv2.drawFrameAxes(image, camera_matrix, distortion, rotation, translation, AXIS_LENGTH, 3)


def load_detectors(path=BOARD_JSON):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    markers = data.get("aruco_markers") if isinstance(data, dict) else None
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
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.6
    (width, height), baseline = cv2.getTextSize(text, font, scale, 1)
    x = max(3, min(int(position[0]), image.shape[1] - width - 4))
    y = max(height + 3, min(int(position[1]), image.shape[0] - baseline - 4))
    cv2.rectangle(image, (x - 3, y - height - 3), (x + width + 3, y + baseline + 3), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), font, scale, (0, 255, 255), 1, cv2.LINE_AA)


def preview_points(points, frame, preview):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2).copy()
    scale_x, scale_y = preview.shape[1] / frame.shape[1], preview.shape[0] / frame.shape[0]
    points[:, 0] = (frame.shape[1] - 1 - points[:, 0] + 0.5) * scale_x - 0.5
    points[:, 1] = (points[:, 1] + 0.5) * scale_y - 0.5
    return points


def make_preview(frame, matches, mapper, camera_matrix, distortion, approximate=False,
                 *, mask_enabled=True, show_fields=True, show_arucos=True, scaled=False,
                 show_pieces=True):
    mapping = mapper.map_to_frame(matches)
    pieces = (detect_pieces.detect_pieces(frame, mapping[1] if mapping is not None else None, ['blue'])
              if show_pieces else [])
    pose = estimate_pose(matches, camera_matrix, distortion) if show_arucos else None
    annotated = frame.copy()
    if pose is not None:
        draw_pose_overlay(annotated, pose, camera_matrix, distortion)
    # Match the mirrored image used by capture_board.py and annotate_board.py.
    # Recognition happens on the original frame so marker bit patterns aren't reflected.
    preview = cv2.flip(annotated, 1)
    if scaled:
        preview_scale = min(1.0, 960 / frame.shape[1])
        preview = cv2.resize(preview, None, fx=preview_scale, fy=preview_scale,
                             interpolation=cv2.INTER_AREA)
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
    if mapping is not None:
        fields, rectangle = mapping
        rectangle = preview_points(rectangle, frame, preview)
        if show_fields:
            for index, point in enumerate(preview_points(fields, frame, preview)):
                position = tuple(point.round().astype(int))
                cv2.circle(preview, position, 4, (0, 255, 0), 1, cv2.LINE_AA)
                cv2.putText(preview, str(index), (position[0] + 6, position[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1, cv2.LINE_AA)
    for piece in pieces:
        contour = preview_points(piece.contour, frame, preview).round().astype(np.int32)
        cv2.polylines(preview, [contour], True, (0, 255, 0), 1, cv2.LINE_AA)
        center = preview_points([piece.center], frame, preview)[0].round().astype(int)
        position = tuple(center)
        cv2.circle(preview, position, 6, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(preview, position, 4, (255, 255, 255), -1, cv2.LINE_AA)
    status = f" | {len(pieces)} pieces" if show_pieces else ""
    if show_arucos:
        pose_status = "Pose: unavailable" if pose is None else f"Pose RMS: {pose[2]:.1f} px"
        status += f" | {len(matches)} markers | {pose_status}"
    if approximate:
        status += " | Approximate camera"
    else:
        status += " | Calibrated camera"
    mapping_status = "Board mapped" if mapping is not None else "Board mapping unavailable"
    title = (f"Game | {mapping_status}{status} | M: mask {'on' if mask_enabled else 'off'}"
             f" | F: fields {'on' if show_fields else 'off'}"
             f" | A: ArUco/pose {'on' if show_arucos else 'off'}"
             f" | P: pieces {'on' if show_pieces else 'off'}"
             f" | T: scaled {'on' if scaled else 'off'} | Q: quit")
    if mask_enabled:
        preview = board_mapping.mask_rectangle(preview, rectangle)
    return preview, title


def main():
    detectors = load_detectors()
    mapper = board_mapping.BoardMapping(BOARD_JSON)
    for name, _detector, ids in detectors:
        print(f"Looking for {name} IDs: {', '.join(map(str, sorted(ids)))}")
    source = cv2.VideoCapture(CAMERA_INDEX)
    try:
        if not source.isOpened():
            raise RuntimeError(f"Could not open camera {CAMERA_INDEX}.")
        capture_size = (1920, 1080)
        if CALIBRATION_JSON is not None and CALIBRATION_JSON.is_file():
            capture_size = json.loads(CALIBRATION_JSON.read_text(encoding="utf-8"))["image_size"]
        source.set(cv2.CAP_PROP_FRAME_WIDTH, capture_size[0])
        source.set(cv2.CAP_PROP_FRAME_HEIGHT, capture_size[1])
        camera_model = None
        mask_enabled, show_fields, show_arucos = True, True, True
        show_pieces = True
        scaled = False
        last_frame_time = time.perf_counter()
        fps = 0.0
        while True:
            success, frame = source.read()
            if not success:
                print("Could not read a frame from the camera.", file=sys.stderr)
                break
            if camera_model is None:
                camera_model = load_camera_model((frame.shape[1], frame.shape[0]))
                if CALIBRATION_JSON is None:
                    print("Camera calibration disabled; using approximate camera intrinsics.", file=sys.stderr)
                elif camera_model[2]:
                    print(f"No calibration at {CALIBRATION_JSON}; using approximate camera intrinsics.",
                          file=sys.stderr)
                else:
                    print(f"Loaded camera calibration from {CALIBRATION_JSON} "
                          f"for {frame.shape[1]}x{frame.shape[0]} frames.")
            preview, title = make_preview(frame, detect_markers(frame, detectors),
                                          mapper, *camera_model, mask_enabled=mask_enabled,
                                          show_fields=show_fields, show_arucos=show_arucos,
                                          scaled=scaled, show_pieces=show_pieces)
            now = time.perf_counter()
            frame_fps = 1.0 / max(now - last_frame_time, 1e-9)
            fps = frame_fps if fps == 0 else 0.9 * fps + 0.1 * frame_fps
            last_frame_time = now
            preview = cv2.copyMakeBorder(preview, 80, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            legend = (
                f"FPS: {fps:.1f} | T: scaled preview ({'on' if scaled else 'off'})",
                f"M: mask ({'on' if mask_enabled else 'off'}) | "
                f"F: field circles + IDs ({'on' if show_fields else 'off'})",
                f"A: ArUco + pose ({'on' if show_arucos else 'off'}) | "
                f"P: pieces ({'on' if show_pieces else 'off'}) | Q / Esc: quit",
            )
            for index, text in enumerate(legend):
                cv2.putText(preview, text, (10, 23 + 24 * index), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, preview)
            cv2.setWindowTitle(WINDOW_NAME, title)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("m"), ord("M")):
                mask_enabled = not mask_enabled
            elif key in (ord("f"), ord("F")):
                show_fields = not show_fields
            elif key in (ord("a"), ord("A")):
                show_arucos = not show_arucos
            elif key in (ord("t"), ord("T")):
                scaled = not scaled
            elif key in (ord("p"), ord("P")):
                show_pieces = not show_pieces
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
