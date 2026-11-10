"""Show the camera and label only the ArUco markers recorded in captures/board.json."""

import json
import sys
from pathlib import Path

import cv2

CAMERA_INDEX = 4
BOARD_JSON = Path(__file__).resolve().parent / "captures" / "board.json"
WINDOW_NAME = "Game - saved ArUco markers"

BASE_FRONT = 0.02325
BASE_BACK = -0.02325
BASE_LEFT = 0.01425
BASE_RIGHT = -0.01425
BOARD_HEIGHT = 0.001

# left and right are in robot arm space (opposite to us)
ARUCOS = {43: [(BASE_LEFT + 0.092, BASE_FRONT + 0.056, BOARD_HEIGHT), # left closer
               (BASE_LEFT + 0.115, BASE_FRONT + 0.056, BOARD_HEIGHT),
               (BASE_LEFT + 0.115, BASE_FRONT + 0.033, BOARD_HEIGHT),
               (BASE_LEFT + 0.092, BASE_FRONT + 0.033, BOARD_HEIGHT)],
          44: [(BASE_RIGHT - 0.111, BASE_FRONT + 0.052, BOARD_HEIGHT), # right closer
               (BASE_RIGHT - 0.088, BASE_FRONT + 0.052, BOARD_HEIGHT),
               (BASE_RIGHT - 0.088, BASE_FRONT + 0.029, BOARD_HEIGHT),
               (BASE_RIGHT - 0.111, BASE_FRONT + 0.029, BOARD_HEIGHT)],
          42: [(BASE_LEFT + 0.089, BASE_FRONT + 0.287, BOARD_HEIGHT), # left further
               (BASE_LEFT + 0.112, BASE_FRONT + 0.287, BOARD_HEIGHT),
               (BASE_LEFT + 0.112, BASE_FRONT + 0.264, BOARD_HEIGHT),
               (BASE_LEFT + 0.098, BASE_FRONT + 0.264, BOARD_HEIGHT)],
          41: [(BASE_RIGHT - 0.112, BASE_FRONT + 0.271, BOARD_HEIGHT), # right further
               (BASE_RIGHT - 0.089, BASE_FRONT + 0.271, BOARD_HEIGHT),
               (BASE_RIGHT - 0.089, BASE_FRONT + 0.247, BOARD_HEIGHT),
               (BASE_RIGHT - 0.112, BASE_FRONT + 0.247, BOARD_HEIGHT)]}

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


def make_preview(frame, matches):
    # Match the mirrored image used by capture_board.py and annotate_board.py.
    # Recognition happens on the original frame so marker bit patterns aren't reflected.
    preview = cv2.resize(cv2.flip(frame, 1), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    scale_x, scale_y = preview.shape[1] / frame.shape[1], preview.shape[0] / frame.shape[0]
    for _name, marker_id, corners in matches:
        points = corners.reshape(4, 2).copy()
        points[:, 0] = (frame.shape[1] - 1 - points[:, 0] + 0.5) * scale_x - 0.5
        points[:, 1] = (points[:, 1] + 0.5) * scale_y - 0.5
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
    draw_label(preview, f"Q: quit | Saved markers found: {len(matches)}", (10, 24))
    return preview


def main():
    detectors = load_detectors()
    for name, _detector, ids in detectors:
        print(f"Looking for {name} IDs: {', '.join(map(str, sorted(ids)))}")
    source = cv2.VideoCapture(CAMERA_INDEX)
    try:
        if not source.isOpened():
            raise RuntimeError(f"Could not open camera {CAMERA_INDEX}.")
        source.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        source.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        while True:
            success, frame = source.read()
            if not success:
                print("Could not read a frame from the camera.", file=sys.stderr)
                break
            cv2.imshow(WINDOW_NAME, make_preview(frame, detect_markers(frame, detectors)))
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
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
