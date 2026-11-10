import sys
import time
import pathlib
import cv2

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import iphone_camera

WINDOW_NAME = "Record Image"
OUTPUT_DIR = pathlib.Path(__file__).resolve().parents[1] / "captures"
ARUCO_DICTIONARIES = (
    "DICT_5X5_50",
)


def detect_markers(frame, detectors):
    # Detect before mirroring: a reflected marker generally has a different bit pattern.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    markers = []
    for name, detector in detectors:
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None:
            continue
        for points, marker_id in zip(corners, ids.flatten()):
            center = points.reshape(4, 2).mean(axis=0)
            # Several dictionary sizes share the same marker. Keep one outline,
            # but report every dictionary/ID match rather than picking one arbitrarily.
            marker = next((item for item in markers if cv2.norm(item["center"] - center) < 6), None)
            if marker is None:
                marker = {"corners": points, "center": center, "matches": []}
                markers.append(marker)
            marker["matches"].append((name, int(marker_id)))
    return markers


def draw_label(image, label, position, scale=0.55, color=(0, 255, 255)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
    x = max(3, min(int(position[0]), image.shape[1] - text_width - 4))
    y = max(text_height + 3, min(int(position[1]), image.shape[0] - baseline - 4))
    cv2.rectangle(image, (x - 3, y - text_height - 3),
                  (x + text_width + 3, y + baseline + 3), (0, 0, 0), -1)
    cv2.putText(image, label, (x, y), font, scale, color, 1, cv2.LINE_AA)


def draw_markers(preview, markers, source_shape=None):
    height, width = preview.shape[:2]
    source_height, source_width = (source_shape or preview.shape)[:2]
    for marker in markers:
        corners = marker["corners"].copy()
        corners[..., 0] = (source_width - 1 - corners[..., 0] + 0.5) * width / source_width - 0.5
        corners[..., 1] = (corners[..., 1] + 0.5) * height / source_height - 0.5
        points = corners.reshape(4, 2)
        cv2.polylines(preview, [points.round().astype("int32")], True, (0, 255, 0), 2, cv2.LINE_AA)
        center = points.mean(axis=0)
        for corner_id, point in enumerate(points):
            location = tuple(int(round(value)) for value in point)
            cv2.circle(preview, location, 6, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(preview, location, 4, (255, 255, 0), -1, cv2.LINE_AA)
            # Preserve the detector's corner indices even though the preview is mirrored.
            x = location[0] + 10 if point[0] >= center[0] else location[0] - 22
            y = location[1] + 24 if point[1] >= center[1] else location[1] - 10
            draw_label(preview, str(corner_id), (x, y), scale=0.6)
        labels = [f"ID {marker_id}: {name}" for name, marker_id in marker["matches"]]
        top = int(points[:, 1].min()) - 36 - 24 * (len(labels) - 1)
        if top < 65:
            top = int(points[:, 1].max()) + 48
        top = max(20, min(top, height - 10 - 24 * (len(labels) - 1)))
        for index, label in enumerate(labels):
            draw_label(preview, label, (points[:, 0].min(), top + index * 24))


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / "board.png"
    detectors = [
        (name, cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))))
        for name in ARUCO_DICTIONARIES if hasattr(cv2.aruco, name)
    ]
    reported = set()
    print(f"Scanning {len(detectors)} ArUco/AprilTag dictionaries.")

    iphone_camera._configure_preview_fonts()
    try:
        with iphone_camera.IPhoneCamera() as cap:
            sequence = 0
            deadline = time.monotonic() + iphone_camera.STARTUP_TIMEOUT
            while True:
                loop_start_time = time.perf_counter()
                sample = cap.latest(after_sequence=sequence, timeout=0.05)
                if sample is None:
                    error = cap.stats()["last_error"]
                    if error == "HTTP 401":
                        raise RuntimeError("HTTP 401: check credentials in iphone_camera.py")
                    if sequence == 0 and time.monotonic() >= deadline:
                        raise RuntimeError(f"No iPhone camera frame: {error or 'stream stalled'}")
                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                        break
                    continue
                sequence, frame = sample.sequence, sample.image

                markers = detect_markers(frame, detectors)
                # Draw overlays after resizing so text and corner labels stay crisp.
                preview = cv2.resize(cv2.flip(frame, 1), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                draw_markers(preview, markers, frame.shape)
                for marker in markers:
                    for name, marker_id in marker["matches"]:
                        if (name, marker_id) not in reported:
                            print(f"Detected ID {marker_id}: {name}")
                            reported.add((name, marker_id))
                draw_label(preview, "SPACE: save image | Q: quit", (10, 20), color=(0, 255, 0))
                draw_label(preview, f"Markers: {len(markers)} | Dictionaries: {len(detectors)}",
                           (10, 44), color=(0, 255, 0))
                elapsed_ms = (time.perf_counter() - loop_start_time) * 1000.0
                elapsed_text = f"{elapsed_ms:.1f} ms"
                (text_width, _), _ = cv2.getTextSize(elapsed_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                draw_label(preview, elapsed_text, (preview.shape[1] - text_width - 10, 20), color=(255, 255, 255))
                cv2.imshow(WINDOW_NAME, preview)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if key == ord(" "):
                    save_img = cv2.flip(frame, 1)
                    cv2.imwrite(str(output_path), save_img)
                    print(f"Saved {output_path}")
                    break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
