import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np


record_file = "recording_0.mp4"
do_record = False
play_from_recording = False
CAMERA_INDEX = 4

RECTIFIED_JSON = Path(__file__).resolve().parent / "captures" / "rectified.json"
RECTIFIED_IMAGE = RECTIFIED_JSON.with_suffix(".png")
MATCH_DISTANCE_PX = 25.0
RANSAC_THRESHOLD_PX = 4.0


def detect_circles(gray):
    blurred = cv2.GaussianBlur(gray, (9, 9), 2.0)
    return cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT,
        dp=1.2, minDist=30, param1=80, param2=28,
        minRadius=5, maxRadius=30,
    )


class BoardHomography:
    """Match unordered circles to numbered fields; map camera pixels to board cm."""

    def __init__(self, json_path=RECTIFIED_JSON, image_path=RECTIFIED_IMAGE):
        with Path(json_path).open("r", encoding="utf-8") as file:
            data = json.load(file)
        self.fields_cm = np.asarray(data["field_points"], dtype=np.float32)
        self.corners_cm = np.asarray(data["rectangle_points"], dtype=np.float32)
        if (
            self.corners_cm.shape != (4, 2)
            or self.fields_cm.ndim != 2
            or self.fields_cm.shape[1] != 2
            or len(self.fields_cm) < 4
            or not np.isfinite(self.fields_cm).all()
            or not np.isfinite(self.corners_cm).all()
        ):
            raise ValueError("rectified.json needs four board corners and at least four field points in cm.")
        self.board_area = abs(cv2.contourArea(self.corners_cm))
        if self.board_area <= 0:
            raise ValueError("rectified.json board corners must enclose a nonzero area.")

        reference = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if reference is None:
            raise FileNotFoundError(f"Could not open the board reference: {image_path}")
        height, width = reference.shape
        reference_corners = np.float32(
            [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]
        )
        reference_to_cm = cv2.getPerspectiveTransform(reference_corners, self.corners_cm)
        self.orb = cv2.ORB_create(nfeatures=3000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.references = []
        # capture_board mirrors the saved board; the live camera may be unmirrored.
        for mirrored in (False, True):
            image = cv2.flip(reference, 1) if mirrored else reference
            keypoints, descriptors = self.orb.detectAndCompute(image, None)
            if descriptors is None:
                continue
            points = np.float32([keypoint.pt for keypoint in keypoints])
            if mirrored:
                points[:, 0] = (width - 1) - points[:, 0]
            points_cm = cv2.perspectiveTransform(points[None], reference_to_cm)[0]
            self.references.append((points_cm, descriptors))
        if not self.references:
            raise ValueError("rectified.png has too few image features to locate the board.")

        self.minimum_matches = min(8, len(self.fields_cm))
        self.homography = None
        self.matched_fields = []

    def valid_projection(self, board_to_camera, image_shape):
        if board_to_camera is None or not np.isfinite(board_to_camera).all():
            return False
        denominator = self.corners_cm @ board_to_camera[2, :2] + board_to_camera[2, 2]
        if not (np.all(denominator > 1e-6) or np.all(denominator < -1e-6)):
            return False
        corners = cv2.perspectiveTransform(self.corners_cm[None], board_to_camera)[0]
        if not np.isfinite(corners).all() or not cv2.isContourConvex(corners):
            return False
        area = abs(cv2.contourArea(corners))
        return 1000 < area < image_shape[0] * image_shape[1] * 4

    def image_seed(self, gray):
        scale = min(1.0, 960.0 / max(gray.shape))
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        keypoints, descriptors = self.orb.detectAndCompute(small, None)
        if descriptors is None or len(descriptors) < 2:
            return None
        camera_points = np.float32([keypoint.pt for keypoint in keypoints]) / scale
        best_seed = None
        best_count = 0
        for reference_points, reference_descriptors in self.references:
            neighbors = self.matcher.knnMatch(reference_descriptors, descriptors, k=2)
            candidates = [
                pair[0] for pair in neighbors
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
            ]
            # Each image feature may supply only one correspondence.
            good = []
            used = set()
            for match in sorted(candidates, key=lambda match: match.distance):
                if match.trainIdx not in used:
                    good.append(match)
                    used.add(match.trainIdx)
            if len(good) < 12:
                continue
            source = reference_points[[match.queryIdx for match in good]]
            target = camera_points[[match.trainIdx for match in good]]
            seed, mask = cv2.findHomography(source, target, cv2.RANSAC, 5.0)
            if mask is None or not self.valid_projection(seed, gray.shape):
                continue
            inliers = mask.ravel().astype(bool)
            count = int(inliers.sum())
            if count < 12 or count < 0.35 * len(good):
                continue
            coverage = cv2.contourArea(cv2.convexHull(source[inliers]))
            if coverage < 0.15 * self.board_area:
                continue
            if count > best_count:
                best_count = count
                best_seed = seed
        return best_seed

    def match_circles(self, board_to_camera, centers):
        predicted = cv2.perspectiveTransform(self.fields_cm[None], board_to_camera)[0]
        distances = np.linalg.norm(predicted[:, None] - centers[None, :], axis=2)
        spacing = np.linalg.norm(predicted[:, None] - predicted[None, :], axis=2)
        np.fill_diagonal(spacing, np.inf)
        gates = np.minimum(MATCH_DISTANCE_PX, 0.4 * spacing.min(axis=1))
        circle_ids = distances.argmin(axis=1)
        field_ids = np.arange(len(predicted))
        # Mutual nearest neighbors prevent a circle being assigned to two fields.
        accepted = (
            (distances[field_ids, circle_ids] <= gates)
            & (distances.argmin(axis=0)[circle_ids] == field_ids)
        )
        return field_ids[accepted], circle_ids[accepted]

    def estimate(self, gray, circles):
        if circles is None or len(circles[0]) < self.minimum_matches:
            return None
        centers = np.asarray(circles[0, :, :2], dtype=np.float32)
        board_to_camera = self.image_seed(gray)
        if board_to_camera is None:
            return None

        # The image features seed the pairing; the final fit uses only Hough centers.
        for _ in range(2):
            field_ids, circle_ids = self.match_circles(board_to_camera, centers)
            if len(field_ids) < self.minimum_matches:
                return None
            fitted, mask = cv2.findHomography(
                self.fields_cm[field_ids], centers[circle_ids],
                cv2.RANSAC, RANSAC_THRESHOLD_PX,
            )
            if mask is None or not self.valid_projection(fitted, gray.shape):
                return None
            inliers = mask.ravel().astype(bool)
            if inliers.sum() < self.minimum_matches or inliers.mean() < 0.6:
                return None
            coverage = cv2.contourArea(cv2.convexHull(self.fields_cm[field_ids[inliers]]))
            if coverage < 0.15 * self.board_area:
                return None
            board_to_camera = fitted

        try:
            camera_to_board = np.linalg.inv(board_to_camera)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(camera_to_board).all():
            return None
        self.homography = camera_to_board
        self.matched_fields = list(zip(field_ids[inliers].tolist(), circle_ids[inliers].tolist()))
        return self.homography


def main():
    parser = argparse.ArgumentParser(description="Show the camera feed and detect the Ludo board.")
    parser.add_argument(
        "--camera", default=str(CAMERA_INDEX),
        help="Camera index or device path (default: %(default)s; ignored during recording playback).",
    )
    args = parser.parse_args()
    camera = int(args.camera) if args.camera.isdecimal() else args.camera

    board_matcher = BoardHomography()
    # Keep the last successful fit and its projected overlay until H is pressed again.
    homography = None
    projected_corners = None
    projected_fields = None
    show_circles = False
    status = "H: find homography"
    source = cv2.VideoCapture(record_file if play_from_recording else camera)
    writer = None

    try:
        if not source.isOpened():
            if play_from_recording:
                raise RuntimeError(f"Could not open recording: {record_file}")
            raise RuntimeError(
                f"Could not open camera {camera!r}. "
                "Select a capture device with --camera INDEX or --camera /dev/videoN."
            )

        if not play_from_recording:
            source.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            source.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

        fps = source.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0

        # Playback takes precedence so the input recording is never overwritten.
        recording = do_record and not play_from_recording
        while True:
            frame_started = time.monotonic()
            success, frame = source.read()
            if not success:
                if play_from_recording:
                    print("Recording playback finished.")
                else:
                    print("Could not read a frame from the camera.")
                break

            if recording:
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        record_file, cv2.VideoWriter_fourcc(*"mp4v"),
                        fps, (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not create recording: {record_file}")
                # Save the full-resolution camera frame before drawing overlays.
                writer.write(frame)

            preview_frame = frame.copy()
            gray = None
            circles = None
            if show_circles:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                circles = detect_circles(gray)
                if circles is not None:
                    for x, y, radius in circles[0]:
                        center = (round(float(x)), round(float(y)))
                        cv2.circle(preview_frame, center, round(float(radius)), (0, 255, 0), 2)
                        cv2.circle(preview_frame, center, 3, (0, 0, 255), -1)
            if homography is not None:
                cv2.polylines(preview_frame, [projected_corners], True, (255, 255, 0), 2)
                for field_id, (x, y) in enumerate(projected_fields):
                    center = (round(float(x)), round(float(y)))
                    cv2.circle(preview_frame, center, 3, (0, 255, 0), -1)
                    origin = (round(float(x)) + 8, round(float(y)) - 8)
                    cv2.putText(preview_frame, str(field_id), origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(preview_frame, str(field_id), origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            display_status = f"{status} | C: circles {'ON' if show_circles else 'OFF'}"
            cv2.putText(preview_frame, display_status, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(preview_frame, display_status, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

            preview = cv2.resize(preview_frame, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
            cv2.imshow("USB Camera - C: circles, H: homography, Space: stop, Q: exit", preview)
            delay = 1
            if play_from_recording:
                remaining = 1.0 / fps - (time.monotonic() - frame_started)
                delay = max(1, round(remaining * 1000))
            key = cv2.waitKey(delay) & 0xFF

            if key == ord(" "):
                break
            if key in (ord("q"), ord("Q")):
                return
            if key in (ord("c"), ord("C")):
                show_circles = not show_circles
            if key in (ord("h"), ord("H")):
                if gray is None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    circles = detect_circles(gray)
                fitted = board_matcher.estimate(gray, circles)
                if fitted is None:
                    status = "Homography not found | H: retry"
                    if homography is not None:
                        status = "Refit failed; keeping homography | H: retry"
                    print(status)
                    continue

                # Maps full-resolution camera pixels to board coordinates in cm.
                homography = fitted
                board_to_camera = np.linalg.inv(homography)
                corners = cv2.perspectiveTransform(board_matcher.corners_cm[None], board_to_camera)[0]
                projected_corners = np.rint(corners).astype(np.int32)
                projected_fields = cv2.perspectiveTransform(board_matcher.fields_cm[None], board_to_camera)[0]
                status = f"Homography locked: {len(board_matcher.matched_fields)}/{len(board_matcher.fields_cm)} matches | H: refit"
                print("Camera pixels -> board cm homography:")
                print(homography)
    finally:
        source.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
