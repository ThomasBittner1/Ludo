import pathlib
import json
import sys

import cv2
import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import iphone_camera

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

CHESSBOARD_SIZE = (9, 6)
SQUARE_SIZE = 1.0
MIN_CAPTURES = 12
OUTPUT_PATH = PROJECT_ROOT / "calibration" / "camera.json"
SPACE_KEY = 32


def create_object_points():
    object_points = numpy.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), numpy.float32)
    object_points[:, :2] = numpy.indices(CHESSBOARD_SIZE).T.reshape(-1, 2)
    object_points *= SQUARE_SIZE
    return object_points


def main():
    termination = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )

    template_object_points = create_object_points()
    object_points = []
    image_points = []
    image_size = None
    preview_scales = (1.0, 0.5, 0.25)
    preview_sizes = ("full", "half", "quarter")
    preview_size = 0

    print("Show a chessboard to the camera.")
    print("Press SPACE to capture a detected board.")
    print("Press T to cycle full/half/quarter-size preview.")
    print("Press Q to calibrate and quit once you have enough captures.")

    try:
        with iphone_camera.IPhoneCamera() as cap:
            for frame in cap.frames():
                frame = cv2.flip(frame, 1)

                frame_size = (frame.shape[1], frame.shape[0])
                if image_size is not None and frame_size != image_size:
                    object_points.clear()
                    image_points.clear()
                    print("Camera resolution changed; calibration captures reset.")
                image_size = frame_size
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                found, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE)

                preview = frame.copy()
                message = (f"captures: {len(image_points)}/{MIN_CAPTURES} | SPACE: capture"
                           f" | T: {preview_sizes[preview_size]} preview | Q: calibrate + quit")

                if found:
                    refined_corners = cv2.cornerSubPix(
                        gray,
                        corners,
                        (11, 11),
                        (-1, -1),
                        termination,
                    )
                    cv2.drawChessboardCorners(preview, CHESSBOARD_SIZE, refined_corners, found)
                    message += " | board detected"
                else:
                    refined_corners = None

                cv2.putText(
                    preview,
                    message,
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                scale = preview_scales[preview_size]
                if scale != 1.0:
                    preview = cv2.resize(preview, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                cv2.imshow("Camera Calibration", preview)

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("t"), ord("T")):
                    preview_size = (preview_size + 1) % len(preview_scales)

                if key == SPACE_KEY:
                    if refined_corners is None:
                        print("No chessboard detected in the current frame.")
                        continue

                    object_points.append(template_object_points.copy())
                    image_points.append(refined_corners)
                    print(f"Captured frame {len(image_points)}.")

                if key in (ord("q"), ord("Q")):
                    if len(image_points) < MIN_CAPTURES:
                        print(f"Need at least {MIN_CAPTURES} captures before calibration. Closing without saving.")
                        break

                    rms_error, camera_matrix, distortion_coefficients, _rvecs, _tvecs = cv2.calibrateCamera(
                        object_points,
                        image_points,
                        image_size,
                        None,
                        None,
                    )
                    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
                    OUTPUT_PATH.write_text(json.dumps({
                        "camera_matrix": camera_matrix.tolist(),
                        "distortion_coefficients": distortion_coefficients.ravel().tolist(),
                        "image_size": list(image_size),
                        "image_mirrored": True,
                        "rms_error": float(rms_error),
                        "chessboard_size": list(CHESSBOARD_SIZE),
                        "square_size": SQUARE_SIZE,
                    }, indent=2) + "\n", encoding="utf-8")
                    print(f"Saved calibration to {OUTPUT_PATH}")
                    print(f"RMS reprojection error: {rms_error:.4f}")
                    print("Camera matrix:")
                    print(camera_matrix)
                    print("Distortion coefficients:")
                    print(distortion_coefficients.ravel())
                    break

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
