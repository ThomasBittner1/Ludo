import time
from pathlib import Path
import cv2


CAMERA_INDEX = 4
WINDOW_NAME = "Record Image"
OUTPUT_DIR = Path("captures")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / "board.png"

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)


    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open camera {CAMERA_INDEX}.")

    while True:
        loop_start_time = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from webcam.")
            break

        preview = cv2.flip(frame, 1)
        cv2.putText(preview, "SPACE: save image | Q: quit", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        elapsed_ms = (time.perf_counter() - loop_start_time) * 1000.0
        elapsed_text = f"{elapsed_ms:.1f} ms"
        (text_width, text_height), _ = cv2.getTextSize(elapsed_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        text_origin = (preview.shape[1] - text_width - 20, 20 + text_height)
        cv2.putText(preview, elapsed_text, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(preview, elapsed_text, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW_NAME, cv2.resize(preview, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        if key == ord(" "):
            save_img = cv2.flip(frame, 1)
            cv2.imwrite(str(output_path), save_img)
            print(f"Saved {output_path}")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
