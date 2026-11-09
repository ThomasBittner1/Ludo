import json
from pathlib import Path

import cv2
import numpy as np

WINDOW_NAME = "Image Annotation"
RECTANGLE_COLOR = (0, 255, 255)
FIELD_COLOR = (0, 255, 0)
PREVIEW_COLOR = (255, 255, 0)
CAPTURES_DIR = Path("captures")
POINT_RADIUS = 6
POINT_HIT_RADIUS = 12
LABEL_BACKGROUND = (80, 80, 80)
BOARD_SIZE_CM = 8.4
RECTIFIED_SIZE = 840
RECTIFIED_WINDOW_NAME = "Rectified board"


def draw_label(image, text, origin, scale, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    padding = 4
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    x = max(padding, min(x, image.shape[1] - width - padding - 1))
    y = max(height + padding, min(y, image.shape[0] - baseline - padding - 1))
    cv2.rectangle(
        image,
        (x - padding, y - height - padding),
        (x + width + padding, y + baseline + padding),
        LABEL_BACKGROUND,
        -1,
    )
    cv2.putText(image, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


class AnnotationTool:
    def __init__(self, capture_name):
        self.capture_name = capture_name
        self.image_path = CAPTURES_DIR / f"{capture_name}.png"
        self.json_path = CAPTURES_DIR / f"{capture_name}.json"
        self.image = cv2.imread(str(self.image_path))
        if self.image is None:
            raise FileNotFoundError(f"Could not open image: {self.image_path}")

        self.rectangle_points = []
        self.field_points = []
        self.field_mode = False
        self.dragging_point_index = None
        self.load_annotations()

    def load_annotations(self):
        if not self.json_path.exists():
            self.save_annotations()
            return

        try:
            with self.json_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, json.JSONDecodeError):
            self.save_annotations()
            return

        raw_rectangle_points = data.get("rectangle_points", [])
        self.rectangle_points = [self._normalize_point(point) for point in raw_rectangle_points if self._normalize_point(point) is not None][:4]
        raw_field_points = data.get("field_points", [])
        self.field_points = [self._normalize_point(point) for point in raw_field_points if self._normalize_point(point) is not None]
        self.save_annotations()

    def save_annotations(self):
        payload = {
            "rectangle_points": [list(point) for point in self.rectangle_points],
            "field_points": [list(point) for point in self.field_points],
        }
        with self.json_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

    @staticmethod
    def _normalize_point(point):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return None
        return (int(point[0]), int(point[1]))

    @property
    def active_points(self):
        return self.field_points if self.field_mode else self.rectangle_points

    def toggle_mode(self):
        self.dragging_point_index = None
        self.save_annotations()
        self.field_mode = not self.field_mode

    def add_point(self, x, y):
        if not self.field_mode and len(self.rectangle_points) >= 4:
            self.rectangle_points.pop(0)
        self.active_points.append((int(x), int(y)))
        self.save_annotations()

    def pop_last_point(self):
        self.dragging_point_index = None
        if self.active_points:
            self.active_points.pop()
            self.save_annotations()

    def find_point(self, x, y):
        for index, point in enumerate(self.active_points):
            dx = point[0] - x
            dy = point[1] - y
            if dx * dx + dy * dy <= POINT_HIT_RADIUS * POINT_HIT_RADIUS:
                return index
        return None

    def move_point(self, index, x, y):
        self.active_points[index] = (int(x), int(y))

    def rectify_board(self):
        if len(self.rectangle_points) != 4:
            raise ValueError("Mark all four board corners before pressing R.")

        corners = np.array(self.rectangle_points, dtype=np.float32)
        hull = cv2.convexHull(corners).reshape(-1, 2)
        if len(hull) != 4 or cv2.contourArea(hull) < 1:
            raise ValueError("The board corners must form a nonzero convex quadrilateral.")

        # Order corners clockwise from the image's top-left, regardless of click order.
        center = hull.mean(axis=0)
        angles = np.arctan2(hull[:, 1] - center[1], hull[:, 0] - center[0])
        corners = hull[np.argsort(angles)]
        corners = np.roll(corners, -np.argmin(corners.sum(axis=1)), axis=0)

        destination_cm = np.array(
            [(0, 0), (BOARD_SIZE_CM, 0),
             (BOARD_SIZE_CM, BOARD_SIZE_CM), (0, BOARD_SIZE_CM)],
            dtype=np.float32,
        )
        transform_cm = cv2.getPerspectiveTransform(corners, destination_cm)
        pixels_per_cm = (RECTIFIED_SIZE - 1) / BOARD_SIZE_CM
        transform_pixels = np.diag([pixels_per_cm, pixels_per_cm, 1]) @ transform_cm
        board = cv2.warpPerspective(
            self.image, transform_pixels, (RECTIFIED_SIZE, RECTIFIED_SIZE)
        )

        fields_cm = []
        if self.field_points:
            fields = np.array(self.field_points, dtype=np.float32).reshape(1, -1, 2)
            fields_cm = cv2.perspectiveTransform(fields, transform_cm)[0].tolist()
        return board, fields_cm

    def export_rectified(self):
        board, fields_cm = self.rectify_board()
        image_path = CAPTURES_DIR / "rectified.png"
        json_path = CAPTURES_DIR / "rectified.json"
        payload = {
            "rectangle_points": [
                [0.0, 0.0], [BOARD_SIZE_CM, 0.0],
                [BOARD_SIZE_CM, BOARD_SIZE_CM], [0.0, BOARD_SIZE_CM],
            ],
            "field_points": [
                [round(x, 6), round(y, 6)] for x, y in fields_cm
            ],
        }
        self.save_annotations()
        if not cv2.imwrite(str(image_path), board):
            raise OSError(f"Could not save image: {image_path}")
        with json_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

        self.show_rectified()
        print(f"Saved {image_path} and {json_path}; coordinates are in cm.")

    def show_rectified(self):
        image_path = CAPTURES_DIR / "rectified.png"
        preview = cv2.imread(str(image_path))
        if preview is None:
            raise OSError(f"Could not open image: {image_path}")
        with (CAPTURES_DIR / "rectified.json").open("r", encoding="utf-8") as file:
            annotations = json.load(file)

        scale_x = (preview.shape[1] - 1) / BOARD_SIZE_CM
        scale_y = (preview.shape[0] - 1) / BOARD_SIZE_CM
        for key, color, prefix, start in (
            ("rectangle_points", RECTANGLE_COLOR, "R", 1),
            ("field_points", FIELD_COLOR, "", 0),
        ):
            for index, (x_cm, y_cm) in enumerate(annotations[key], start=start):
                point = (round(x_cm * scale_x), round(y_cm * scale_y))
                cv2.circle(preview, point, POINT_RADIUS, color, -1)
                draw_label(preview, f"{prefix}{index}",
                           (point[0] + 8, point[1] - 8), 0.5, color)
        cv2.imshow(RECTIFIED_WINDOW_NAME, preview)

    def draw(self):
        preview = self.image.copy()

        for index in range(len(self.rectangle_points) - 1):
            cv2.line(preview, self.rectangle_points[index], self.rectangle_points[index + 1], PREVIEW_COLOR, 2)
        if len(self.rectangle_points) == 4:
            cv2.line(preview, self.rectangle_points[-1], self.rectangle_points[0], PREVIEW_COLOR, 2)

        for index, point in enumerate(self.rectangle_points, start=1):
            cv2.circle(preview, point, POINT_RADIUS, RECTANGLE_COLOR, -1)
            draw_label(preview, f"R{index}", (point[0] + 8, point[1] - 8), 0.5, RECTANGLE_COLOR)

        for index, point in enumerate(self.field_points):
            cv2.circle(preview, point, POINT_RADIUS, FIELD_COLOR, -1)
            draw_label(preview, str(index), (point[0] + 8, point[1] - 8), 0.5, FIELD_COLOR)

        mode_name = "fields" if self.field_mode else "contour"
        instructions = [
            f"Mode: {mode_name} | F: toggle fields / contour",
            f"LMB: add {mode_name} point / drag existing point",
            f"U: remove last {mode_name} point",
            "R: export rectified board and annotations",
            "Q: quit",
        ]
        for index, line in enumerate(instructions):
            draw_label(preview, line, (20, 30 + index * 36), 0.8, (255, 255, 255))

        cv2.imshow(WINDOW_NAME, preview)

    def on_mouse(self, event, x, y, _flags, _param):
        point = (int(x), int(y))

        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging_point_index = self.find_point(*point)
            if self.dragging_point_index is None:
                self.add_point(*point)
            return

        if event == cv2.EVENT_MOUSEMOVE and self.dragging_point_index is not None:
            self.move_point(self.dragging_point_index, *point)
            return

        if event == cv2.EVENT_LBUTTONUP and self.dragging_point_index is not None:
            self.move_point(self.dragging_point_index, *point)
            self.dragging_point_index = None
            self.save_annotations()


def main():
    CAPTURES_DIR.mkdir(exist_ok=True)
    tool = AnnotationTool("board")
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, tool.on_mouse)

    while True:
        tool.draw()
        key = cv2.waitKey(16) & 0xFF
        if key in (ord("q"), ord("Q")):
            tool.save_annotations()
            break
        if key in (ord("u"), ord("U")):
            tool.pop_last_point()
        if key in (ord("f"), ord("F")):
            tool.toggle_mode()
        if key in (ord("r"), ord("R")):
            try:
                tool.export_rectified()
            except (ValueError, OSError, cv2.error) as error:
                print(f"Could not export rectified board: {error}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
