import math
import os
import sys
import pathlib

import cv2
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

SETUP_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SETUP_DIR.parent))
import board_config

WINDOW_NAME = "Point Annotation"
ARUCO_DICTIONARY = "DICT_5X5_50"
CAPTURE_IS_MIRRORED = True  # capture_board.py mirrors the clean saved image.
POINT_RADIUS = 6
POINT_HIT_RADIUS = 12  # Screen pixels, independent of image scaling.


def create_application():
    # OpenCV's Linux wheel changes this path to its own incompatible Qt plugin.
    previous = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath)
    try:
        return QtWidgets.QApplication([])
    finally:
        if previous is None:
            os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        else:
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = previous


class AnnotationTool:
    def __init__(self, capture_name="board"):
        self.image_path = SETUP_DIR / f"{capture_name}.png"
        self.yaml_path = SETUP_DIR / f"{capture_name}.yaml"
        self.image = cv2.imread(str(self.image_path))
        if self.image is None:
            raise FileNotFoundError(f"Could not open image: {self.image_path}")
        self.field_points = []
        self.rectangle_points = []
        self.rectangle_mode = False
        self.active_point_index = None
        self.status = ""
        self.aruco_markers = self.detect_markers()
        self.load_annotations()

    def detect_markers(self):
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICTIONARY))
        detector = cv2.aruco.ArucoDetector(dictionary)
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        if CAPTURE_IS_MIRRORED:
            gray = cv2.flip(gray, 1)
        corners, ids, _ = detector.detectMarkers(gray)
        markers = []
        if ids is not None:
            for points, marker_id in zip(corners, ids.flatten()):
                points = points.reshape(4, 2).copy()
                if CAPTURE_IS_MIRRORED:
                    points[:, 0] = self.image.shape[1] - 1 - points[:, 0]
                markers.append({
                    "dictionary": ARUCO_DICTIONARY,
                    "id": int(marker_id),
                    "corners": points.tolist(),
                    "center": points.mean(axis=0).tolist(),
                })
        return sorted(markers, key=lambda marker: marker["id"])

    def load_annotations(self):
        if not self.yaml_path.exists():
            return
        try:
            data = board_config.load(self.yaml_path)
            for key, points in (("field_points", self.field_points), ("rectangle_points", self.rectangle_points)):
                for point in data.get(key, []):
                    if (isinstance(point, (list, tuple)) and len(point) == 2
                            and all(isinstance(value, (int, float)) and math.isfinite(value) for value in point)
                            and 0 <= point[0] < self.image.shape[1]
                            and 0 <= point[1] < self.image.shape[0]):
                        points.append(tuple(int(value) for value in point))
            self.rectangle_points = self.rectangle_points[:4]
        except (OSError, ValueError, AttributeError) as error:
            self.status = f"Could not load annotations: {error}"

    def save_annotations(self):
        payload = {
            "image_size": [self.image.shape[1], self.image.shape[0]],
            "image_mirrored": CAPTURE_IS_MIRRORED,
            "field_points": [list(point) for point in self.field_points],
            "rectangle_points": [list(point) for point in self.rectangle_points],
            # All coordinates refer to the original saved image, not the resized preview.
            # Corner indices 0..3 retain the detector's order after the mirror mapping.
            "aruco_markers": self.aruco_markers,
        }
        try:
            data = board_config.load(self.yaml_path) if self.yaml_path.exists() else {}
            data.update(payload)
            board_config.save(self.yaml_path, data)
        except (OSError, ValueError) as error:
            self.status = f"Could not save annotations: {error}"
            return False
        self.status = f"Saved {self.yaml_path.name}"
        return True

    @property
    def active_points(self):
        return self.rectangle_points if self.rectangle_mode else self.field_points

    def add_point(self, x, y):
        if self.rectangle_mode and len(self.rectangle_points) == 4:
            self.status = "Rectangle already has four corners; drag a corner to adjust it."
            return False
        self.active_points.append((int(x), int(y)))
        self.active_point_index = len(self.active_points) - 1
        self.save_annotations()
        return True

    def pop_last_point(self):
        if self.active_points:
            self.active_points.pop()
            if self.active_point_index is not None and self.active_point_index >= len(self.active_points):
                self.active_point_index = len(self.active_points) - 1 if self.active_points else None
            self.save_annotations()

    def nudge_point(self, dx, dy):
        if self.active_point_index is None:
            return
        index = self.active_point_index
        x, y = self.active_points[index]
        point = (max(0, min(x + dx, self.image.shape[1] - 1)),
                 max(0, min(y + dy, self.image.shape[0] - 1)))
        if point != self.active_points[index]:
            self.active_points[index] = point
            self.save_annotations()

    def find_point(self, x, y, radius):
        closest = None
        best_distance = radius * radius
        for index, point in enumerate(self.active_points):
            distance = (point[0] - x) ** 2 + (point[1] - y) ** 2
            if distance <= best_distance:
                best_distance, closest = distance, index
        return closest


class AnnotationCanvas(QtWidgets.QWidget):
    def __init__(self, tool, status_changed):
        super().__init__()
        self.tool = tool
        self.status_changed = status_changed
        self.dragging = None
        self.show_aruco = True
        self.setMinimumSize(320, 180)
        self.setCursor(QtCore.Qt.CrossCursor)
        height, width = tool.image.shape[:2]
        self.image = QtGui.QImage(tool.image.data, width, height, tool.image.strides[0], QtGui.QImage.Format_BGR888).copy()

    def image_rect(self):
        scale = min(self.width() / self.image.width(), self.height() / self.image.height())
        width, height = self.image.width() * scale, self.image.height() * scale
        return QtCore.QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)

    def image_to_view(self, point):
        rect = self.image_rect()
        return QtCore.QPointF(rect.left() + (point[0] + 0.5) * rect.width() / self.image.width(),
                       rect.top() + (point[1] + 0.5) * rect.height() / self.image.height())

    def view_to_image(self, position):
        rect = self.image_rect()
        if not (rect.left() <= position.x() < rect.right() and rect.top() <= position.y() < rect.bottom()):
            return None  # Ignore clicks in the margins around the image.
        return (int((position.x() - rect.left()) * self.image.width() / rect.width()),
                int((position.y() - rect.top()) * self.image.height() / rect.height()))

    def draw_label(self, painter, text, position, color, background=True):
        metrics = painter.fontMetrics()
        width, height = metrics.horizontalAdvance(text), metrics.height()
        x = max(3, min(position.x(), self.width() - width - 6))
        y = max(height, min(position.y(), self.height() - 5))
        if background:
            painter.fillRect(QtCore.QRectF(x - 3, y - metrics.ascent() - 2, width + 6, height + 4), QtCore.Qt.black)
        painter.setPen(color)
        painter.drawText(QtCore.QPointF(x, y), text)

    def paintEvent(self, _event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(35, 35, 35))
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        painter.drawImage(self.image_rect(), self.image)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        font = painter.font()
        font.setPointSize(10)
        painter.setFont(font)
        for marker in (self.tool.aruco_markers if self.show_aruco else []):
            corners = [self.image_to_view(point) for point in marker["corners"]]
            center = self.image_to_view(marker["center"])
            painter.setPen(QtGui.QPen(QtCore.Qt.cyan, 2))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawPolygon(QtGui.QPolygonF(corners))
            for index, corner in enumerate(corners):
                painter.setPen(QtGui.QPen(QtCore.Qt.black, 1))
                painter.setBrush(QtCore.Qt.cyan)
                painter.drawEllipse(corner, 4, 4)
                offset = QtCore.QPointF(9 if corner.x() >= center.x() else -20,
                                 22 if corner.y() >= center.y() else -9)
                self.draw_label(painter, str(index), corner + offset, QtCore.Qt.yellow)
            position = QtCore.QPointF(min(p.x() for p in corners), min(p.y() for p in corners) - 28)
            self.draw_label(painter, f"ID {marker['id']}: {marker['dictionary']}", position, QtCore.Qt.yellow)
        corners = [self.image_to_view(point) for point in self.tool.rectangle_points]
        if len(corners) > 1:
            painter.setPen(QtGui.QPen(QtCore.Qt.yellow, 2))
            painter.setBrush(QtCore.Qt.NoBrush)
            if len(corners) == 4:
                painter.drawPolygon(QtGui.QPolygonF(corners))
            else:
                painter.drawPolyline(QtGui.QPolygonF(corners))
        for points, color, prefix, start in (
            (self.tool.rectangle_points, QtCore.Qt.yellow, "R", 1),
            (self.tool.field_points, QtCore.Qt.green, "", 0),
        ):
            for index, point in enumerate(points, start=start):
                position = self.image_to_view(point)
                painter.setPen(QtGui.QPen(QtCore.Qt.black, 1))
                painter.setBrush(color)
                painter.drawEllipse(position, POINT_RADIUS, POINT_RADIUS)
                self.draw_label(painter, f"{prefix}{index}", position + QtCore.QPointF(9, -9), color, background=False)

    def mousePressEvent(self, event):
        if event.button() != QtCore.Qt.LeftButton:
            return
        point = self.view_to_image(event.localPos())
        if point is None:
            return
        scale = self.image_rect().width() / self.image.width()
        self.dragging = self.tool.find_point(*point, POINT_HIT_RADIUS / scale)
        if self.dragging is None:
            if not self.tool.add_point(*point):
                self.status_changed()
                return
            self.dragging = len(self.tool.active_points) - 1
        self.tool.active_point_index = self.dragging
        self.status_changed()
        self.update()

    def mouseMoveEvent(self, event):
        if self.dragging is not None:
            point = self.view_to_image(event.localPos())
            if point is not None:
                self.tool.active_points[self.dragging] = point
                self.tool.active_point_index = self.dragging
                self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self.dragging is not None:
            self.mouseMoveEvent(event)
            self.dragging = None
            self.tool.save_annotations()
            self.status_changed()
            self.update()


class AnnotationWindow(QtWidgets.QWidget):
    def __init__(self, tool):
        super().__init__()
        self.tool = tool
        self.setWindowTitle(WINDOW_NAME)
        self.resize(1200, 800)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel("Click: add / select / drag point | Arrows: move selected point 1 pixel | U: undo | S: save | Q: quit\n"
                                "Green: annotation points | Yellow: rectangle | Cyan: ArUco corners (0–3) | Coordinates: image pixels"))
        self.status = QtWidgets.QLabel()
        self.canvas = AnnotationCanvas(tool, self.update_status)
        self.aruco_toggle = QtWidgets.QCheckBox("Show ArUco markers (A)")
        self.aruco_toggle.setChecked(True)
        self.aruco_toggle.toggled.connect(self.toggle_aruco)
        layout.addWidget(self.aruco_toggle)
        self.rectangle_toggle = QtWidgets.QCheckBox("Rectangle mode (F): click four corners in order")
        self.rectangle_toggle.toggled.connect(self.toggle_rectangle)
        layout.addWidget(self.rectangle_toggle)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.status)
        self.shortcuts = []
        for key, callback in (
            ("Q", self.close), ("U", self.undo), ("S", self.save), ("A", self.aruco_toggle.toggle),
            ("F", self.rectangle_toggle.toggle),
            ("Left", lambda: self.nudge(-1, 0)), ("Right", lambda: self.nudge(1, 0)),
            ("Up", lambda: self.nudge(0, -1)), ("Down", lambda: self.nudge(0, 1)),
        ):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            if key in ("A", "F"):
                shortcut.setAutoRepeat(False)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)
        self.update_status()

    def update_status(self):
        active = self.tool.active_point_index
        mode = "Rectangle" if self.tool.rectangle_mode else "Points"
        selection = f"Corner R{active + 1}" if active is not None and self.tool.rectangle_mode else f"Point {active}"
        if active is None:
            selection = "No point selected"
        self.status.setText(f"Mode: {mode} | {len(self.tool.field_points)} points | {len(self.tool.rectangle_points)}/4 rectangle corners | "
                            f"{selection} | {len(self.tool.aruco_markers)} ArUco markers | {self.tool.status}")

    def toggle_rectangle(self, checked):
        self.canvas.dragging = None
        self.tool.rectangle_mode = checked
        self.tool.active_point_index = None
        self.update_status()
        self.canvas.update()

    def toggle_aruco(self, checked):
        self.canvas.show_aruco = checked
        self.canvas.update()

    def nudge(self, dx, dy):
        self.tool.nudge_point(dx, dy)
        self.update_status()
        self.canvas.update()

    def undo(self):
        self.canvas.dragging = None
        self.tool.pop_last_point()
        self.update_status()
        self.canvas.update()

    def save(self):
        self.tool.save_annotations()
        self.update_status()

    def closeEvent(self, event):
        if self.tool.save_annotations():
            event.accept()
        else:
            self.update_status()
            event.ignore()


def main():
    SETUP_DIR.mkdir(exist_ok=True)
    app = create_application()
    window = AnnotationWindow(AnnotationTool())
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
