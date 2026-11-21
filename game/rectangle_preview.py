"""Edit named robot-space rectangles projected onto the Dice image."""

import logging
import math
import pathlib

import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui

import board_config
import preview_dialog


RECTANGLE_HEIGHTS = {"dice_area": 0.001, "box_base": 0.013, "box_tip": 0.060}
RECTANGLE_COLORS = {"dice_area": "magenta", "box_base": "cyan", "box_tip": "yellow"}


def ordered_corners(points):
    """Top-left, top-right, bottom-right, bottom-left; robot +X is up, +Y is left."""
    rows = sorted(points, key=lambda point: (-point[0], -point[1]))
    return sorted(rows[:2], key=lambda point: -point[1]) + sorted(rows[2:], key=lambda point: point[1])


class RectanglePreview(preview_dialog.ImagePreview):
    drawing_mode_changed = QtCore.pyqtSignal(bool)
    context_menu = QtCore.pyqtSignal(object, object)
    message = QtCore.pyqtSignal(str)

    def __init__(self, path, config):
        super().__init__()
        self.path = pathlib.Path(path)
        rectangles = config.get("rectangles", {})
        if not isinstance(rectangles, dict):
            raise ValueError("Expected named rectangles in the box configuration.")
        self.rectangles = {}
        self.mappings = {}
        self.reference_size = [1, 1]
        self._legacy_points = None
        self._legacy_size = None
        for name, height in RECTANGLE_HEIGHTS.items():
            saved = rectangles.get(name, config.get("rectangle", []) if name == "dice_area" else [])
            rectangle = numpy.asarray(saved, dtype=float)
            if rectangle.size and (rectangle.shape not in ((4, 2), (4, 3))
                                   or not numpy.isfinite(rectangle).all()):
                raise ValueError(f"{name} needs four finite robot XYZ corners.")
            self.rectangles[name] = []
            if rectangle.shape == (4, 2) and name == "dice_area":
                self._legacy_size = list(config.get("rectangle_image_size", []))
                if len(self._legacy_size) != 2 or any(not math.isfinite(value) or value <= 0
                                                      for value in self._legacy_size):
                    raise ValueError("Legacy rectangle image size needs two positive finite dimensions.")
                self._legacy_points = rectangle
            elif rectangle.size:
                if rectangle.shape != (4, 3) or not numpy.allclose(rectangle[:, 2], height, rtol=0, atol=1e-9):
                    raise ValueError(f"{name} corners must be at robot Z = {height:g} metres.")
                self.rectangles[name] = ordered_corners(rectangle.tolist())
        self.active_rectangle = None
        self.dragged_index = None
        self.setMouseTracking(True)

    @property
    def drawing_mode(self):
        return self.active_rectangle is not None

    @property
    def points(self):
        return self.rectangles[self.active_rectangle] if self.drawing_mode else []

    @property
    def mapping(self):
        return self.mappings.get(self.active_rectangle)

    @staticmethod
    def transform_point(matrix, point):
        transformed = matrix @ numpy.array([point[0], point[1], 1.0])
        if not numpy.isfinite(transformed).all() or transformed[2] <= 1e-9:
            return None
        result = transformed[:2] / transformed[2]
        return result.tolist() if numpy.abs(result).max() < 1e8 else None

    def image_points(self, name="dice_area"):
        mapping = self.mappings.get(name)
        if mapping is None:
            return []
        points = [self.transform_point(mapping[0], point) for point in self.rectangles[name]]
        return points if all(point is not None for point in points) else []

    def set_mappings(self, mappings, image_size):
        self.mappings = mappings
        self.reference_size = list(image_size)
        mapping = mappings.get("dice_area")
        if mapping is not None and self._legacy_points is not None:
            pixels = (self._legacy_points + 0.5) * (
                numpy.asarray(image_size) / numpy.asarray(self._legacy_size)) - 0.5
            points = [self.transform_point(mapping[1], pixel) for pixel in pixels]
            if all(point is not None for point in points):
                self.rectangles["dice_area"] = [[*point, RECTANGLE_HEIGHTS["dice_area"]] for point in points]
                if self.save_rectangles(migrate_legacy=True):
                    self._legacy_points = self._legacy_size = None
                    self.message.emit("dice_area converted to robot coordinates at Z = 1 mm.")
        self.update()

    def view_point(self, point, name=None):
        mapping = self.mappings.get(name if name is not None else self.active_rectangle)
        pixel = None if mapping is None else self.transform_point(mapping[0], point)
        if pixel is None:
            return None
        return QtCore.QPointF((pixel[0] + 0.5) * self.display_scale[0] - 0.5,
                             (pixel[1] + 0.5) * self.display_scale[1] - 0.5)

    def image_point(self, position):
        if self.mapping is None:
            return None
        pixel = [max(0.0, min((position.x() + 0.5) / self.display_scale[0] - 0.5,
                             self.reference_size[0] - 1.0)),
                 max(0.0, min((position.y() + 0.5) / self.display_scale[1] - 0.5,
                             self.reference_size[1] - 1.0))]
        point = self.transform_point(self.mapping[1], pixel)
        return None if point is None else [*point, RECTANGLE_HEIGHTS[self.active_rectangle]]

    def point_at(self, position):
        for index, point in enumerate(self.points):
            view_point = self.view_point(point)
            if view_point is None:
                continue
            delta = view_point - position
            if delta.x() ** 2 + delta.y() ** 2 <= 12 ** 2:
                return index
        return None

    def start_drawing(self, name):
        if name not in RECTANGLE_HEIGHTS:
            raise ValueError(f"Unknown rectangle: {name}")
        self.finish_drag()
        self.active_rectangle = name
        self.setCursor(QtCore.Qt.CrossCursor)
        self.update()
        self.drawing_mode_changed.emit(True)

    def stop_drawing(self):
        self.finish_drag()
        self.active_rectangle = None
        self.setCursor(QtCore.Qt.ArrowCursor)
        self.update()
        self.drawing_mode_changed.emit(False)

    def save_rectangles(self, *, migrate_legacy=False):
        try:
            config = board_config.load(self.path)
            for name, points in self.rectangles.items():
                if len(points) == 4:
                    self.rectangles[name] = ordered_corners(points)
            rectangles = {name: points if len(points) == 4 else [] for name, points in self.rectangles.items()}
            if self._legacy_points is not None and not migrate_legacy:
                # Keep the original image rectangle until its marker mapping is available.
                if "dice_area" in config.get("rectangles", {}):
                    rectangles["dice_area"] = self._legacy_points.tolist()
                else:
                    rectangles.pop("dice_area")
            else:
                config.pop("rectangle", None)
                config.pop("rectangle_image_size", None)
            config["rectangles"] = rectangles
            board_config.save(self.path, config)
            return True
        except (OSError, ValueError) as error:
            logging.error("Cannot save rectangle to %s: %s", self.path, error)
            self.message.emit(f"Cannot save rectangle: {error}")
            return False

    def finish_drag(self):
        if self.dragged_index is not None:
            self.dragged_index = None
            self.save_rectangles()

    def undo_corner(self):
        if self.drawing_mode and self.mapping is not None and self.points:
            self.finish_drag()
            self.points.pop()
            self.save_rectangles()
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.pixmap() is None or self.pixmap().isNull():
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        for name, rectangle in self.rectangles.items():
            points = [self.view_point(point, name) for point in rectangle]
            if not points or any(point is None for point in points):
                continue
            polygon = QtGui.QPolygonF(points)
            color = QtGui.QColor(RECTANGLE_COLORS[name])
            if len(rectangle) == 4:
                painter.setPen(QtGui.QPen(QtGui.QColor("black"), 4))
                painter.drawPolygon(polygon)
                painter.setPen(QtGui.QPen(color, 2))
                painter.drawPolygon(polygon)
            elif name == self.active_rectangle:
                painter.setPen(QtGui.QPen(color, 2, QtCore.Qt.DashLine))
                painter.drawPolyline(polygon)
            else:
                continue
            position = points[0] + QtCore.QPointF(9, -9)
            path = QtGui.QPainterPath()
            path.addText(position, painter.font(), name)
            painter.setPen(QtGui.QPen(QtGui.QColor("black"), 3))
            painter.drawPath(path)
            painter.setPen(color)
            painter.drawText(position, name)
        if self.drawing_mode:
            self.draw_handles(painter)

    def draw_handles(self, painter):
        for index, point in enumerate(self.points):
            position = self.view_point(point)
            if position is None:
                continue
            painter.setPen(QtGui.QPen(QtGui.QColor("black"), 1))
            color = QtGui.QColor(RECTANGLE_COLORS[self.active_rectangle])
            painter.setBrush(color)
            painter.drawEllipse(position, 5, 5)
            painter.setBrush(QtCore.Qt.NoBrush)
            text = str(index)
            text_position = position + QtCore.QPointF(9, -9)
            path = QtGui.QPainterPath()
            path.addText(text_position, painter.font(), text)
            painter.setPen(QtGui.QPen(QtGui.QColor("black"), 3))
            painter.drawPath(path)
            painter.setPen(color)
            painter.drawText(text_position, text)

    def mousePressEvent(self, event):
        if not self.drawing_mode or event.button() != QtCore.Qt.LeftButton or self.pixmap() is None:
            super().mousePressEvent(event)
            return
        if self.mapping is None:
            self.message.emit("Rectangle editing needs visible box ArUco markers.")
            event.accept()
            return
        self.dragged_index = self.point_at(QtCore.QPointF(event.pos()))
        if self.dragged_index is not None:
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        elif len(self.points) < 4:
            point = self.image_point(event.pos())
            if point is None:
                height = RECTANGLE_HEIGHTS[self.active_rectangle] * 1000
                self.message.emit(f"Cannot map this image point onto {self.active_rectangle} at Z = {height:g} mm.")
                event.accept()
                return
            self.points.append(point)
            if len(self.points) == 4:
                self.save_rectangles()
        self.update()
        event.accept()

    def mouseMoveEvent(self, event):
        if not self.drawing_mode:
            super().mouseMoveEvent(event)
            return
        if self.dragged_index is not None:
            point = self.image_point(event.pos())
            if point is not None:
                self.points[self.dragged_index] = point
                self.update()
        else:
            hit = self.point_at(QtCore.QPointF(event.pos()))
            self.setCursor(QtCore.Qt.OpenHandCursor if hit is not None else QtCore.Qt.CrossCursor)
        event.accept()

    def mouseReleaseEvent(self, event):
        if self.drawing_mode and event.button() == QtCore.Qt.LeftButton:
            if self.dragged_index is not None:
                point = self.image_point(event.pos())
                if point is not None:
                    self.points[self.dragged_index] = point
                    self.update()
            self.finish_drag()
            self.setCursor(QtCore.Qt.CrossCursor)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        if self.pixmap() is None or self.pixmap().isNull():
            return
        position = QtCore.QPointF((event.pos().x() + 0.5) / self.display_scale[0] - 0.5,
                                 (event.pos().y() + 0.5) / self.display_scale[1] - 0.5)
        self.context_menu.emit(position, event.globalPos())
        event.accept()
