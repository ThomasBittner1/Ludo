"""Edit one rectangle stored in robot coordinates, projected onto the Dice image."""

import logging
import math
import pathlib

import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui

import board_config
import preview_dialog


RECTANGLE_HEIGHT = 0.001  # Robot-space Z in metres.


class RectanglePreview(preview_dialog.ImagePreview):
    drawing_mode_changed = QtCore.pyqtSignal(bool)
    context_menu = QtCore.pyqtSignal(object, object)
    message = QtCore.pyqtSignal(str)

    def __init__(self, path, config):
        super().__init__()
        self.path = pathlib.Path(path)
        rectangle = numpy.asarray(config.get("rectangle", []), dtype=float)
        if rectangle.size and (rectangle.shape not in ((4, 2), (4, 3))
                               or not numpy.isfinite(rectangle).all()):
            raise ValueError("The saved rectangle needs four finite robot XYZ corners.")
        self.mapping = None
        self.reference_size = [1, 1]
        self._legacy_points = None
        self._legacy_size = None
        self.points = []
        if rectangle.shape == (4, 2):
            self._legacy_size = list(config.get("rectangle_image_size", []))
            if len(self._legacy_size) != 2 or any(not math.isfinite(value) or value <= 0
                                                  for value in self._legacy_size):
                raise ValueError("Legacy rectangle image size needs two positive finite dimensions.")
            self._legacy_points = rectangle
        elif rectangle.size:
            if not numpy.allclose(rectangle[:, 2], RECTANGLE_HEIGHT, rtol=0, atol=1e-9):
                raise ValueError("Rectangle corners must be at robot Z = 0.001 metres.")
            self.points = rectangle.tolist()
        self.drawing_mode = False
        self.dragged_index = None
        self.setMouseTracking(True)

    @staticmethod
    def transform_point(matrix, point):
        transformed = matrix @ numpy.array([point[0], point[1], 1.0])
        if not numpy.isfinite(transformed).all() or transformed[2] <= 1e-9:
            return None
        result = transformed[:2] / transformed[2]
        return result.tolist() if numpy.abs(result).max() < 1e8 else None

    @property
    def image_points(self):
        if self.mapping is None:
            return []
        points = [self.transform_point(self.mapping[0], point) for point in self.points]
        return points if all(point is not None for point in points) else []

    def set_mapping(self, mapping, image_size):
        self.mapping = mapping
        self.reference_size = list(image_size)
        if mapping is not None and self._legacy_points is not None:
            pixels = (self._legacy_points + 0.5) * (
                numpy.asarray(image_size) / numpy.asarray(self._legacy_size)) - 0.5
            points = [self.transform_point(mapping[1], pixel) for pixel in pixels]
            if all(point is not None for point in points):
                self.points = [[*point, RECTANGLE_HEIGHT] for point in points]
                if self.save_rectangle():
                    self._legacy_points = self._legacy_size = None
                    self.message.emit("Rectangle converted to robot coordinates at Z = 1 mm.")
        self.update()

    def view_point(self, point):
        pixel = None if self.mapping is None else self.transform_point(self.mapping[0], point)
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
        return None if point is None else [*point, RECTANGLE_HEIGHT]

    def point_at(self, position):
        for index, point in enumerate(self.points):
            view_point = self.view_point(point)
            if view_point is None:
                continue
            delta = view_point - position
            if delta.x() ** 2 + delta.y() ** 2 <= 12 ** 2:
                return index
        return None

    def toggle_drawing(self):
        self.finish_drag()
        self.drawing_mode = not self.drawing_mode
        self.setCursor(QtCore.Qt.CrossCursor if self.drawing_mode else QtCore.Qt.ArrowCursor)
        self.update()
        self.drawing_mode_changed.emit(self.drawing_mode)

    def save_rectangle(self):
        try:
            config = board_config.load(self.path)
            config.pop("rectangle_image_size", None)
            config["rectangle"] = self.points if len(self.points) == 4 else []
            board_config.save(self.path, config)
            return True
        except (OSError, ValueError) as error:
            logging.error("Cannot save rectangle to %s: %s", self.path, error)
            self.message.emit(f"Cannot save rectangle: {error}")
            return False

    def finish_drag(self):
        if self.dragged_index is not None:
            self.dragged_index = None
            self.save_rectangle()

    def undo_corner(self):
        if self.drawing_mode and self.mapping is not None and self.points:
            self.finish_drag()
            self.points.pop()
            self.save_rectangle()
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.pixmap() is None or self.pixmap().isNull():
            return
        points = [self.view_point(point) for point in self.points]
        if not points or any(point is None for point in points):
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        polygon = QtGui.QPolygonF(points)
        if len(self.points) == 4:
            painter.setPen(QtGui.QPen(QtGui.QColor("black"), 4))
            painter.drawPolygon(polygon)
            painter.setPen(QtGui.QPen(QtGui.QColor("magenta"), 2))
            painter.drawPolygon(polygon)
        elif self.drawing_mode:
            painter.setPen(QtGui.QPen(QtGui.QColor("magenta"), 2, QtCore.Qt.DashLine))
            painter.drawPolyline(polygon)
        if self.drawing_mode:
            self.draw_handles(painter)

    def draw_handles(self, painter):
        for index, point in enumerate(self.points):
            position = self.view_point(point)
            if position is None:
                continue
            painter.setPen(QtGui.QPen(QtGui.QColor("black"), 1))
            painter.setBrush(QtGui.QColor("magenta"))
            painter.drawEllipse(position, 5, 5)
            painter.setBrush(QtCore.Qt.NoBrush)
            text = str(index)
            text_position = position + QtCore.QPointF(9, -9)
            path = QtGui.QPainterPath()
            path.addText(text_position, painter.font(), text)
            painter.setPen(QtGui.QPen(QtGui.QColor("black"), 3))
            painter.drawPath(path)
            painter.setPen(QtGui.QColor("magenta"))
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
                self.message.emit("Cannot map this image point onto robot Z = 1 mm.")
                event.accept()
                return
            self.points.append(point)
            if len(self.points) == 4:
                self.save_rectangle()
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
