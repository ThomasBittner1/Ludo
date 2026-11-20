"""One editable four-corner rectangle for the Dice preview."""

import logging
import math
import pathlib

from PyQt5 import QtCore
from PyQt5 import QtGui

import board_config
import preview_dialog


class RectanglePreview(preview_dialog.ImagePreview):
    drawing_mode_changed = QtCore.pyqtSignal(bool)
    context_menu = QtCore.pyqtSignal(object, object)

    def __init__(self, path, config):
        super().__init__()
        self.path = pathlib.Path(path)
        self.reference_size = list(config["rectangle_image_size"])
        if len(self.reference_size) != 2 or any(not math.isfinite(value) or value <= 0
                                               for value in self.reference_size):
            raise ValueError("Rectangle image size needs two positive finite dimensions.")
        rectangle = config.get("rectangle", [])
        if (len(rectangle) not in (0, 4) or any(len(point) != 2
                or not all(math.isfinite(value) for value in point) for point in rectangle)):
            raise ValueError("The saved rectangle needs four finite image points.")
        self.points = [[float(value) for value in point] for point in rectangle]
        self.drawing_mode = False
        self.dragged_index = None
        self.setMouseTracking(True)

    def view_point(self, point):
        return QtCore.QPointF((point[0] + 0.5) * self.width() / self.reference_size[0] - 0.5,
                             (point[1] + 0.5) * self.height() / self.reference_size[1] - 0.5)

    def image_point(self, position):
        return [max(0.0, min((position.x() + 0.5) * self.reference_size[0] / self.width() - 0.5,
                            self.reference_size[0] - 1.0)),
                max(0.0, min((position.y() + 0.5) * self.reference_size[1] / self.height() - 0.5,
                            self.reference_size[1] - 1.0))]

    def point_at(self, position):
        for index, point in enumerate(self.points):
            delta = self.view_point(point) - position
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
            config["rectangle_image_size"] = self.reference_size
            config["rectangle"] = self.points if len(self.points) == 4 else []
            board_config.save(self.path, config)
        except (OSError, ValueError) as error:
            logging.error("Cannot save rectangle to %s: %s", self.path, error)

    def finish_drag(self):
        if self.dragged_index is not None:
            self.dragged_index = None
            self.save_rectangle()

    def undo_corner(self):
        if self.drawing_mode and self.points:
            self.finish_drag()
            self.points.pop()
            self.save_rectangle()
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.pixmap() is None or self.pixmap().isNull():
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        polygon = QtGui.QPolygonF([self.view_point(point) for point in self.points])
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
        self.dragged_index = self.point_at(QtCore.QPointF(event.pos()))
        if self.dragged_index is not None:
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        elif len(self.points) < 4:
            self.points.append(self.image_point(event.pos()))
            if len(self.points) == 4:
                self.save_rectangle()
        self.update()
        event.accept()

    def mouseMoveEvent(self, event):
        if not self.drawing_mode:
            super().mouseMoveEvent(event)
            return
        if self.dragged_index is not None:
            self.points[self.dragged_index] = self.image_point(event.pos())
            self.update()
        else:
            hit = self.point_at(QtCore.QPointF(event.pos()))
            self.setCursor(QtCore.Qt.OpenHandCursor if hit is not None else QtCore.Qt.CrossCursor)
        event.accept()

    def mouseReleaseEvent(self, event):
        if self.drawing_mode and event.button() == QtCore.Qt.LeftButton:
            if self.dragged_index is not None:
                self.points[self.dragged_index] = self.image_point(event.pos())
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
