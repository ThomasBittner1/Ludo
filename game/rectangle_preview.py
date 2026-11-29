"""Edit named robot-space rectangles projected onto the Dice image."""

import logging
import pathlib

import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui

import yaml_helpers
import board_mapping
import preview_dialog


RECTANGLE_COLORS = {"box_base": "cyan", "box_mid": "magenta", "box_tip": "yellow"}


def ordered_corners(points):
    """Top-left, top-right, bottom-right, bottom-left; robot +X is up, +Y is left."""
    rows = sorted(points, key=lambda point: (-point[0], -point[1]))
    return sorted(rows[:2], key=lambda point: -point[1]) + sorted(rows[2:], key=lambda point: point[1])


def inscribed_curve(corners):
    """Sample four cubic Bezier arcs tangent to the rectangle's side midpoints."""
    corners = numpy.asarray(corners, dtype=float)
    midpoints = (corners + numpy.roll(corners, -1, axis=0)) / 2
    control_scale = 4 * (numpy.sqrt(2) - 1) / 3
    fraction = numpy.linspace(0, 1, 32, endpoint=False)[:, None]
    points = []
    for index, start in enumerate(midpoints):
        corner = corners[(index + 1) % 4]
        end = midpoints[(index + 1) % 4]
        first_control = start + control_scale * (corner - start)
        second_control = end + control_scale * (corner - end)
        arc = ((1 - fraction) ** 3 * start
               + 3 * (1 - fraction) ** 2 * fraction * first_control
               + 3 * (1 - fraction) * fraction ** 2 * second_control
               + fraction ** 3 * end)
        points.extend(arc.tolist())
    return points


class RectanglePreview(preview_dialog.ImagePreview):
    drawing_mode_changed = QtCore.pyqtSignal(bool)
    context_menu = QtCore.pyqtSignal(object, object)
    message = QtCore.pyqtSignal(str)

    def __init__(self, path, config, circle=False):
        super().__init__()
        self.path = pathlib.Path(path)
        self.circle = circle
        self.show_outlines = True
        rectangles = config.get("rectangles", {})
        if not isinstance(rectangles, dict):
            raise ValueError("Expected named rectangles in the box configuration.")
        self.rectangles = {}
        self.heights = {}
        self.pose = None
        self.camera_matrix = self.distortion = None
        self.reference_size = [1, 1]
        for name in RECTANGLE_COLORS:
            if name == "box_mid" and name not in rectangles:
                continue
            rectangle = rectangles.get(name)
            if not isinstance(rectangle, dict) or "z" not in rectangle or "corners" not in rectangle:
                raise ValueError(f"{name} needs a Z height and XY corners.")
            height = float(rectangle["z"])
            points = numpy.asarray(rectangle["corners"], dtype=float)
            if not numpy.isfinite(height) or (points.size and (
                    points.shape != (4, 2) or not numpy.isfinite(points).all())):
                raise ValueError(f"{name} needs a finite Z height and four finite XY corners.")
            self.heights[name] = height
            self.rectangles[name] = ordered_corners(points.tolist()) if points.size else []
        if "box_mid" not in self.rectangles:
            self.heights["box_mid"] = (self.heights["box_base"] + self.heights["box_tip"]) / 2
            base, tip = self.rectangles["box_base"], self.rectangles["box_tip"]
            self.rectangles["box_mid"] = ((numpy.asarray(base) + numpy.asarray(tip)) / 2).tolist() if (
                len(base) == len(tip) == 4) else []
        self.active_rectangle = None
        self.dragged_index = None
        self.setMouseTracking(True)

    @property
    def drawing_mode(self):
        return self.active_rectangle is not None

    @property
    def points(self):
        return self.rectangles[self.active_rectangle] if self.drawing_mode else []

    def image_points(self, name="box_tip"):
        return self.project(self.rectangles[name], name)

    def image_circle_points(self, name="box_tip"):
        rectangle = self.rectangles[name]
        return self.project(inscribed_curve(rectangle), name) if len(rectangle) == 4 else []

    def project(self, points, name):
        if not points:
            return []
        world = [[*point, self.heights[name]] for point in points]
        pixels = board_mapping.project_points(world, self.pose, self.camera_matrix, self.distortion)
        return [] if pixels is None else pixels.tolist()

    def set_pose(self, pose, camera_matrix, distortion, image_size):
        self.pose, self.camera_matrix, self.distortion = pose, camera_matrix, distortion
        self.reference_size = list(image_size)
        self.update()

    def view_points(self, points, name):
        return [QtCore.QPointF((pixel[0] + 0.5) * self.display_scale[0] - 0.5,
                              (pixel[1] + 0.5) * self.display_scale[1] - 0.5)
                for pixel in self.project(points, name)]

    def view_point(self, point, name=None):
        points = self.view_points([point], name if name is not None else self.active_rectangle)
        return points[0] if points else None

    def image_point(self, position):
        if self.pose is None:
            return None
        pixel = [max(0.0, min((position.x() + 0.5) / self.display_scale[0] - 0.5,
                             self.reference_size[0] - 1.0)),
                 max(0.0, min((position.y() + 0.5) / self.display_scale[1] - 0.5,
                             self.reference_size[1] - 1.0))]
        point = board_mapping.position_on_plane(pixel, self.pose, self.camera_matrix,
                                                self.distortion, self.heights[self.active_rectangle])
        return None if point is None else point[:2].tolist()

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
        if name not in RECTANGLE_COLORS:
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

    def save_rectangles(self):
        try:
            config = yaml_helpers.load(self.path)
            for name, points in self.rectangles.items():
                if len(points) == 4:
                    self.rectangles[name] = ordered_corners(points)
            config["rectangles"] = {
                name: {"z": round(self.heights[name], 5),
                       "corners": numpy.round(points, 5).tolist() if len(points) == 4 else []}
                for name, points in self.rectangles.items()}
            yaml_helpers.save(self.path, config)
        except (OSError, ValueError) as error:
            logging.error("Cannot save rectangle to %s: %s", self.path, error)
            self.message.emit(f"Cannot save rectangle: {error}")

    def finish_drag(self):
        if self.dragged_index is not None:
            self.dragged_index = None
            self.save_rectangles()

    def undo_corner(self):
        if self.drawing_mode and self.pose is not None and self.points:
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
            if not self.show_outlines and name != self.active_rectangle:
                continue
            points = self.view_points(rectangle, name)
            if not points:
                continue
            polygon = QtGui.QPolygonF(points)
            color = QtGui.QColor(RECTANGLE_COLORS[name])
            if len(rectangle) == 4:
                if self.circle:
                    painter.setPen(QtGui.QPen(color, 1, QtCore.Qt.DashLine))
                    painter.drawPolygon(polygon)
                    curve = self.view_points(inscribed_curve(rectangle), name)
                    polygon = QtGui.QPolygonF(curve)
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
        if self.pose is None:
            self.message.emit("Rectangle editing needs visible box ArUco markers.")
            event.accept()
            return
        self.dragged_index = self.point_at(QtCore.QPointF(event.pos()))
        if self.dragged_index is not None:
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        elif len(self.points) < 4:
            point = self.image_point(event.pos())
            if point is None:
                height = self.heights[self.active_rectangle] * 1000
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
