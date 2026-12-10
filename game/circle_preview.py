"""Edit named robot-space circles projected onto the Dice image."""

import logging
import pathlib

import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui

import yaml_helpers
import camera_mapping
import preview_dialog


CIRCLE_COLORS = {"bowl_tip": "yellow"}


def ordered_corners(points):
    """Top-left, top-right, bottom-right, bottom-left; robot -X is up, -Y is left."""
    rows = sorted(points, key=lambda point: (point[0], point[1]))
    return sorted(rows[:2], key=lambda point: point[1]) + sorted(rows[2:], key=lambda point: -point[1])


def inscribed_curve(corners):
    """Sample four cubic Bezier arcs tangent to the four-corner boundary's side midpoints."""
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


class CirclePreview(preview_dialog.ImagePreview):
    drawing_mode_changed = QtCore.pyqtSignal(bool)
    context_menu = QtCore.pyqtSignal(object, object)
    message = QtCore.pyqtSignal(str)

    def __init__(self, path, config, circle=False, *, editable=True):
        super().__init__()
        self.path = pathlib.Path(path)
        self.circle = circle
        self.editable = editable
        self.show_outlines = True
        circles = config.get("circles", {})
        if not isinstance(circles, dict):
            raise ValueError("Expected named circles in the bowl configuration.")
        self.circles = {}
        self.heights = {}
        self.pose = None
        self.camera_matrix = self.distortion = None
        self.reference_size = [1, 1]
        for name in CIRCLE_COLORS:
            circle = circles.get(name)
            if not isinstance(circle, dict) or "z" not in circle or "corners" not in circle:
                raise ValueError(f"{name} needs a Z height and XY corners.")
            height = float(circle["z"])
            points = numpy.asarray(circle["corners"], dtype=float)
            if not numpy.isfinite(height) or (points.size and (
                    points.shape != (4, 2) or not numpy.isfinite(points).all())):
                raise ValueError(f"{name} needs a finite Z height and four finite XY corners.")
            self.heights[name] = height
            self.circles[name] = ordered_corners(points.tolist()) if points.size else []
        self.active_circle = None
        self.dragged_index = None
        self.setMouseTracking(True)

    @property
    def drawing_mode(self):
        return self.active_circle is not None

    @property
    def points(self):
        return self.circles[self.active_circle] if self.drawing_mode else []

    def image_points(self, name="bowl_tip"):
        return self.project(self.circles[name], name)

    def image_circle_points(self, name="bowl_tip"):
        circle = self.circles[name]
        return self.project(inscribed_curve(circle), name) if len(circle) == 4 else []

    def project(self, points, name):
        if points:
            world_points_m = [[*point, self.heights[name]] for point in points]
            projected_pixels = camera_mapping.project_points(world_points_m, self.pose, self.camera_matrix, self.distortion)
            return [] if projected_pixels is None else projected_pixels.tolist()
        else:  # There are no circle points to project.
            return []

    def set_pose(self, pose, camera_matrix, distortion, image_size):
        self.pose, self.camera_matrix, self.distortion = pose, camera_matrix, distortion
        self.reference_size = list(image_size)
        self.update()

    def view_points(self, points, name):
        return [QtCore.QPointF((pixel[0] + 0.5) * self.display_scale[0] - 0.5,
                              (pixel[1] + 0.5) * self.display_scale[1] - 0.5)
                for pixel in self.project(points, name)]

    def view_point(self, point, name=None):
        points = self.view_points([point], name if name is not None else self.active_circle)
        return points[0] if points else None

    def image_point(self, position):
        if self.pose is not None:
            pixel = [max(0.0, min((position.x() + 0.5) / self.display_scale[0] - 0.5,
                                 self.reference_size[0] - 1.0)),
                     max(0.0, min((position.y() + 0.5) / self.display_scale[1] - 0.5,
                                 self.reference_size[1] - 1.0))]
            point = camera_mapping.position_on_plane(pixel, self.pose, self.camera_matrix,
                                                    self.distortion, self.heights[self.active_circle])
            return None if point is None else point[:2].tolist()
        else:  # There is no camera pose for editing world coordinates.
            return None

    def point_at(self, position):
        selected_corner_index = None
        for index, point in enumerate(self.points):
            view_point = self.view_point(point)
            if view_point is not None:
                delta = view_point - position
                if delta.x() ** 2 + delta.y() ** 2 <= 12 ** 2:
                    selected_corner_index = index
                    break
        return selected_corner_index

    def start_drawing(self, name):
        if self.editable:
            if name not in CIRCLE_COLORS:
                raise ValueError(f"Unknown circle: {name}")
            self.finish_drag()
            self.active_circle = name
            self.setCursor(QtCore.Qt.CrossCursor)
            self.update()
            self.drawing_mode_changed.emit(True)

    def stop_drawing(self):
        self.finish_drag()
        self.active_circle = None
        self.setCursor(QtCore.Qt.ArrowCursor)
        self.update()
        self.drawing_mode_changed.emit(False)

    def save_circles(self):
        if self.editable:
            try:
                bowl_configuration = yaml_helpers.load(self.path)
                for name, points in self.circles.items():
                    if len(points) == 4:
                        self.circles[name] = ordered_corners(points)
                bowl_configuration["circles"] = {
                    name: {"z": round(self.heights[name], 5),
                           "corners": numpy.round(points, 5).tolist() if len(points) == 4 else []}
                    for name, points in self.circles.items()}
                yaml_helpers.save(self.path, bowl_configuration)
            except (OSError, ValueError) as error:
                logging.error("Cannot save circle to %s: %s", self.path, error)
                self.message.emit(f"Cannot save circle: {error}")

    def finish_drag(self):
        if self.dragged_index is not None:
            self.dragged_index = None
            self.save_circles()

    def undo_corner(self):
        if self.drawing_mode and self.pose is not None and self.points:
            self.finish_drag()
            self.points.pop()
            self.save_circles()
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.pixmap() is not None and (not self.pixmap().isNull()):
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            for name, circle in self.circles.items():
                if self.show_outlines or name == self.active_circle:
                    points = self.view_points(circle, name)
                    if points:
                        polygon = QtGui.QPolygonF(points)
                        color = QtGui.QColor(CIRCLE_COLORS[name])
                        if len(circle) == 4:
                            if self.circle:
                                painter.setPen(QtGui.QPen(color, 1, QtCore.Qt.DashLine))
                                painter.drawPolygon(polygon)
                                curve = self.view_points(inscribed_curve(circle), name)
                                polygon = QtGui.QPolygonF(curve)
                            painter.setPen(QtGui.QPen(QtGui.QColor("black"), 4))
                            painter.drawPolygon(polygon)
                            painter.setPen(QtGui.QPen(color, 2))
                            painter.drawPolygon(polygon)
                        elif name == self.active_circle:
                            painter.setPen(QtGui.QPen(color, 2, QtCore.Qt.DashLine))
                            painter.drawPolyline(polygon)
                        else:  # An incomplete, inactive circle has no outline or label.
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
            if position is not None:
                painter.setPen(QtGui.QPen(QtGui.QColor("black"), 1))
                color = QtGui.QColor(CIRCLE_COLORS[self.active_circle])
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
        if self.drawing_mode and event.button() == QtCore.Qt.LeftButton and (self.pixmap() is not None):
            if self.pose is not None:
                self.dragged_index = self.point_at(QtCore.QPointF(event.pos()))
                if self.dragged_index is not None:
                    self.setCursor(QtCore.Qt.ClosedHandCursor)
                elif len(self.points) < 4:
                    point = self.image_point(event.pos())
                    if point is not None:
                        self.points.append(point)
                        if len(self.points) == 4:
                            self.save_circles()
                    else:  # The clicked pixel cannot be mapped to the circle plane.
                        height = self.heights[self.active_circle] * 1000
                        self.message.emit(f"Cannot map this image point onto {self.active_circle} at Z = {height:g} mm.")
                        event.accept()
                        return
                self.update()
                event.accept()
            else:  # The bowl pose is unavailable for editing.
                self.message.emit("Circle editing needs visible bowl ArUco markers.")
                event.accept()
        else:  # This event belongs to the base image widget.
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.drawing_mode:
            if self.dragged_index is not None:
                point = self.image_point(event.pos())
                if point is not None:
                    self.points[self.dragged_index] = point
                    self.update()
            else:  # No corner is being dragged; update the hover cursor.
                hovered_corner_index = self.point_at(QtCore.QPointF(event.pos()))
                self.setCursor(QtCore.Qt.OpenHandCursor if hovered_corner_index is not None else QtCore.Qt.CrossCursor)
            event.accept()
        else:  # Circle drawing is inactive; forward the mouse move.
            super().mouseMoveEvent(event)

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
        else:  # Forward releases outside circle drawing to the base widget.
            super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        if self.editable and self.pixmap() is not None and (not self.pixmap().isNull()):
            position = QtCore.QPointF((event.pos().x() + 0.5) / self.display_scale[0] - 0.5,
                                     (event.pos().y() + 0.5) / self.display_scale[1] - 0.5)
            self.context_menu.emit(position, event.globalPos())
            event.accept()
