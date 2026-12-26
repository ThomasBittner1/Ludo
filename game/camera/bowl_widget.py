"""Display and edit robot-space bowl outlines projected onto the dice image."""

import logging
import pathlib

import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui

import helpers
import camera.camera_mapping
import camera.preview_dialog


BOWL_OUTLINE_COLOR = "yellow"


def ordered_corners(points):
    """Top-left, top-right, bottom-right, bottom-left; robot -X is up, -Y is left."""
    rows = sorted(points, key=lambda point: (point[0], point[1]))
    return sorted(rows[:2], key=lambda point: point[1]) + sorted(rows[2:], key=lambda point: -point[1])


def sample_bowl_outline(corners):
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


class BowlOutlineWidget(camera.preview_dialog.ImagePreview):
    outline_editing_changed = QtCore.pyqtSignal(bool)
    outline_changed = QtCore.pyqtSignal()
    context_menu = QtCore.pyqtSignal(object, object)
    message = QtCore.pyqtSignal(str)

    def __init__(self, path, config, *, editable=True):
        super().__init__()
        self.path = pathlib.Path(path)
        self.editable = editable
        self.show_outlines = True
        circles = config.get("circles", {})
        if not isinstance(circles, dict):
            raise ValueError("Expected named circles in the bowl configuration.")
        self.robot_to_camera_pose = None
        self.camera_matrix = self.distortion = None
        self.reference_size = [1, 1]
        bowl_outline = circles.get("bowl_tip")
        if not isinstance(bowl_outline, dict) or "z" not in bowl_outline or "corners" not in bowl_outline:
            raise ValueError("bowl_tip needs a Z height and XY corners.")
        self.bowl_outline_height_m = float(bowl_outline["z"])
        bowl_outline_corners = numpy.asarray(bowl_outline["corners"], dtype=float)
        if not numpy.isfinite(self.bowl_outline_height_m) or (bowl_outline_corners.size and (
                bowl_outline_corners.shape != (4, 2) or not numpy.isfinite(bowl_outline_corners).all())):
            raise ValueError("bowl_tip needs a finite Z height and four finite XY corners.")
        self.bowl_outline_corners = ordered_corners(bowl_outline_corners.tolist()) if bowl_outline_corners.size else []
        self.outline_editing = False
        self.dragged_corner_index = None
        self.setMouseTracking(True)

    def image_points(self):
        return self.project(self.bowl_outline_corners)

    def image_outline_points(self):
        return self.project(sample_bowl_outline(self.bowl_outline_corners)) if len(self.bowl_outline_corners) == 4 else []

    def project(self, points):
        if points:
            world_points_m = [[*point, self.bowl_outline_height_m] for point in points]
            projected_pixels = camera.camera_mapping.project_points(world_points_m, self.robot_to_camera_pose, self.camera_matrix, self.distortion)
            return [] if projected_pixels is None else projected_pixels.tolist()
        else:  # There are no outline points to project.
            return []

    def set_robot_to_camera_pose(self, robot_to_camera_pose, camera_matrix, distortion, image_size):
        self.robot_to_camera_pose, self.camera_matrix, self.distortion = robot_to_camera_pose, camera_matrix, distortion
        self.reference_size = list(image_size)
        self.update()

    def view_points(self, points):
        return [self.view_position(QtCore.QPointF(float(pixel[0]), float(pixel[1])))
                for pixel in self.project(points)]

    def view_point(self, point):
        points = self.view_points([point])
        return points[0] if points else None

    def image_point(self, position):
        if self.robot_to_camera_pose is not None:
            source_position = self.source_position(position)
            pixel = [max(0.0, min(source_position.x(), self.reference_size[0] - 1.0)),
                     max(0.0, min(source_position.y(), self.reference_size[1] - 1.0))]
            point = camera.camera_mapping.position_on_plane(pixel, self.robot_to_camera_pose, self.camera_matrix,
                                                    self.distortion, self.bowl_outline_height_m)
            return None if point is None else point[:2].tolist()
        else:  # There is no robot-to-camera pose for editing world coordinates.
            return None

    def point_at(self, position):
        selected_corner_index = None
        for index, point in enumerate(self.bowl_outline_corners):
            view_point = self.view_point(point)
            if view_point is not None:
                delta = view_point - position
                if delta.x() ** 2 + delta.y() ** 2 <= 12 ** 2:
                    selected_corner_index = index
                    break
        return selected_corner_index

    def start_outline_editing(self):
        if self.editable:
            self.finish_drag()
            self.outline_editing = True
            self.setCursor(QtCore.Qt.CrossCursor)
            self.update()
            self.outline_editing_changed.emit(True)

    def stop_outline_editing(self):
        self.finish_drag()
        self.outline_editing = False
        self.setCursor(QtCore.Qt.ArrowCursor)
        self.update()
        self.outline_editing_changed.emit(False)

    def save_outlines(self):
        if self.editable:
            try:
                bowl_configuration = helpers.load_yaml(self.path)
                if len(self.bowl_outline_corners) == 4:
                    self.bowl_outline_corners = ordered_corners(self.bowl_outline_corners)
                bowl_configuration["circles"] = {
                    "bowl_tip": {"z": round(self.bowl_outline_height_m, 5),
                                 "corners": numpy.round(self.bowl_outline_corners, 5).tolist()
                                 if len(self.bowl_outline_corners) == 4 else []}}
                helpers.save_yaml(self.path, bowl_configuration)
                self.outline_changed.emit()
            except (OSError, ValueError) as error:
                logging.error("Cannot save bowl outline to %s: %s", self.path, error)
                self.message.emit(f"Cannot save bowl outline: {error}")

    def finish_drag(self):
        if self.dragged_corner_index is not None:
            self.dragged_corner_index = None
            self.save_outlines()

    def undo_corner(self):
        if self.outline_editing and self.robot_to_camera_pose is not None and self.bowl_outline_corners:
            self.finish_drag()
            self.bowl_outline_corners.pop()
            self.save_outlines()
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.pixmap() is not None and (not self.pixmap().isNull()):
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            if self.show_outlines or self.outline_editing:
                points = self.view_points(self.bowl_outline_corners)
                if points:
                    color = QtGui.QColor(BOWL_OUTLINE_COLOR)
                    if len(self.bowl_outline_corners) == 4:
                        polygon = QtGui.QPolygonF(points)
                        painter.setPen(QtGui.QPen(color, 1, QtCore.Qt.DashLine))
                        painter.drawPolygon(polygon)
                        curve = self.view_points(sample_bowl_outline(self.bowl_outline_corners))
                        polygon = QtGui.QPolygonF(curve)
                        painter.setPen(QtGui.QPen(QtGui.QColor("black"), 4))
                        painter.drawPolygon(polygon)
                        painter.setPen(QtGui.QPen(color, 2))
                        painter.drawPolygon(polygon)
                    elif self.outline_editing:
                        painter.setPen(QtGui.QPen(color, 2, QtCore.Qt.DashLine))
                        painter.drawPolyline(QtGui.QPolygonF(points))
                    if len(self.bowl_outline_corners) == 4 or self.outline_editing:
                        position = points[0] + QtCore.QPointF(9, -9)
                        path = QtGui.QPainterPath()
                        path.addText(position, painter.font(), "bowl_tip")
                        painter.setPen(QtGui.QPen(QtGui.QColor("black"), 3))
                        painter.drawPath(path)
                        painter.setPen(color)
                        painter.drawText(position, "bowl_tip")
            if self.outline_editing:
                self.draw_handles(painter)

    def draw_handles(self, painter):
        for index, point in enumerate(self.bowl_outline_corners):
            position = self.view_point(point)
            if position is not None:
                painter.setPen(QtGui.QPen(QtGui.QColor("black"), 1))
                color = QtGui.QColor(BOWL_OUTLINE_COLOR)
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
        if self.outline_editing and event.button() == QtCore.Qt.LeftButton and (self.pixmap() is not None):
            if self.robot_to_camera_pose is not None:
                self.dragged_corner_index = self.point_at(QtCore.QPointF(event.pos()))
                if self.dragged_corner_index is not None:
                    self.setCursor(QtCore.Qt.ClosedHandCursor)
                elif len(self.bowl_outline_corners) < 4:
                    point = self.image_point(event.pos())
                    if point is not None:
                        self.bowl_outline_corners.append(point)
                        if len(self.bowl_outline_corners) == 4:
                            self.save_outlines()
                    else:  # The clicked pixel cannot be mapped to the bowl outline plane.
                        bowl_outline_height_mm = self.bowl_outline_height_m * 1000
                        self.message.emit(f"Cannot map this image point onto bowl_tip at Z = {bowl_outline_height_mm:g} mm.")
                        event.accept()
                        return
                self.update()
                event.accept()
            else:  # The robot-to-camera pose is unavailable for editing.
                self.message.emit("Bowl outline editing needs visible bowl ArUco markers.")
                event.accept()
        else:  # This event belongs to the base image widget.
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.outline_editing:
            if self.dragged_corner_index is not None:
                point = self.image_point(event.pos())
                if point is not None:
                    self.bowl_outline_corners[self.dragged_corner_index] = point
                    self.update()
            else:  # No corner is being dragged; update the hover cursor.
                hovered_corner_index = self.point_at(QtCore.QPointF(event.pos()))
                self.setCursor(QtCore.Qt.OpenHandCursor if hovered_corner_index is not None else QtCore.Qt.CrossCursor)
            event.accept()
        else:  # Outline editing is inactive; forward the mouse move.
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.outline_editing and event.button() == QtCore.Qt.LeftButton:
            if self.dragged_corner_index is not None:
                point = self.image_point(event.pos())
                if point is not None:
                    self.bowl_outline_corners[self.dragged_corner_index] = point
                    self.update()
            self.finish_drag()
            self.setCursor(QtCore.Qt.CrossCursor)
            event.accept()
        else:  # Forward releases outside outline editing to the base widget.
            super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        if self.editable and self.pixmap() is not None and (not self.pixmap().isNull()):
            position = self.source_position(event.pos())
            self.context_menu.emit(position, event.globalPos())
            event.accept()
