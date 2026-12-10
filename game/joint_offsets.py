"""Interpolate, display, and adjust joint1–joint4 calibration offsets in degrees."""

import cv2
import numpy
import scipy.spatial
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4")

FORCE_CLOSEST = False


class OffsetMap:
    """Cache offsets at field IDs or, without field_positions, saved XYZ positions."""

    def __init__(self, records, field_positions=None):
        # The most recent record wins if a position has been saved twice.
        unique = {}
        for record in records:
            if field_positions is None:
                position = numpy.asarray(record["position"], dtype=float)
                if position.shape != (3,) or not numpy.isfinite(position).all():
                    raise ValueError("Offset markers need three finite world coordinates in metres.")
            else:
                field_id = record["field_id"]
                if type(field_id) is not int or not 0 <= field_id < len(field_positions):
                    raise ValueError("Offset markers need a valid field ID.")
                position = numpy.asarray(field_positions[field_id], dtype=float)
            point = position[:2]
            values = numpy.asarray([record["joint_offsets_deg"][joint] for joint in ARM_JOINTS], dtype=float)
            if (point.shape != (2,) or values.shape != (4,)
                    or not numpy.isfinite(point).all() or not numpy.isfinite(values).all()):
                raise ValueError("Offset markers need finite world XY and four joint angles in degrees.")
            unique[tuple(point)] = values
        self.points = numpy.asarray(list(unique), dtype=float).reshape(-1, 2)
        self.values = numpy.asarray(list(unique.values()), dtype=float).reshape(-1, 4)
        self.triangles = numpy.empty((0, 3), dtype=int)
        self.edges = numpy.empty((0, 2), dtype=int)
        self.boundary_edges = self.edges
        self.inverse_triangles = numpy.empty((0, 2, 2))
        count = len(self.points)
        if count < 2:
            return
        centered = self.points - self.points.mean(axis=0)
        _left, singular_values, axes = numpy.linalg.svd(centered, full_matrices=False)
        if count == 2 or singular_values[1] <= singular_values[0] * 1e-10:
            order = numpy.argsort(centered @ axes[0])
            self.edges = numpy.column_stack((order[:-1], order[1:]))
            self.boundary_edges = self.edges
            return
        if count == 3:
            self.triangles = numpy.array([[0, 1, 2]])
        else:
            try:
                self.triangles = scipy.spatial.Delaunay(self.points).simplices.copy()
            except scipy.spatial.QhullError as error:
                raise ValueError("Could not triangulate the saved offset markers.") from error
        corners = self.points[self.triangles]
        self.inverse_triangles = numpy.linalg.inv(numpy.stack(
            (corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=-1))
        edges = numpy.sort(numpy.concatenate((self.triangles[:, [0, 1]],
                                             self.triangles[:, [1, 2]],
                                             self.triangles[:, [2, 0]])), axis=1)
        self.edges, counts = numpy.unique(edges, axis=0, return_counts=True)
        self.boundary_edges = self.edges[counts == 1]


def interpolate(position, offset_map):
    """Return four degree offsets for world XY (or XYZ), clamped to the saved area.

    FORCE_CLOSEST returns the nearest marker's saved offsets using world XY.
    Otherwise, zero markers return zeros, one returns its saved offsets, two use the closest
    point on their segment, and triangles use barycentric coordinates. Outside a
    triangulation, use the closest outer edge. Collinear markers form a chain.
    """
    point = numpy.asarray(position, dtype=float)
    if point.shape not in ((2,), (3,)) or not numpy.isfinite(point).all():
        raise ValueError("Interpolation needs a finite world XY or XYZ position.")
    point = point[:2]
    count = len(offset_map.points)
    if count == 0:
        return numpy.zeros(4)
    if count == 1:
        return offset_map.values[0].copy()
    distances = numpy.sum((offset_map.points - point) ** 2, axis=1)
    nearest = int(numpy.argmin(distances))
    if FORCE_CLOSEST or distances[nearest] <= 1e-24:
        return offset_map.values[nearest].copy()
    if len(offset_map.triangles):
        origins = offset_map.points[offset_map.triangles[:, 0]]
        tail = numpy.einsum("nij,nj->ni", offset_map.inverse_triangles, point - origins)
        weights = numpy.column_stack((1.0 - tail.sum(axis=1), tail))
        inside = numpy.flatnonzero(numpy.all(weights >= -1e-10, axis=1))
        if len(inside):
            index = int(inside[0])
            barycentric = numpy.clip(weights[index], 0.0, 1.0)
            barycentric /= barycentric.sum()
            return barycentric @ offset_map.values[offset_map.triangles[index]]
    edges = offset_map.boundary_edges
    starts = offset_map.points[edges[:, 0]]
    directions = offset_map.points[edges[:, 1]] - starts
    fractions = numpy.clip(numpy.sum((point - starts) * directions, axis=1) /
                           numpy.sum(directions * directions, axis=1), 0.0, 1.0)
    closest = starts + fractions[:, None] * directions
    index = int(numpy.argmin(numpy.sum((closest - point) ** 2, axis=1)))
    first, second = edges[index]
    fraction = fractions[index]
    return (1.0 - fraction) * offset_map.values[first] + fraction * offset_map.values[second]


def draw(image, offset_map, project, board_height):
    """Draw cached segments or triangle edges onto the current camera preview.

    project maps world XYZ to preview pixels, or returns None behind the camera.
    The camera projection can change every frame without rebuilding the mesh.
    """
    projected = [project([*point, board_height]) for point in offset_map.points]
    height, width = image.shape[:2]
    for first, second in offset_map.edges:
        start, end = projected[first], projected[second]
        if start is None or end is None:
            continue
        points = numpy.asarray([start, end], dtype=float)
        if not numpy.isfinite(points).all() or numpy.abs(points).max() > 1e8:
            continue
        start, end = (tuple(map(int, point)) for point in points.round())
        visible, start, end = cv2.clipLine((0, 0, width, height), start, end)
        if visible:
            cv2.line(image, start, end, (0, 0, 0), 1, cv2.LINE_AA)


class JointOffsetControls(QtWidgets.QWidget):
    message = QtCore.pyqtSignal(str)

    def __init__(self, sender, *, tilt_degrees_for_position, is_menu_open=None, compact=False, parent=None):
        super().__init__(parent)
        self.sender = sender
        self.tilt_degrees_for_position = tilt_degrees_for_position
        self.is_menu_open = is_menu_open or (lambda: getattr(self.window(), "menu_open", False))
        self.last_move_position = None
        layout = QtWidgets.QGridLayout(self) if compact else QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.position_label = QtWidgets.QLabel("Last move to position: —")
        self.position_label.setWordWrap(compact)
        if compact:
            layout.addWidget(self.position_label, 0, 0, 1, 2)
        else:
            layout.addWidget(self.position_label, 1)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(350)
        self.timer.timeout.connect(self.apply_offsets)
        self.edits = []
        for index, joint in enumerate(ARM_JOINTS, start=1):
            label = QtWidgets.QLabel(f"{joint} offset (°)")
            if compact:
                layout.addWidget(label, index, 0)
            else:
                layout.addWidget(label)
            edit = QtWidgets.QLineEdit("0")
            edit.setObjectName(f"offset_{joint}")
            edit.setMaximumWidth(90)
            validator = QtGui.QDoubleValidator(-5.0, 5.0, 3, edit)
            validator.setNotation(QtGui.QDoubleValidator.StandardNotation)
            validator.setLocale(QtCore.QLocale.c())
            edit.setValidator(validator)
            edit.setEnabled(False)
            edit.textChanged.connect(lambda _text: self.timer.start())
            if compact:
                layout.addWidget(edit, index, 1)
            else:
                layout.addWidget(edit)
            self.edits.append(edit)
        self.save_button = QtWidgets.QPushButton("save offsets")
        self.save_button.setEnabled(False)
        if compact:
            layout.addWidget(self.save_button, len(ARM_JOINTS) + 1, 0, 1, 2)
        else:
            layout.addWidget(self.save_button)

    def values(self):
        if self.last_move_position is None or not all(edit.hasAcceptableInput() for edit in self.edits):
            return None
        try:
            values = numpy.array([float(edit.text()) for edit in self.edits])
        except ValueError:
            return None
        return values if numpy.isfinite(values).all() else None

    def update_offsets(self):
        if self.last_move_position is not self.sender.last_successful_calibration_target_m:
            self.last_move_position = self.sender.last_successful_calibration_target_m
            self.timer.stop()
            values = self.sender.confirmed_joint_offsets_degrees
            for index, edit in enumerate(self.edits):
                edit.blockSignals(True)
                edit.setText("0" if values is None else f"{values[index]:.3f}")
                edit.blockSignals(False)
                edit.setEnabled(self.last_move_position is not None)
            text = "Last move to position: —"
            if self.last_move_position is not None:
                x, y, z = self.last_move_position * 1000.0
                text = f"Last move to position (mm): X={x:.2f} Y={y:.2f} Z={z:.2f}"
            self.position_label.setText(text)
        offsets = self.values()
        confirmed = self.sender.confirmed_joint_offsets_degrees
        self.save_button.setEnabled(
            self.sender.pending_operation_future is None and not self.timer.isActive()
            and offsets is not None and confirmed is not None
            and numpy.allclose(offsets, confirmed, rtol=0, atol=1e-9))

    def apply_offsets(self):
        offsets = self.values()
        if offsets is None or self.last_move_position is not self.sender.last_successful_calibration_target_m:
            return
        if self.sender.pending_operation_future is not None or self.is_menu_open():
            self.timer.start()
            return
        if self.sender.confirmed_joint_offsets_degrees is not None and numpy.allclose(
                offsets, self.sender.confirmed_joint_offsets_degrees, rtol=0, atol=1e-9):
            return
        gripper_tilt_degrees = self.tilt_degrees_for_position(self.last_move_position)
        if gripper_tilt_degrees is None:
            return
        self.message.emit(self.sender.adjust(
            self.last_move_position, gripper_tilt_degrees=gripper_tilt_degrees, joint_offsets_degrees=offsets))
        self.update_offsets()
