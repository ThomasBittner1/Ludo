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
        offsets_by_position_xy_m = {}
        for record in records:
            if field_positions is not None:
                field_id = record["field_id"]
                if type(field_id) is not int or not 0 <= field_id < len(field_positions):
                    raise ValueError("Offset markers need a valid field ID.")
                position = numpy.asarray(field_positions[field_id], dtype=float)
            else:  # Bowl offsets store their world coordinates directly.
                position = numpy.asarray(record["position"], dtype=float)
                if position.shape != (3,) or not numpy.isfinite(position).all():
                    raise ValueError("Offset markers need three finite world coordinates in metres.")
            point = position[:2]
            joint_offsets_degrees = numpy.asarray([record["joint_offsets_deg"][joint] for joint in ARM_JOINTS], dtype=float)
            if (point.shape != (2,) or joint_offsets_degrees.shape != (4,)
                    or not numpy.isfinite(point).all() or not numpy.isfinite(joint_offsets_degrees).all()):
                raise ValueError("Offset markers need finite world XY and four joint angles in degrees.")
            offsets_by_position_xy_m[tuple(point)] = joint_offsets_degrees
        self.points = numpy.asarray(list(offsets_by_position_xy_m), dtype=float).reshape(-1, 2)
        self.values = numpy.asarray(list(offsets_by_position_xy_m.values()), dtype=float).reshape(-1, 4)
        self.triangles = numpy.empty((0, 3), dtype=int)
        self.edges = numpy.empty((0, 2), dtype=int)
        self.boundary_edges = self.edges
        self.inverse_triangles = numpy.empty((0, 2, 2))
        marker_count = len(self.points)
        if marker_count >= 2:
            centered_marker_positions = self.points - self.points.mean(axis=0)
            _left, singular_values, axes = numpy.linalg.svd(centered_marker_positions, full_matrices=False)
            if marker_count != 2 and (singular_values[1] > singular_values[0] * 1e-10):
                if marker_count == 3:
                    self.triangles = numpy.array([[0, 1, 2]])
                else:  # More than three markers need a Delaunay triangulation.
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
                self.edges, edge_counts = numpy.unique(edges, axis=0, return_counts=True)
                self.boundary_edges = self.edges[edge_counts == 1]
            else:  # Two or collinear markers form an ordered edge chain.
                marker_order = numpy.argsort(centered_marker_positions @ axes[0])
                self.edges = numpy.column_stack((marker_order[:-1], marker_order[1:]))
                self.boundary_edges = self.edges


def interpolate(position, offset_map):
    """Interpolate four degree offsets at world XY, clamped to the saved area.

    FORCE_CLOSEST uses the nearest marker. Otherwise triangles use barycentric
    weights, and positions outside the mesh use the closest boundary edge.
    Collinear markers form a chain; one marker is constant and no markers give zeros.
    """
    point = numpy.asarray(position, dtype=float)
    if point.shape not in ((2,), (3,)) or not numpy.isfinite(point).all():
        raise ValueError("Interpolation needs a finite world XY or XYZ position.")
    point = point[:2]
    marker_count = len(offset_map.points)
    if marker_count >= 2:
        squared_marker_distances = numpy.sum((offset_map.points - point) ** 2, axis=1)
        nearest_marker_index = int(numpy.argmin(squared_marker_distances))
        if FORCE_CLOSEST or squared_marker_distances[nearest_marker_index] <= 1e-24:
            offsets_degrees = offset_map.values[nearest_marker_index].copy()
        else:  # Interpolate within the mesh or along its nearest boundary.
            offsets_degrees = None
            if len(offset_map.triangles):
                triangle_origins = offset_map.points[offset_map.triangles[:, 0]]
                barycentric_tail = numpy.einsum("nij,nj->ni", offset_map.inverse_triangles, point - triangle_origins)
                barycentric_weights = numpy.column_stack((1.0 - barycentric_tail.sum(axis=1), barycentric_tail))
                containing_triangle_indices = numpy.flatnonzero(numpy.all(barycentric_weights >= -1e-10, axis=1))
                if len(containing_triangle_indices):
                    triangle_index = int(containing_triangle_indices[0])
                    clamped_barycentric_weights = numpy.clip(barycentric_weights[triangle_index], 0.0, 1.0)
                    clamped_barycentric_weights /= clamped_barycentric_weights.sum()
                    offsets_degrees = clamped_barycentric_weights @ offset_map.values[offset_map.triangles[triangle_index]]
            if offsets_degrees is None:
                # Outside a triangle, or on a collinear marker chain.
                edges = offset_map.boundary_edges
                edge_start_points = offset_map.points[edges[:, 0]]
                edge_directions = offset_map.points[edges[:, 1]] - edge_start_points
                edge_fractions = numpy.clip(numpy.sum((point - edge_start_points) * edge_directions, axis=1) /
                                           numpy.sum(edge_directions * edge_directions, axis=1), 0.0, 1.0)
                closest_edge_points = edge_start_points + edge_fractions[:, None] * edge_directions
                edge_index = int(numpy.argmin(numpy.sum((closest_edge_points - point) ** 2, axis=1)))
                first_marker_index, second_marker_index = edges[edge_index]
                edge_fraction = edge_fractions[edge_index]
                offsets_degrees = ((1.0 - edge_fraction) * offset_map.values[first_marker_index]
                                   + edge_fraction * offset_map.values[second_marker_index])
    elif marker_count == 1:
        offsets_degrees = offset_map.values[0].copy()
    else:  # No calibration markers have been saved.
        offsets_degrees = numpy.zeros(4)
    return offsets_degrees


def draw(image, offset_map, project, board_height):
    """Draw cached segments or triangle edges onto the current camera preview.

    project maps world XYZ to preview pixels, or returns None behind the camera.
    The camera projection can change every frame without rebuilding the mesh.
    """
    projected = [project([*point, board_height]) for point in offset_map.points]
    height, width = image.shape[:2]
    for first, second in offset_map.edges:
        start, end = projected[first], projected[second]
        if start is not None and end is not None:
            points = numpy.asarray([start, end], dtype=float)
            if numpy.isfinite(points).all() and (numpy.abs(points).max() <= 100000000.0):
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
        self.last_calibration_target_m = None
        layout = QtWidgets.QGridLayout(self) if compact else QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.position_label = QtWidgets.QLabel("Last move to position: —")
        self.position_label.setWordWrap(compact)
        if compact:
            layout.addWidget(self.position_label, 0, 0, 1, 2)
        else:  # The standard controls use a horizontal layout.
            layout.addWidget(self.position_label, 1)
        self.offset_apply_timer = QtCore.QTimer(self)
        self.offset_apply_timer.setSingleShot(True)
        self.offset_apply_timer.setInterval(350)
        self.offset_apply_timer.timeout.connect(self.apply_offsets)
        self.offset_edits = []
        for index, joint in enumerate(ARM_JOINTS, start=1):
            label = QtWidgets.QLabel(f"{joint} offset (°)")
            if compact:
                layout.addWidget(label, index, 0)
            else:  # Place the joint label in the horizontal layout.
                layout.addWidget(label)
            edit = QtWidgets.QLineEdit("0")
            edit.setObjectName(f"offset_{joint}")
            edit.setMaximumWidth(90)
            validator = QtGui.QDoubleValidator(-5.0, 5.0, 3, edit)
            validator.setNotation(QtGui.QDoubleValidator.StandardNotation)
            validator.setLocale(QtCore.QLocale.c())
            edit.setValidator(validator)
            edit.setEnabled(False)
            edit.textChanged.connect(lambda _text: self.offset_apply_timer.start())
            if compact:
                layout.addWidget(edit, index, 1)
            else:  # Place the offset input in the horizontal layout.
                layout.addWidget(edit)
            self.offset_edits.append(edit)
        self.save_button = QtWidgets.QPushButton("save offsets")
        self.save_button.setEnabled(False)
        if compact:
            layout.addWidget(self.save_button, len(ARM_JOINTS) + 1, 0, 1, 2)
        else:  # Place the save button in the horizontal layout.
            layout.addWidget(self.save_button)

    def values(self):
        if (self.last_calibration_target_m is not None and
                all((edit.hasAcceptableInput() for edit in self.offset_edits))):
            try:
                joint_offsets_degrees = numpy.array([float(edit.text()) for edit in self.offset_edits])
            except ValueError:
                return None
            else:  # All entered offsets were parsed as numbers.
                return joint_offsets_degrees if numpy.isfinite(joint_offsets_degrees).all() else None
        else:  # The target is missing or an offset input is invalid.
            return None

    def update_offsets(self):
        if self.last_calibration_target_m is not self.sender.last_successful_calibration_target_m:
            self.last_calibration_target_m = self.sender.last_successful_calibration_target_m
            self.offset_apply_timer.stop()
            confirmed_offsets_degrees = self.sender.confirmed_joint_offsets_degrees
            for index, edit in enumerate(self.offset_edits):
                edit.blockSignals(True)
                edit.setText("0" if confirmed_offsets_degrees is None else f"{confirmed_offsets_degrees[index]:.3f}")
                edit.blockSignals(False)
                edit.setEnabled(self.last_calibration_target_m is not None)
            text = "Last move to position: —"
            if self.last_calibration_target_m is not None:
                x, y, z = self.last_calibration_target_m * 1000.0
                text = f"Last move to position (mm): X={x:.2f} Y={y:.2f} Z={z:.2f}"
            self.position_label.setText(text)
        requested_offsets_degrees = self.values()
        confirmed_offsets_degrees = self.sender.confirmed_joint_offsets_degrees
        self.save_button.setEnabled(
            self.sender.pending_operation_future is None and not self.offset_apply_timer.isActive()
            and requested_offsets_degrees is not None and confirmed_offsets_degrees is not None
            and numpy.allclose(requested_offsets_degrees, confirmed_offsets_degrees, rtol=0, atol=1e-9))

    def apply_offsets(self):
        requested_offsets_degrees = self.values()
        if (requested_offsets_degrees is not None and
                self.last_calibration_target_m is self.sender.last_successful_calibration_target_m):
            if self.sender.pending_operation_future is None and (not self.is_menu_open()):
                if (self.sender.confirmed_joint_offsets_degrees is None or
                        not numpy.allclose(requested_offsets_degrees, self.sender.confirmed_joint_offsets_degrees, rtol=0, atol=1e-09)):
                    gripper_tilt_degrees = self.tilt_degrees_for_position(self.last_calibration_target_m)
                    if gripper_tilt_degrees is not None:
                        self.message.emit(self.sender.adjust(
                            self.last_calibration_target_m, gripper_tilt_degrees=gripper_tilt_degrees, joint_offsets_degrees=requested_offsets_degrees))
                        self.update_offsets()
            else:  # A robot request or open menu delays applying the offsets.
                self.offset_apply_timer.start()
