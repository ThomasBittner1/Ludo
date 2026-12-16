"""Display C++ calibration topology and edit persisted calibration settings."""

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4")


def draw(image, positions_m, edge_indices, project, height_m):
    """Project the calibration edges returned by C++ without rebuilding the mesh."""
    projected_positions_px = [project([position_m.x, position_m.y, height_m]) for position_m in positions_m]
    image_height_px, image_width_px = image.shape[:2]
    for first_index, second_index in zip(edge_indices[::2], edge_indices[1::2]):
        start_position_px = projected_positions_px[first_index]
        end_position_px = projected_positions_px[second_index]
        if start_position_px is not None and end_position_px is not None:
            segment_positions_px = numpy.asarray([start_position_px, end_position_px], dtype=float)
            if numpy.isfinite(segment_positions_px).all() and (numpy.abs(segment_positions_px).max() <= 100000000.0):
                start_position_px, end_position_px = (tuple(map(int, point)) for point in segment_positions_px.round())
                visible, start_position_px, end_position_px = cv2.clipLine(
                    (0, 0, image_width_px, image_height_px), start_position_px, end_position_px)
                if visible:
                    cv2.line(image, start_position_px, end_position_px, (0, 0, 0), 1, cv2.LINE_AA)


class JointOffsetControls(QtWidgets.QWidget):
    message = QtCore.pyqtSignal(str)

    def __init__(self, sender, *, tilt_degrees_for_position, is_menu_open, parent=None):
        super().__init__(parent)
        self.sender = sender
        self.tilt_degrees_for_position = tilt_degrees_for_position
        self.is_menu_open = is_menu_open
        self.last_calibration_target_m = None
        self.last_displayed_offsets_degrees = None
        layout = QtWidgets.QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.position_label = QtWidgets.QLabel("Last move to position: —")
        self.position_label.setWordWrap(True)
        layout.addWidget(self.position_label, 0, 0, 1, 2)
        self.offset_apply_timer = QtCore.QTimer(self)
        self.offset_apply_timer.setSingleShot(True)
        self.offset_apply_timer.setInterval(350)
        self.offset_apply_timer.timeout.connect(self.apply_offsets)
        self.offset_edits = []
        for index, joint in enumerate(ARM_JOINTS, start=1):
            label = QtWidgets.QLabel(f"{joint} offset (°)")
            layout.addWidget(label, index, 0)
            edit = QtWidgets.QLineEdit("0")
            edit.setObjectName(f"offset_{joint}")
            edit.setMaximumWidth(90)
            validator = QtGui.QDoubleValidator(-5.0, 5.0, 3, edit)
            validator.setNotation(QtGui.QDoubleValidator.StandardNotation)
            validator.setLocale(QtCore.QLocale.c())
            edit.setValidator(validator)
            edit.setEnabled(False)
            edit.textChanged.connect(lambda _text: self.offset_apply_timer.start())
            layout.addWidget(edit, index, 1)
            self.offset_edits.append(edit)
        self.restore_button = QtWidgets.QPushButton("Restore settings")
        self.restore_button.setEnabled(False)
        layout.addWidget(self.restore_button, len(ARM_JOINTS) + 1, 0, 1, 2)

    def values(self):
        if (self.last_calibration_target_m is not None and self.sender.confirmed_joint_offsets_degrees is not None
                and all((edit.hasAcceptableInput() for edit in self.offset_edits))):
            try:
                joint_offsets_degrees = numpy.array([float(edit.text()) for edit in self.offset_edits])
            except ValueError:
                return None
            else:  # All entered offsets were parsed as numbers.
                return joint_offsets_degrees if numpy.isfinite(joint_offsets_degrees).all() else None
        else:  # The target is missing or an offset input is invalid.
            return None

    def update_offsets(self):
        if (self.last_calibration_target_m is not self.sender.last_successful_calibration_target_m
                or self.last_displayed_offsets_degrees is not self.sender.confirmed_joint_offsets_degrees):
            self.last_calibration_target_m = self.sender.last_successful_calibration_target_m
            self.offset_apply_timer.stop()
            confirmed_offsets_degrees = self.sender.confirmed_joint_offsets_degrees
            self.last_displayed_offsets_degrees = confirmed_offsets_degrees
            for index, edit in enumerate(self.offset_edits):
                edit.blockSignals(True)
                edit.setText("0" if confirmed_offsets_degrees is None else f"{confirmed_offsets_degrees[index]:.3f}")
                edit.blockSignals(False)
                edit.setEnabled(self.last_calibration_target_m is not None and confirmed_offsets_degrees is not None)
            text = "Last move to position: —"
            if self.last_calibration_target_m is not None:
                x, y, z = self.last_calibration_target_m * 1000.0
                text = f"Last move to position (mm): X={x:.2f} Y={y:.2f} Z={z:.2f}"
            self.position_label.setText(text)
        self.restore_button.setEnabled(
            self.sender.joint_calibration_settings.settings_changed and self.sender.pending_operation_future is None)

    def apply_offsets(self):
        requested_offsets_degrees = self.values()
        if (requested_offsets_degrees is not None and
                self.last_calibration_target_m is self.sender.last_successful_calibration_target_m):
            if self.sender.pending_operation_future is None and (not self.is_menu_open()):
                if (self.sender.confirmed_joint_offsets_degrees is None or
                        not numpy.allclose(requested_offsets_degrees, self.sender.confirmed_joint_offsets_degrees, rtol=0, atol=1e-09)):
                    gripper_tilt_degrees = self.tilt_degrees_for_position(self.last_calibration_target_m)
                    if gripper_tilt_degrees is not None:
                        self.message.emit(self.sender.apply_joint_calibration(
                            self.last_calibration_target_m, gripper_tilt_degrees=gripper_tilt_degrees, joint_offsets_degrees=requested_offsets_degrees))
                        self.update_offsets()
            else:  # A robot request or open menu delays applying the offsets.
                self.offset_apply_timer.start()
