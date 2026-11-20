"""Shared controls for adjusting and recording joint offsets at a reached target."""

import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import map_offset


class JointOffsetControls(QtWidgets.QWidget):
    message = QtCore.pyqtSignal(str)

    def __init__(self, sender, *, bend_for_position, parent=None):
        super().__init__(parent)
        self.sender = sender
        self.bend_for_position = bend_for_position
        self.last_move_position = None
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.position_label = QtWidgets.QLabel("Last move to position: —")
        layout.addWidget(self.position_label, 1)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(350)
        self.timer.timeout.connect(self.apply_offsets)
        self.edits = []
        for joint in map_offset.ARM_JOINTS:
            layout.addWidget(QtWidgets.QLabel(f"{joint} offset (°)"))
            edit = QtWidgets.QLineEdit("0")
            edit.setObjectName(f"offset_{joint}")
            edit.setMaximumWidth(90)
            validator = QtGui.QDoubleValidator(edit)
            validator.setDecimals(3)
            validator.setNotation(QtGui.QDoubleValidator.StandardNotation)
            validator.setLocale(QtCore.QLocale.c())
            edit.setValidator(validator)
            edit.setEnabled(False)
            edit.textChanged.connect(lambda _text: self.timer.start())
            layout.addWidget(edit)
            self.edits.append(edit)
        self.save_button = QtWidgets.QPushButton("save offsets")
        self.save_button.setEnabled(False)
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
        if self.last_move_position is not self.sender.last_move_position:
            self.last_move_position = self.sender.last_move_position
            self.timer.stop()
            values = self.sender.joint_offsets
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
        confirmed = self.sender.joint_offsets
        self.save_button.setEnabled(
            self.sender.pending is None and not self.timer.isActive()
            and offsets is not None and confirmed is not None
            and numpy.allclose(offsets, confirmed, rtol=0, atol=1e-9))

    def apply_offsets(self):
        offsets = self.values()
        if offsets is None or self.last_move_position is not self.sender.last_move_position:
            return
        if self.sender.pending is not None or getattr(self.window(), "menu_open", False):
            self.timer.start()
            return
        if self.sender.joint_offsets is not None and numpy.allclose(
                offsets, self.sender.joint_offsets, rtol=0, atol=1e-9):
            return
        bend = self.bend_for_position(self.last_move_position)
        if bend is None:
            return
        self.message.emit(self.sender.adjust(self.last_move_position, bend=bend, joint_offsets=offsets))
        self.update_offsets()
