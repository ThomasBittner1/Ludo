"""Manual hold-stop controls and automatic overcurrent torque-off status."""

from PyQt5 import QtCore
from PyQt5 import QtWidgets

from helpers import has_no_value
from helpers import has_value


class MotionSafetyControls(QtWidgets.QGroupBox):
    message = QtCore.pyqtSignal(str)

    def __init__(self, sender, parent=None):
        super().__init__("Motion protection", parent)
        self.sender = sender
        layout = QtWidgets.QHBoxLayout(self)
        self.stop_button = QtWidgets.QPushButton("Stop motion")
        self.stop_button.setStyleSheet("font-weight: bold; color: #b00020;")
        self.stop_button.clicked.connect(self.request_stop)
        layout.addWidget(self.stop_button)
        self.reset_button = QtWidgets.QPushButton("Reset stop")
        self.reset_button.clicked.connect(self.request_reset)
        layout.addWidget(self.reset_button)
        self.status_label = QtWidgets.QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label, 1)
        self.update_timer = QtCore.QTimer(self)
        self.update_timer.setInterval(50)
        self.update_timer.timeout.connect(self.update_controls)
        self.update_timer.start()
        self.update_controls()

    def request_stop(self):
        self.message.emit(self.sender.request_motion_stop())
        self.update_controls()

    def request_reset(self):
        self.message.emit(self.sender.request_motion_reset())
        self.update_controls()

    def update_controls(self):
        has_ros_node = has_value(self.sender.node)
        request_is_idle = has_no_value(self.sender.motion_safety_request_future)
        self.stop_button.setEnabled(has_ros_node and request_is_idle and not self.sender.motion_torque_off_latched)
        self.reset_button.setEnabled(
            has_ros_node and request_is_idle and bool(self.sender.motion_stop_reason)
            and not self.sender.motion_torque_off_latched
            and has_no_value(self.sender.pending_operation_future))
        if self.sender.motion_torque_off_latched:
            self.status_label.setText(self.sender.motion_safety_block_reason())
            self.status_label.setStyleSheet("color: #b00020;")
        elif self.sender.motion_stop_reason:
            self.status_label.setText(self.sender.motion_stop_reason)
            self.status_label.setStyleSheet("color: #b00020;")
        elif self.sender.motion_safety_status_received and has_value(self.sender.motion_safety_generation):
            self.status_label.setText("Ready. Reset never resumes a previous move.")
            self.status_label.setStyleSheet("")
        else:  # Robot-side protection must announce its state before motion is allowed.
            self.status_label.setText("Waiting for robot motion protection…")
            self.status_label.setStyleSheet("")
