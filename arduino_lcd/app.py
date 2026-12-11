"""20×4 LCD controller with USB discovery and automatic reconnection."""

import logging
import pathlib
import sys

from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import lcd_worker
import lcd_device


class LcdWindow(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Arduino LCD")
        self.setMinimumWidth(530)
        self.worker = lcd_worker.LcdWorker(self)
        self.connected = False
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(16)
        heading = QtWidgets.QLabel("Arduino LCD")
        heading.setStyleSheet("font-size: 24px; font-weight: 600;")
        layout.addWidget(heading)
        hint = QtWidgets.QLabel(f"{lcd_device.LCD_COLUMNS} characters per row · printable ASCII characters")
        hint.setStyleSheet("color: #62676f;")
        layout.addWidget(hint)

        self.row_fields = []
        for index, initial in enumerate(self.worker.desired_rows):
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("Row " + str(index + 1)))
            field = QtWidgets.QLineEdit(initial)
            field.setObjectName("row" + str(index + 1))
            field.setMaxLength(lcd_device.LCD_COLUMNS)
            field.setValidator(QtGui.QRegularExpressionValidator(
                QtCore.QRegularExpression(f"[ -~]{{0,{lcd_device.LCD_COLUMNS}}}"), field))
            field.setFont(QtGui.QFont("DejaVu Sans Mono", 17))
            field.setStyleSheet("QLineEdit { background: #ddecab; color: #233319; "
                               "padding: 12px; border: 1px solid #aebd8a; border-radius: 5px; }")
            field.returnPressed.connect(self.send_text)
            row.addWidget(field, 1)
            count = QtWidgets.QLabel(f"{len(initial)}/{lcd_device.LCD_COLUMNS}")
            count.setMinimumWidth(42)
            field.textChanged.connect(lambda text, label=count: label.setText(f"{len(text)}/{lcd_device.LCD_COLUMNS}"))
            row.addWidget(count)
            layout.addLayout(row)
            self.row_fields.append(field)

        controls = QtWidgets.QHBoxLayout()
        self.send_button = QtWidgets.QPushButton("Send text")
        self.send_button.setObjectName("send_text")
        self.send_button.setDefault(True)
        self.send_button.clicked.connect(self.send_text)
        controls.addWidget(self.send_button)
        self.clear_button = QtWidgets.QPushButton("Clear display")
        self.clear_button.setObjectName("clear_display")
        self.clear_button.clicked.connect(self.clear_display)
        controls.addWidget(self.clear_button)
        controls.addStretch()
        self.backlight_checkbox = QtWidgets.QCheckBox("Backlight")
        self.backlight_checkbox.setObjectName("backlight")
        self.backlight_checkbox.setChecked(True)
        self.backlight_checkbox.toggled.connect(lambda enabled: self.worker.submit("light", enabled))
        controls.addWidget(self.backlight_checkbox)
        layout.addLayout(controls)

        self.connection_status_label = QtWidgets.QLabel()
        self.connection_status_label.setObjectName("connection_status")
        self.connection_status_label.setWordWrap(True)
        layout.addWidget(self.connection_status_label)
        self.last_message_label = QtWidgets.QLabel("Connect the UNO using its USB cable.")
        self.last_message_label.setWordWrap(True)
        self.last_message_label.setStyleSheet("color: #62676f;")
        layout.addWidget(self.last_message_label)
        self.worker.connection_changed.connect(self.connection_changed)
        self.worker.message.connect(self.show_message)
        self.connection_changed(False, "Looking for Arduino UNO…")
        self.worker.start()

    def connection_changed(self, connected, text):
        self.connected = connected
        self.connection_status_label.setText(text)
        self.connection_status_label.setStyleSheet("color: " + ("#237243;" if connected else "#956215;"))
        self.send_button.setEnabled(connected)
        self.clear_button.setEnabled(connected)
        self.backlight_checkbox.setEnabled(connected)
        logging.info(text)

    def show_message(self, text):
        self.last_message_label.setText(text)
        logging.info(text)

    def send_text(self):
        if self.connected:
            self.worker.submit("text", tuple(field.text() for field in self.row_fields))

    def clear_display(self):
        if self.connected:
            for field in self.row_fields:
                field.clear()
            self.worker.submit("clear")

    def closeEvent(self, event):
        self.worker.requestInterruption()
        if self.worker.wait(6500):
            event.accept()
        else:  # The worker is still closing its serial connection.
            # Keep the thread alive until the current bounded serial request exits.
            event.ignore()
            self.last_message_label.setText("Closing the serial connection…")
            QtCore.QTimer.singleShot(500, self.close)


def main():
    root = pathlib.Path(__file__).resolve().parent
    (root / "logs").mkdir(exist_ok=True)
    logging.basicConfig(filename=root / "logs" / "app.log", level=logging.INFO,
                        format="%(asctime)s %(message)s")
    application = QtWidgets.QApplication(sys.argv)
    application.setApplicationName("Arduino LCD")
    application.setStyle("Fusion")
    window = LcdWindow()
    window.show()
    return application.exec_()


if __name__ == "__main__":
    sys.exit(main())

