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
        self.quit_shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+Q"), self)
        self.quit_shortcut.activated.connect(self.close)
        self.worker = lcd_worker.LcdWorker(self, use_border=True)
        self.connected = False
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(16)
        heading = QtWidgets.QLabel("Arduino LCD")
        heading.setStyleSheet("font-size: 24px; font-weight: 600;")
        layout.addWidget(heading)
        text_columns = lcd_device.LCD_COLUMNS - 2
        hint = QtWidgets.QLabel(f"Two centered lines · {text_columns} characters per line")
        hint.setStyleSheet("color: #62676f;")
        layout.addWidget(hint)

        self.row_fields = []
        self.row_action_buttons = []
        for index, initial in enumerate(self.worker.desired_rows):
            row_group = QtWidgets.QVBoxLayout()
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("Row " + str(index + 1)))
            field = QtWidgets.QLineEdit(initial)
            field.setAlignment(QtCore.Qt.AlignCenter)
            field.setObjectName("row" + str(index + 1))
            field.setMaxLength(text_columns)
            field.setValidator(QtGui.QRegularExpressionValidator(
                QtCore.QRegularExpression(f"[ -~]{{0,{text_columns}}}"), field))
            field.setFont(QtGui.QFont("DejaVu Sans Mono", 17))
            field.setStyleSheet("QLineEdit { background: #ddecab; color: #233319; "
                               "padding: 12px; border: 1px solid #aebd8a; border-radius: 5px; }")
            field.returnPressed.connect(lambda row_index=index: self.send_row(row_index))
            row.addWidget(field, 1)
            count = QtWidgets.QLabel(f"{len(initial)}/{text_columns}")
            count.setMinimumWidth(42)
            field.textChanged.connect(lambda text, label=count: label.setText(f"{len(text)}/{text_columns}"))
            row.addWidget(count)
            row_group.addLayout(row)
            row_actions = QtWidgets.QHBoxLayout()
            row_actions.addStretch()
            for row_action, label in lcd_worker.ROW_ACTIONS.items():
                action_button = QtWidgets.QPushButton(label)
                action_button.setObjectName(f"{row_action}_row_{index + 1}")
                action_button.clicked.connect(
                    lambda checked, row_index=index, action=row_action: self.send_row(row_index, action))
                row_actions.addWidget(action_button)
                self.row_action_buttons.append(action_button)
            row_group.addLayout(row_actions)
            layout.addLayout(row_group)
            self.row_fields.append(field)

        self.blink_backlight_button = QtWidgets.QPushButton("Show both rows + blink backlight")
        self.blink_backlight_button.setObjectName("text_backlight")
        self.blink_backlight_button.clicked.connect(self.send_rows_with_backlight_blink)
        layout.addWidget(self.blink_backlight_button)

        controls = QtWidgets.QHBoxLayout()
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

        border_controls = QtWidgets.QHBoxLayout()
        border_controls.addWidget(QtWidgets.QLabel("Border"))
        self.border_button_group = QtWidgets.QButtonGroup(self)
        for border_style in lcd_worker.BORDER_STYLES:
            border_button = QtWidgets.QPushButton(border_style)
            border_button.setObjectName("border_" + border_style)
            border_button.setCheckable(True)
            border_button.setChecked(border_style == self.worker.border_style)
            border_button.clicked.connect(
                lambda checked, style=border_style: self.worker.submit("border", style))
            self.border_button_group.addButton(border_button)
            border_controls.addWidget(border_button)
        layout.addLayout(border_controls)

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
        for action_button in self.row_action_buttons:
            action_button.setEnabled(connected)
        self.blink_backlight_button.setEnabled(connected)
        self.clear_button.setEnabled(connected)
        self.backlight_checkbox.setEnabled(connected)
        for border_button in self.border_button_group.buttons():
            border_button.setEnabled(connected)
        logging.info(text)

    def show_message(self, text):
        self.last_message_label.setText(text)
        logging.info(text)

    def send_row(self, row_index, row_action="blink"):
        if self.connected:
            self.worker.submit("row_text", (row_index, self.row_fields[row_index].text(), row_action))

    def send_rows_with_backlight_blink(self):
        if self.connected:
            self.worker.submit("text_backlight", tuple(field.text() for field in self.row_fields))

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

