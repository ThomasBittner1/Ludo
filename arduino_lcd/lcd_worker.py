"""Shared background LCD connection used by the game and standalone GUI."""

import queue
import time

from PyQt5 import QtCore

import lcd_device


class LcdWorker(QtCore.QThread):
    connection_changed = QtCore.pyqtSignal(bool, str)
    message = QtCore.pyqtSignal(str)
    state_received = QtCore.pyqtSignal(dict)

    def __init__(self, parent=None, *, rows=("Hello, Arduino!", "LCD ready", "", "")):
        super().__init__(parent)
        self.command_queue = queue.Queue()
        self.desired_rows = rows
        self.desired_backlight_enabled = True

    def submit(self, command, value=None):
        self.command_queue.put((command, value))

    def collect_pending_state(self):
        # While disconnected, keep the latest desired display rather than replaying
        # old turns when the Arduino returns.
        while True:
            try:
                command, value = self.command_queue.get_nowait()
            except queue.Empty:
                return
            else:  # A queued command updates the desired display state.
                if command == "text":
                    self.desired_rows = value
                elif command == "clear":
                    self.desired_rows = ("",) * lcd_device.LCD_ROWS
                elif command == "light":
                    self.desired_backlight_enabled = value

    def run(self):
        lcd_connection = None
        last_ping_timestamp = 0.0
        try:
            while not self.isInterruptionRequested():
                if lcd_connection is not None:

                    try:
                        try:
                            command, value = self.command_queue.get(timeout=0.1)
                        except queue.Empty:
                            if time.monotonic() - last_ping_timestamp >= 2.0:
                                lcd_connection.ping()
                                last_ping_timestamp = time.monotonic()
                        else:  # A queued command can now be sent to the LCD.
                            if command == "text":
                                self.desired_rows = value
                                lcd_connection.write_rows(*self.desired_rows)
                                lcd_connection.verify()
                                self.message.emit("Text sent; LCD readback verified.")
                            elif command == "clear":
                                self.desired_rows = ("",) * lcd_device.LCD_ROWS
                                lcd_connection.clear()
                                lcd_connection.verify()
                                self.message.emit("Display cleared; LCD readback verified.")
                            elif command == "light":
                                self.desired_backlight_enabled = value
                                lcd_connection.backlight(self.desired_backlight_enabled)
                                self.message.emit("Backlight " + ("on." if self.desired_backlight_enabled else "off."))
                            elif command != "status":
                                raise ValueError("Unknown GUI command: " + command)
                            self.state_received.emit(lcd_connection.status())
                            last_ping_timestamp = time.monotonic()
                    except (OSError, ValueError) as error:
                        lcd_connection.close()
                        lcd_connection = None
                        self.connection_changed.emit(False, "Disconnected — reconnecting automatically…")
                        self.message.emit(str(error))
                else:  # No LCD is connected; discover a device and restore its display.
                    self.collect_pending_state()
                    ports = lcd_device.arduino_ports()
                    self.connection_changed.emit(False, "Looking for Arduino UNO…")
                    for port in ports:
                        if self.isInterruptionRequested():
                            break
                        self.connection_changed.emit(False, "Connecting to " + port.device + "…")
                        candidate_connection = lcd_device.LcdConnection(port.device)
                        try:
                            candidate_connection.open()
                            self.collect_pending_state()
                            candidate_connection.backlight(self.desired_backlight_enabled)
                            candidate_connection.write_rows(*self.desired_rows)
                            candidate_connection.verify()
                            initial_display_state = candidate_connection.status()
                        except (OSError, ValueError) as error:
                            candidate_connection.close()
                            self.connection_changed.emit(False, "Waiting to reconnect — " + str(error))
                            self.message.emit(str(error))
                        else:  # The candidate connected and passed display readback.
                            lcd_connection = candidate_connection
                            last_ping_timestamp = time.monotonic()
                            self.connection_changed.emit(True, "Connected · " + port.device +
                                                         " · LCD 20×4 · I²C " + lcd_connection.address)
                            self.message.emit("Display connected; text readback verified.")
                            self.state_received.emit(initial_display_state)
                            break
                    if lcd_connection is None:
                        for _retry_step in range(20):
                            if self.isInterruptionRequested():
                                break
                            self.msleep(100)
        finally:
            if lcd_connection is not None:
                lcd_connection.close()
