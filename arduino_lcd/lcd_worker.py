"""Shared background LCD connection used by the game and standalone GUI."""

import queue
import time

from PyQt5 import QtCore

import lcd_device


class LcdWorker(QtCore.QThread):
    connection_changed = QtCore.pyqtSignal(bool, str)
    message = QtCore.pyqtSignal(str)
    state_received = QtCore.pyqtSignal(dict)

    def __init__(self, parent=None, *, rows=("Hello, Arduino!", "LCD ready")):
        super().__init__(parent)
        self.commands = queue.Queue()
        self.rows = rows
        self.light = True

    def submit(self, command, value=None):
        self.commands.put((command, value))

    def collect_pending_state(self):
        # While disconnected, keep the latest desired display rather than replaying
        # old turns when the Arduino returns.
        while True:
            try:
                command, value = self.commands.get_nowait()
            except queue.Empty:
                return
            if command == "text":
                self.rows = value
            elif command == "clear":
                self.rows = ("", "")
            elif command == "light":
                self.light = value

    def run(self):
        connection = None
        last_ping = 0.0
        try:
            while not self.isInterruptionRequested():
                if connection is None:
                    self.collect_pending_state()
                    ports = lcd_device.arduino_ports()
                    self.connection_changed.emit(False, "Looking for Arduino UNO…")
                    for port in ports:
                        if self.isInterruptionRequested():
                            break
                        self.connection_changed.emit(False, "Connecting to " + port.device + "…")
                        candidate = lcd_device.LcdConnection(port.device)
                        try:
                            candidate.open()
                            self.collect_pending_state()
                            candidate.backlight(self.light)
                            candidate.write_rows(*self.rows)
                            candidate.verify()
                            initial_state = candidate.status()
                        except (OSError, ValueError) as error:
                            candidate.close()
                            self.connection_changed.emit(False, "Waiting to reconnect — " + str(error))
                            self.message.emit(str(error))
                            continue
                        connection = candidate
                        last_ping = time.monotonic()
                        self.connection_changed.emit(True, "Connected · " + port.device +
                                                     " · LCD 16×2 · I²C " + connection.address)
                        self.message.emit("Display connected; text readback verified.")
                        self.state_received.emit(initial_state)
                        break
                    if connection is None:
                        for unused in range(20):
                            if self.isInterruptionRequested():
                                break
                            self.msleep(100)
                    continue

                try:
                    try:
                        command, value = self.commands.get(timeout=0.1)
                    except queue.Empty:
                        if time.monotonic() - last_ping >= 2.0:
                            connection.ping()
                            last_ping = time.monotonic()
                        continue
                    if command == "text":
                        self.rows = value
                        connection.write_rows(*self.rows)
                        connection.verify()
                        self.message.emit("Text sent; LCD readback verified.")
                    elif command == "clear":
                        self.rows = ("", "")
                        connection.clear()
                        connection.verify()
                        self.message.emit("Display cleared; LCD readback verified.")
                    elif command == "light":
                        self.light = value
                        connection.backlight(self.light)
                        self.message.emit("Backlight " + ("on." if self.light else "off."))
                    elif command != "status":
                        raise ValueError("Unknown GUI command: " + command)
                    self.state_received.emit(connection.status())
                    last_ping = time.monotonic()
                except (OSError, ValueError) as error:
                    connection.close()
                    connection = None
                    self.connection_changed.emit(False, "Disconnected — reconnecting automatically…")
                    self.message.emit(str(error))
        finally:
            if connection is not None:
                connection.close()
