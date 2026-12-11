"""Shared background LCD connection used by the game and standalone GUI."""

import queue
import time

from PyQt5 import QtCore

import lcd_device


BORDER_STYLES = ("lines", "1", "2", "3", "4", "5", "6")
ROW_ACTIONS = {"slide_blink": "Slide + blink row", "slide": "Slide", "swap": "Swap row"}


class LcdWorker(QtCore.QThread):
    connection_changed = QtCore.pyqtSignal(bool, str)
    message = QtCore.pyqtSignal(str)
    state_received = QtCore.pyqtSignal(dict)

    def __init__(self, parent=None, *, rows=("Hello, Arduino!", "LCD ready"), use_border=False):
        super().__init__(parent)
        self.command_queue = queue.Queue()
        self.desired_rows = rows
        self.desired_backlight_enabled = True
        self.slide_frame_delay_ms = 40
        self.use_border = use_border
        self.border_style = "lines"

    def submit(self, command, value=None):
        if command == "border" and value not in BORDER_STYLES:
            raise ValueError("Unknown border style: " + str(value))
        if command == "row_text" and value[2] not in ROW_ACTIONS:
            raise ValueError("Unknown row action: " + str(value[2]))
        self.command_queue.put((command, value))

    def update_desired_row(self, row_index, text):
        row_count = lcd_device.LCD_ROWS - 2 if self.use_border else lcd_device.LCD_ROWS
        if not 0 <= row_index < row_count:
            raise ValueError("Invalid text row index: " + str(row_index))
        desired_rows = list(self.desired_rows) + [""] * (row_count - len(self.desired_rows))
        desired_rows[row_index] = text
        self.desired_rows = tuple(desired_rows)

    def format_text_rows(self, text_rows, *, center_text=True):
        if self.use_border:
            content_rows = lcd_device.format_display_rows(
                text_rows, columns=lcd_device.LCD_COLUMNS - 2, row_count=lcd_device.LCD_ROWS - 2)
            if center_text:
                content_rows = tuple(row.strip().center(lcd_device.LCD_COLUMNS - 2) for row in content_rows)
            horizontal_border = "─" * (lcd_device.LCD_COLUMNS - 2)
            if self.border_style == "lines":
                top_corners = ("┌", "┐")
                bottom_corners = ("└", "┘")
            else:  # The selected digit replaces only the four corners.
                top_corners = (self.border_style, self.border_style)
                bottom_corners = top_corners
            display_rows = (top_corners[0] + horizontal_border + top_corners[1],
                            *("│" + row + "│" for row in content_rows),
                            bottom_corners[0] + horizontal_border + bottom_corners[1])
        else:  # The caller uses the full LCD without a border.
            display_rows = lcd_device.format_display_rows(text_rows)
        return display_rows

    def slide_text(self, lcd_connection, *, selected_row_indices=(), blink_after_slide=True):
        """Slide in submitted text and optionally blink the selected rows."""
        new_rows = self.format_text_rows(self.desired_rows)
        current_rows = tuple(lcd_connection.status()["rows"])
        if self.use_border:
            current_text_rows = tuple(row[1:-1] for row in current_rows[1:-1])
            new_text_rows = tuple(row[1:-1] for row in new_rows[1:-1])
        else:  # All four rows participate in the slide.
            current_text_rows = current_rows
            new_text_rows = new_rows
        text_columns = len(new_text_rows[0])
        combined_rows = [old_row + new_row for old_row, new_row in zip(current_text_rows, new_text_rows)]
        for offset in range(1, text_columns + 1):
            if not self.isInterruptionRequested():
                frame_rows = [row[offset:offset + text_columns]
                              if not selected_row_indices or row_index in selected_row_indices
                              else current_text_rows[row_index]
                              for row_index, row in enumerate(combined_rows)]
                lcd_connection.write_rows(*self.format_text_rows(frame_rows, center_text=False))
                if offset < text_columns:
                    self.msleep(self.slide_frame_delay_ms)
            else:  # The worker is closing; stop before sending another frame.
                break
        if not self.isInterruptionRequested() and blink_after_slide:
            self.blink_display(lcd_connection, new_rows, selected_row_indices=selected_row_indices)
        return not self.isInterruptionRequested()

    def blink_display(self, lcd_connection, display_rows, *, blink_border=False, selected_row_indices=()):
        blink_count = 2 if blink_border else 3
        visible_duration_ms = 300 if blink_border else 200
        hidden_duration_ms = 150 if blink_border else 100
        if blink_border:
            hidden_rows = (" " + display_rows[0][1:-1] + " ",
                           *display_rows[1:-1],
                           " " + display_rows[-1][1:-1] + " ")
        else:  # Only the selected text rows blink; other rows and the border stay visible.
            hidden_rows = list(display_rows)
            blank_rows = self.format_text_rows(())
            row_offset = 1 if self.use_border else 0
            row_count = lcd_device.LCD_ROWS - 2 if self.use_border else lcd_device.LCD_ROWS
            for row_index in selected_row_indices or range(row_count):
                hidden_rows[row_index + row_offset] = blank_rows[row_index + row_offset]
        for _blink in range(blink_count):
            self.msleep(visible_duration_ms)
            if not self.isInterruptionRequested():
                lcd_connection.write_rows(*hidden_rows)
                self.msleep(hidden_duration_ms)
                # Restore the display even if shutdown was requested while hidden.
                lcd_connection.write_rows(*display_rows)
            else:  # The worker is closing; leave the display visible.
                break

    def blink_backlight(self, lcd_connection):
        for _blink in range(10):
            self.msleep(100)
            if not self.isInterruptionRequested():
                lcd_connection.backlight(not self.desired_backlight_enabled)
                self.msleep(50)
                # Restore the setting even if shutdown was requested during the blink.
                lcd_connection.backlight(self.desired_backlight_enabled)
            else:  # The worker is closing; leave the backlight setting unchanged.
                break

    def collect_pending_state(self):
        # While disconnected, keep the latest desired display rather than replaying
        # old turns when the Arduino returns.
        while True:
            try:
                command, value = self.command_queue.get_nowait()
            except queue.Empty:
                return
            else:  # A queued command updates the desired display state.
                if command in ("text", "slide_both_backlight"):
                    self.desired_rows = value
                elif command == "row_text":
                    row_index, text, row_action = value
                    self.update_desired_row(row_index, text)
                elif command == "clear":
                    self.desired_rows = ()
                elif command == "light":
                    self.desired_backlight_enabled = value
                elif command == "border":
                    self.border_style = value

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
                            if command in ("text", "slide_both_backlight"):
                                self.desired_rows = value
                                if self.slide_text(lcd_connection, blink_after_slide=command == "text"):
                                    if command == "slide_both_backlight":
                                        self.blink_backlight(lcd_connection)
                                    lcd_connection.verify()
                                    self.message.emit("Text sent; LCD readback verified.")
                            elif command == "row_text":
                                row_index, text, row_action = value
                                self.update_desired_row(row_index, text)
                                if row_action == "swap":
                                    lcd_connection.write_rows(*self.format_text_rows(self.desired_rows))
                                else:  # Both slide actions animate only the selected row.
                                    self.slide_text(lcd_connection, selected_row_indices=(row_index,),
                                                    blink_after_slide=row_action == "slide_blink")
                                if not self.isInterruptionRequested():
                                    lcd_connection.verify()
                                    self.message.emit(f"Row {row_index + 1} updated; LCD readback verified.")
                            elif command == "clear":
                                self.desired_rows = ()
                                lcd_connection.write_rows(*self.format_text_rows(self.desired_rows))
                                lcd_connection.verify()
                                self.message.emit("Display cleared; LCD readback verified.")
                            elif command == "light":
                                self.desired_backlight_enabled = value
                                lcd_connection.backlight(self.desired_backlight_enabled)
                                self.message.emit("Backlight " + ("on." if self.desired_backlight_enabled else "off."))
                            elif command == "border":
                                self.border_style = value
                                display_rows = self.format_text_rows(self.desired_rows)
                                lcd_connection.write_rows(*display_rows)
                                if self.border_style == "6":
                                    self.blink_backlight(lcd_connection)
                                elif self.border_style in BORDER_STYLES[1:]:
                                    self.blink_display(lcd_connection, display_rows, blink_border=True)
                                lcd_connection.verify()
                                self.message.emit(f"Border {value} selected; LCD readback verified.")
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
                            candidate_connection.write_rows(*self.format_text_rows(self.desired_rows))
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
