"""Shared background LCD connection used by the game and standalone GUI."""

import queue
import time

from PyQt5 import QtCore

import lcd_device


BORDER_STYLES = ("lines", "1", "2", "3", "4", "5", "6")
ROW_ACTIONS = {"blink": "Show + blink row", "swap": "Swap row"}


class LcdWorker(QtCore.QThread):
    connection_changed = QtCore.pyqtSignal(bool, str)
    message = QtCore.pyqtSignal(str)
    state_received = QtCore.pyqtSignal(dict)

    def __init__(self, parent=None, *, rows=("Hello, Arduino!", "LCD ready"), use_border=False):
        super().__init__(parent)
        self.command_queue = queue.Queue()
        self.desired_rows = rows
        self.desired_backlight_enabled = True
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

    def format_text_rows(self, text_rows):
        if self.use_border:
            content_rows = lcd_device.format_display_rows(
                text_rows, columns=lcd_device.LCD_COLUMNS - 2, row_count=lcd_device.LCD_ROWS - 2)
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

    def reveal_text(self, lcd_connection, *, revealed_row_index, blinking_row_index=None):
        """Clear and reveal one row, optionally blinking another on the same timeline."""
        row_count = lcd_device.LCD_ROWS - 2 if self.use_border else lcd_device.LCD_ROWS
        if not 0 <= revealed_row_index < row_count:
            raise ValueError("The revealed row must be a valid text row.")
        if blinking_row_index is not None and (
                not 0 <= blinking_row_index < row_count or revealed_row_index == blinking_row_index):
            raise ValueError("The revealed and blinking rows must be distinct valid text rows.")
        display_rows = self.format_text_rows(self.desired_rows)
        blank_rows = self.format_text_rows(())
        row_offset = 1 if self.use_border else 0
        revealed_display_row_index = revealed_row_index + row_offset
        final_revealed_row = display_rows[revealed_display_row_index]
        revealed_text = (final_revealed_row[1:-1] if self.use_border else final_revealed_row).strip()
        text_start_column = final_revealed_row.find(revealed_text, row_offset)
        animation_events = [(0.0, revealed_display_row_index, blank_rows[revealed_display_row_index])]
        for letter_count in range(1, len(revealed_text) + 1):
            partial_row = (final_revealed_row[:text_start_column] + revealed_text[:letter_count]
                           + " " * (len(revealed_text) - letter_count)
                           + final_revealed_row[text_start_column + len(revealed_text):])
            animation_events.append((letter_count * 0.06, revealed_display_row_index, partial_row))
        if blinking_row_index is not None:
            blinking_display_row_index = blinking_row_index + row_offset
            for blink_index in range(3):
                animation_events.append((blink_index * 0.3 + 0.2, blinking_display_row_index,
                                         blank_rows[blinking_display_row_index]))
                animation_events.append(((blink_index + 1) * 0.3, blinking_display_row_index,
                                         display_rows[blinking_display_row_index]))
        frame_rows = list(display_rows)
        animation_start_timestamp = time.monotonic()
        for event_delay_seconds, display_row_index, row_text in sorted(animation_events):
            remaining_delay_seconds = animation_start_timestamp + event_delay_seconds - time.monotonic()
            if remaining_delay_seconds > 0:
                self.msleep(round(remaining_delay_seconds * 1000))
            if not self.isInterruptionRequested():
                frame_rows[display_row_index] = row_text
                lcd_connection.write_rows(*frame_rows)
            else:  # Stop the animation and restore complete, visible text before closing.
                break
        if tuple(frame_rows) != display_rows:
            lcd_connection.write_rows(*display_rows)

    def collect_pending_state(self):
        # While disconnected, keep the latest desired display rather than replaying
        # old turns when the Arduino returns.
        while True:
            try:
                command, value = self.command_queue.get_nowait()
            except queue.Empty:
                return
            else:  # A queued command updates the desired display state.
                if command in ("text", "text_backlight"):
                    self.desired_rows = value
                elif command == "reveal_text":
                    self.desired_rows = value[0]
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
                            if command in ("text", "text_backlight"):
                                self.desired_rows = value
                                display_rows = self.format_text_rows(self.desired_rows)
                                lcd_connection.write_rows(*display_rows)
                                if command == "text_backlight":
                                    self.blink_backlight(lcd_connection)
                                else:  # The standard text action blinks both text rows.
                                    self.blink_display(lcd_connection, display_rows)
                                if not self.isInterruptionRequested():
                                    lcd_connection.verify()
                                    self.message.emit("Text sent; LCD readback verified.")
                            elif command == "reveal_text":
                                self.desired_rows, revealed_row_index, blinking_row_index = value
                                self.reveal_text(lcd_connection, revealed_row_index=revealed_row_index,
                                                 blinking_row_index=blinking_row_index)
                                if not self.isInterruptionRequested():
                                    lcd_connection.verify()
                                    self.message.emit("Text revealed; LCD readback verified.")
                            elif command == "row_text":
                                row_index, text, row_action = value
                                self.update_desired_row(row_index, text)
                                display_rows = self.format_text_rows(self.desired_rows)
                                lcd_connection.write_rows(*display_rows)
                                if row_action == "blink":
                                    self.blink_display(lcd_connection, display_rows, selected_row_indices=(row_index,))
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
