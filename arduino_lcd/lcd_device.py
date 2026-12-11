"""USB serial transport for the LCD firmware; shared by the GUI and setup tools."""

import json
import pathlib
import time

import serial
import serial.tools.list_ports


ROOT = pathlib.Path(__file__).resolve().parent
PROTOCOL = "LCD_SERIAL_1"
LCD_COLUMNS = 20
LCD_ROWS = 4
UNO_USB_IDS = {(0x2341, 0x0043), (0x2A03, 0x0043), (0x2341, 0x0001)}


def arduino_ports():
    """Only consider UNO USB identities and the board recorded during setup.

    In particular, do not probe unrelated serial adapters such as the robot's
    FT232H. Opening a port can reset the device connected to it.
    """
    try:
        saved_device_information = json.loads((ROOT / "device_info.json").read_text())
    except (OSError, ValueError):
        saved_device_information = {}
    matching_ports = []
    for port in serial.tools.list_ports.comports():
        matches_saved_identity = (
            bool(saved_device_information.get("serial_number"))
            and port.serial_number == saved_device_information["serial_number"]
            and port.vid == saved_device_information.get("vid")
            and port.pid == saved_device_information.get("pid")
        )
        if (port.vid, port.pid) in UNO_USB_IDS or matches_saved_identity:
            matching_ports.append(port)
    return sorted(matching_ports, key=lambda port: (
        port.serial_number != saved_device_information.get("serial_number"), port.device))


class LcdConnection:
    def __init__(self, port):
        self.port = port
        self.serial = None
        self.address = ""

    def open(self):
        self.serial = serial.Serial(self.port, 115200, timeout=0.1,
                                    write_timeout=1.0, exclusive=True)
        try:
            # Opening the UNO serial port resets it. Let the bootloader finish.
            time.sleep(2.0)
            self.serial.reset_input_buffer()
            response = self.request("HELLO", "READY ", timeout=3.0)
            handshake_parts = response.split()
            if (len(handshake_parts) != 5 or handshake_parts[1] != PROTOCOL
                    or handshake_parts[2:4] != [str(LCD_COLUMNS), str(LCD_ROWS)]):
                raise ConnectionError("This port is not running the 20x4 LCD control firmware. Upload it with program.py.")
            self.address = handshake_parts[4]
        except Exception:
            self.close()
            raise
        return self

    def close(self):
        if self.serial is not None:
            self.serial.close()
            self.serial = None

    def request(self, command, expected="OK ", timeout=2.0):
        if self.serial is None:
            raise ConnectionError("Arduino is disconnected.")
        self.serial.write((command + "\n").encode("ascii"))
        response_deadline_timestamp = time.monotonic() + timeout
        response_buffer = bytearray()
        while time.monotonic() < response_deadline_timestamp:
            response_chunk = self.serial.read_until(b"\n")
            response_buffer.extend(response_chunk)
            if len(response_buffer) > 256:
                raise ConnectionError("Arduino sent an invalid response.")
            if response_buffer.endswith(b'\n'):
                response_line = response_buffer.decode("ascii", errors="replace").strip()
                response_buffer.clear()
                if response_line.startswith("ERR "):
                    raise ConnectionError("Arduino: " + response_line[4:])
                if response_line.startswith(expected):
                    return response_line
                else:  # This line is not the expected command response.
                    if response_line.startswith("READY "):
                        raise ConnectionError("Arduino restarted; reconnecting and restoring the display.")
        raise TimeoutError("No response from Arduino. Check the USB connection and LCD firmware.")

    def write_rows(self, *display_rows):
        """Write up to four rows, clearing any omitted rows."""
        if len(display_rows) > LCD_ROWS:
            raise ValueError(f"The LCD supports at most {LCD_ROWS} rows.")
        display_rows = display_rows + ("",) * (LCD_ROWS - len(display_rows))
        for row in display_rows:
            if len(row) > LCD_COLUMNS or any(ord(char) < 32 or ord(char) > 126 for char in row):
                raise ValueError(f"Each row supports at most {LCD_COLUMNS} printable ASCII characters.")
        row_payload_hex = "".join(row.ljust(LCD_COLUMNS) for row in display_rows).encode("ascii").hex().upper()
        self.request("TEXT " + row_payload_hex, "OK TEXT")

    def clear(self):
        self.request("CLEAR", "OK CLEAR")

    def backlight(self, enabled):
        self.request("LIGHT " + ("1" if enabled else "0"), "OK LIGHT")

    def verify(self):
        """Read and compare the LCD controller's real display RAM."""
        self.request("VERIFY", "OK VERIFY")

    def status(self):
        response = self.request("STATUS", "STATE ").split()
        if len(response) != 3 or response[1] not in ("0", "1") or len(response[2]) != LCD_COLUMNS * LCD_ROWS * 2:
            raise ConnectionError("Arduino sent an invalid display status.")
        display_text = bytes.fromhex(response[2]).decode("ascii")
        return {"backlight": response[1] == "1",
                "rows": [display_text[start:start + LCD_COLUMNS]
                         for start in range(0, len(display_text), LCD_COLUMNS)],
                "port": self.port, "address": self.address}

    def ping(self):
        self.request("PING", "OK PING")

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

