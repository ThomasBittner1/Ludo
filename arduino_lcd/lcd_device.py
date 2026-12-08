"""USB serial transport for the LCD firmware; shared by the GUI and setup tools."""

import json
import pathlib
import time

import serial
import serial.tools.list_ports


ROOT = pathlib.Path(__file__).resolve().parent
PROTOCOL = "LCD_SERIAL_1"
UNO_USB_IDS = {(0x2341, 0x0043), (0x2A03, 0x0043), (0x2341, 0x0001)}


def arduino_ports():
    """Only consider UNO USB identities and the board recorded during setup.

    In particular, do not probe unrelated serial adapters such as the robot's
    FT232H. Opening a port can reset the device connected to it.
    """
    try:
        remembered = json.loads((ROOT / "device_info.json").read_text())
    except (OSError, ValueError):
        remembered = {}
    result = []
    for port in serial.tools.list_ports.comports():
        known_identity = (
            bool(remembered.get("serial_number"))
            and port.serial_number == remembered["serial_number"]
            and port.vid == remembered.get("vid")
            and port.pid == remembered.get("pid")
        )
        if (port.vid, port.pid) in UNO_USB_IDS or known_identity:
            result.append(port)
    return sorted(result, key=lambda port: (
        port.serial_number != remembered.get("serial_number"), port.device))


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
            parts = response.split()
            if len(parts) != 5 or parts[1] != PROTOCOL or parts[2:4] != ["16", "2"]:
                raise ConnectionError("This port is not running the 16x2 LCD control firmware.")
            self.address = parts[4]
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
        deadline = time.monotonic() + timeout
        received = bytearray()
        while time.monotonic() < deadline:
            chunk = self.serial.read_until(b"\n")
            received.extend(chunk)
            if len(received) > 256:
                raise ConnectionError("Arduino sent an invalid response.")
            if not received.endswith(b"\n"):
                continue
            line = received.decode("ascii", errors="replace").strip()
            received.clear()
            if line.startswith("ERR "):
                raise ConnectionError("Arduino: " + line[4:])
            if line.startswith(expected):
                return line
            if line.startswith("READY "):
                raise ConnectionError("Arduino restarted; reconnecting and restoring the display.")
        raise TimeoutError("No response from Arduino. Check the USB connection and LCD firmware.")

    def write_rows(self, row1, row2):
        rows = (row1, row2)
        for row in rows:
            if len(row) > 16 or any(ord(char) < 32 or ord(char) > 126 for char in row):
                raise ValueError("Each row supports at most 16 printable ASCII characters.")
        payload = "".join(row.ljust(16) for row in rows).encode("ascii").hex().upper()
        self.request("TEXT " + payload, "OK TEXT")

    def clear(self):
        self.request("CLEAR", "OK CLEAR")

    def backlight(self, enabled):
        self.request("LIGHT " + ("1" if enabled else "0"), "OK LIGHT")

    def verify(self):
        """Read and compare the LCD controller's real display RAM."""
        self.request("VERIFY", "OK VERIFY")

    def status(self):
        response = self.request("STATUS", "STATE ").split()
        if len(response) != 3 or response[1] not in ("0", "1") or len(response[2]) != 64:
            raise ConnectionError("Arduino sent an invalid display status.")
        text = bytes.fromhex(response[2]).decode("ascii")
        return {"backlight": response[1] == "1", "rows": [text[:16], text[16:]],
                "port": self.port, "address": self.address}

    def ping(self):
        self.request("PING", "OK PING")

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

