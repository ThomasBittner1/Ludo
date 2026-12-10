"""Exercise the real LCD, including reading back its actual display RAM."""

import argparse
import datetime
import json

import lcd_device


def check(port):
    passed_checks = []
    with lcd_device.LcdConnection(port) as lcd_connection:
        passed_checks.append("USB firmware handshake")
        lcd_connection.ping()
        lcd_connection.write_rows("0123456789ABCDEF", "fedcba9876543210")
        lcd_connection.verify()
        assert lcd_connection.status()["rows"] == ["0123456789ABCDEF", "fedcba9876543210"]
        passed_checks.append("Both 16-character rows written and LCD RAM read back")
        lcd_connection.write_rows("Short", "Row 2")
        lcd_connection.verify()
        assert lcd_connection.status()["rows"] == ["Short".ljust(16), "Row 2".ljust(16)]
        passed_checks.append("Shorter text replaces and pads previous content")
        lcd_connection.backlight(False)
        assert not lcd_connection.status()["backlight"]
        lcd_connection.backlight(True)
        assert lcd_connection.status()["backlight"]
        passed_checks.append("Backlight off/on commands acknowledged")
        lcd_connection.clear()
        lcd_connection.verify()
        assert lcd_connection.status()["rows"] == [" " * 16, " " * 16]
        passed_checks.append("Clear verified in LCD RAM")
        for invalid in ("TEXT BAD", "TEXT " + "GG" * 32, "TEXT " + "00" * 32, "X" * 120):
            try:
                lcd_connection.request(invalid)
            except ConnectionError as error:
                if not str(error).startswith("Arduino:"):
                    raise
            else:  # The firmware unexpectedly accepted an invalid command.
                raise RuntimeError("Invalid command was accepted: " + invalid)
            lcd_connection.ping()
            lcd_connection.verify()
        passed_checks.append("Malformed and oversized commands rejected; serial parser recovers")
        lcd_connection.write_rows("Laptop connected", "LCD ready")
        lcd_connection.verify()
        hardware_check_result = {"tested_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "passed": passed_checks, "display": lcd_connection.status()}
    (lcd_device.ROOT / "logs").mkdir(exist_ok=True)
    (lcd_device.ROOT / "logs" / "hardware_check.json").write_text(json.dumps(hardware_check_result, indent=2) + "\n")
    return hardware_check_result


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--port", help="UNO serial port; auto-detected if omitted")
    arguments = argument_parser.parse_args()
    ports = lcd_device.arduino_ports()
    if not arguments.port and len(ports) != 1:
        argument_parser.error("Connect one UNO, or specify its serial port with --port. Close the GUI first.")
    print(json.dumps(check(arguments.port or ports[0].device), indent=2))


if __name__ == "__main__":
    main()

