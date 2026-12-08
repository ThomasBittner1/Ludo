"""Exercise the real LCD, including reading back its actual display RAM."""

import argparse
import datetime
import json

import lcd_device


def check(port):
    checks = []
    with lcd_device.LcdConnection(port) as lcd:
        checks.append("USB firmware handshake")
        lcd.ping()
        lcd.write_rows("0123456789ABCDEF", "fedcba9876543210")
        lcd.verify()
        assert lcd.status()["rows"] == ["0123456789ABCDEF", "fedcba9876543210"]
        checks.append("Both 16-character rows written and LCD RAM read back")
        lcd.write_rows("Short", "Row 2")
        lcd.verify()
        assert lcd.status()["rows"] == ["Short".ljust(16), "Row 2".ljust(16)]
        checks.append("Shorter text replaces and pads previous content")
        lcd.backlight(False)
        assert not lcd.status()["backlight"]
        lcd.backlight(True)
        assert lcd.status()["backlight"]
        checks.append("Backlight off/on commands acknowledged")
        lcd.clear()
        lcd.verify()
        assert lcd.status()["rows"] == [" " * 16, " " * 16]
        checks.append("Clear verified in LCD RAM")
        for invalid in ("TEXT BAD", "TEXT " + "GG" * 32, "TEXT " + "00" * 32, "X" * 120):
            try:
                lcd.request(invalid)
            except ConnectionError as error:
                if not str(error).startswith("Arduino:"):
                    raise
            else:
                raise RuntimeError("Invalid command was accepted: " + invalid)
            lcd.ping()
            lcd.verify()
        checks.append("Malformed and oversized commands rejected; serial parser recovers")
        lcd.write_rows("Laptop connected", "LCD ready")
        lcd.verify()
        result = {"tested_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "passed": checks, "display": lcd.status()}
    (lcd_device.ROOT / "logs").mkdir(exist_ok=True)
    (lcd_device.ROOT / "logs" / "hardware_check.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="UNO serial port; auto-detected if omitted")
    args = parser.parse_args()
    ports = lcd_device.arduino_ports()
    if not args.port and len(ports) != 1:
        parser.error("Connect one UNO, or specify its serial port with --port. Close the GUI first.")
    print(json.dumps(check(args.port or ports[0].device), indent=2))


if __name__ == "__main__":
    main()

