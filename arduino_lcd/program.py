"""Scan the connected UNO's I2C bus, program LCD firmware, and verify hardware."""

import argparse
import datetime
import json
import platform
import subprocess
import time

import serial
import serial.tools.list_ports

import check_hardware
import lcd_device


ROOT = lcd_device.ROOT


def cli(*arguments):
    command = [str(ROOT / "cli.sh"), *arguments]
    print("\nArduino CLI:", " ".join(arguments), flush=True)
    result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    print(result.stdout, end="", flush=True)
    with (ROOT / "logs" / "program.log").open("a") as log:
        log.write("\n" + " ".join(command) + "\n" + result.stdout)
    result.check_returncode()
    return result.stdout


def compile_and_upload(sketch, port):
    build = ROOT / ".build" / sketch
    cli("compile", "--fqbn", "arduino:avr:uno", "--build-path", str(build),
        str(ROOT / "firmware" / sketch))
    cli("upload", "--fqbn", "arduino:avr:uno", "--port", port,
        "--input-dir", str(build), "--verify")


def scan(port):
    lines = []
    addresses = set()
    completed = False
    with serial.Serial(port, 115200, timeout=0.25, write_timeout=1.0, exclusive=True) as connection:
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            line = connection.readline().decode("ascii", errors="replace").strip()
            if not line:
                continue
            print(line, flush=True)
            lines.append(line)
            if line == "SCAN_BEGIN":
                addresses.clear()
            elif line.startswith("I2C_ERROR"):
                raise RuntimeError("I2C bus error. Check VCC/GND and SDA=A4, SCL=A5.")
            elif line.startswith("I2C 0x"):
                addresses.add(int(line.split()[1], 16))
            elif line.startswith("SCAN_DONE "):
                completed = True
                break
    (ROOT / "logs" / "i2c_scan.txt").write_text("\n".join(lines) + "\n")
    if not completed:
        raise RuntimeError("The UNO did not report a complete I2C scan. Check the USB connection.")
    return sorted(addresses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="UNO serial port; automatically detected if omitted")
    parser.add_argument("--address", type=lambda value: int(value, 0),
                        help="LCD address if multiple supported backpacks are present (e.g. 0x27)")
    args = parser.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    if args.port:
        matches = [port for port in serial.tools.list_ports.comports() if port.device == args.port]
        if not matches:
            parser.error("The specified serial port is not connected.")
        board = matches[0]
        if (board.vid, board.pid) == (0x0403, 0x6014):
            parser.error("That is the FT232H adapter, not the Arduino UNO.")
    else:
        matches = lcd_device.arduino_ports()
        if len(matches) != 1:
            parser.error("Connect one Arduino UNO, or select its port with --port. Close the GUI first.")
        board = matches[0]
    print("Programming UNO on", board.device, "— close serial monitors and the GUI first.", flush=True)
    compile_and_upload("i2c_scanner", board.device)
    addresses = scan(board.device)
    candidates = [address for address in addresses if 0x20 <= address <= 0x27 or 0x38 <= address <= 0x3F]
    if args.address is not None:
        if args.address not in candidates:
            parser.error("The selected LCD address was not detected as a supported I2C backpack.")
        address = args.address
    elif len(candidates) == 1:
        address = candidates[0]
    else:
        parser.error("Expected one PCF8574/MCP23008 LCD backpack; found " + str(candidates) +
                     ". Check wiring, or select the LCD using --address.")
    print("LCD I2C address:", hex(address), flush=True)
    (ROOT / "firmware" / "lcd_serial" / "lcd_config.h").write_text(
        "#pragma once\n\n"
        "// Set by program.py after running the I2C scanner on the connected UNO.\n"
        f"constexpr uint8_t LCD_I2C_ADDRESS = 0x{address:02X};\n"
        "constexpr uint8_t LCD_COLUMNS = 16;\n"
        "constexpr uint8_t LCD_ROWS = 2;\n")
    compile_and_upload("lcd_serial", board.device)
    info = {"os": platform.platform(), "port": board.device, "vid": board.vid, "pid": board.pid,
            "serial_number": board.serial_number, "board": "arduino:avr:uno", "i2c_address": hex(address),
            "columns": 16, "rows": 2, "scanned_addresses": [hex(value) for value in addresses],
            "programmed_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    (ROOT / "device_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(check_hardware.check(board.device), indent=2), flush=True)
    print("\nSetup complete. Launch the GUI with ./run.sh", flush=True)


if __name__ == "__main__":
    main()

