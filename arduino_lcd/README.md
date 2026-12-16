# Arduino LCD

USB control for the Freenove I²C LCD connected to the Arduino UNO R3. All tools,
firmware, Python dependencies, build output, and logs live in this folder.

Installed and verified on this laptop on 2026-12-08:

| Item | Detected / installed |
| --- | --- |
| Operating system | Ubuntu 24.04.5 LTS, x86_64 |
| Board | Arduino UNO R3, `arduino:avr:uno` |
| USB serial port | `/dev/ttyACM0`, discovered automatically |
| Linux driver | Built-in `cdc_acm`; no extra driver needed |
| LCD address | `0x27`, measured with the uploaded I²C scanner |
| Display configuration | 20 columns × 4 rows (confirmed by the user) |
| Arduino CLI | 1.6.0, installed in `.tools/bin` |
| Board definitions | `arduino:avr` 1.8.8 |
| LCD library | `hd44780` 1.3.2, `hd44780_I2Cexp` backpack driver |
| Python environment | Python 3.12 virtual environment in `.venv` |
| Python dependencies | PyQt5 and pyserial; pinned in `requirements.txt` |

## Use with the game

`game/game.py` starts the shared background LCD worker with the centered border layout.
For example, during a roll the two inner rows show:

```text
BLUE
rolling dice..
```

Changing player immediately shows the uppercase color on row 1.
For `rolling dice..` and `moving piece..`, row 2 is first emptied and then revealed
one letter at a time, about 60 ms apart, at its final centered position. During
`rolling dice..`, the player name on row 1 blinks three times (0.2 seconds visible,
0.1 seconds hidden). During `moving piece..`, the player name stays visible without
blinking. The rolling message stays visible while the dice is being read.
Each new roll restores the normal line border. A confirmed dice value replaces
the four corners with that digit, keeping lines elsewhere. Values 1–5 blink the
border twice (0.3 seconds visible, 0.15 seconds hidden), while 6 blinks the
backlight. A six keeps the same player.
When a player finishes, both rows immediately show `NEW WINNER` / the uppercase color,
followed by the backlight blink.

All display actions use one queue. The row reveal and player blink share one
animation timeline; subsequent actions wait for that animation and verification
to finish. Game processing remains responsive while the LCD
worker handles these updates. Before selecting a player, row 2 says `Waiting to start`.
The game continues if the Arduino is unplugged; the worker reconnects and restores
the latest requested text and border style when it returns, without replaying old animations.

The game's virtual environment already has pyserial installed. For a fresh game
environment, install `game/requirements.txt` as usual. Start the game using its
existing ROS/camera setup.

Close the standalone LCD test window before running the game, since each application
needs exclusive access to the UNO serial port.

## Run the standalone test GUI

From the workspace root:

```bash
./arduino_lcd/run.sh
```

Or run `./run.sh` from this folder. The script uses `.venv` automatically; no manual
activation or internet connection is needed after setup.

Each text line has two buttons:

- **Show + blink row** immediately replaces the selected row, then blinks it.
- **Swap row** replaces the selected row immediately without blinking.

**Show both rows + blink backlight** immediately displays both current field values,
then blinks the backlight ten times at 0.1 seconds normal / 0.05 seconds inverted.
It keeps the border fixed and restores the selected backlight setting afterward.

Pressing Enter in a field runs **Show + blink row** for that row. Both row actions
leave the other displayed row and border unchanged. Each line allows
18 printable ASCII characters, centered within the frame. Six custom LCD characters
form the corners and straight lines around the outside of the 20×4 display:

```text
┌──────────────────┐
│ Hello, Arduino!  │
│    LCD ready     │
└──────────────────┘
```

The seven **Border** buttons select **lines** (the custom frame above) or **1**–**6**.
By default, a digit replaces only the four corners; the rest of the border uses
horizontal and vertical lines. The two centered text lines keep their 18-character space:

```text
5──────────────────5
│ Hello, Arduino!  │
│    LCD ready     │
5──────────────────5
```

Set `DICE_BORDER_CORNERS_ONLY = False` in `lcd_worker.py` to restore the previous
behavior, with the digit repeated around the entire border. This constant controls
both the game and the standalone app; restart the app after changing it.

Selecting **1**–**5** blinks the entire border twice, with 0.3 seconds visible and
0.15 seconds hidden per blink. The centered text stays visible throughout.
Selecting **lines** restores the complete custom frame immediately without blinking.
Selecting **6** blinks the backlight ten times instead, with 0.1 seconds in its normal
state and 0.05 seconds inverted per blink, restoring
the checkbox's backlight setting after each blink. The text and digit border stay drawn.
The selected border is also restored after reconnection.

**Clear display** empties the two inner lines while preserving the border.
The **Backlight** checkbox turns the light on or off. Shorter lines are padded with
spaces to erase previous text. Every selected action runs even when the submitted
text is unchanged.
Press **Ctrl+Q** to close the test window and stop its worker.
With **Show + blink row**, the selected row blinks three times: visible for 0.2 seconds,
hidden for 0.1 seconds, then restored. The border and backlight setting are preserved.
Queued updates wait for blinks to finish. Clear sends an empty display when processed, and reconnecting restores
the latest text immediately without replaying animations.
The game uses the same two centered inner rows and border layout as the test app.
After updating from the old 16×2 configuration or ASCII-only firmware, reprogram
the UNO using the steps below so its firmware matches the Python application.

The connection status shows the port and LCD address. Port discovery runs in a
background thread, so the GUI remains responsive during connection failures.
The worker checks the connection every two seconds, reconnects automatically, and
restores the last sent text, border style, and backlight setting. Opening the UNO serial port
resets it, so reconnection takes a few seconds. Text being edited is sent only when
you choose a row action or press Enter.

## Wiring

| LCD | UNO R3 |
| --- | --- |
| GND | GND |
| VCC | 5V |
| SDA | A4 |
| SCL | A5 |

## Repeat installation or reprogram the UNO

Close the game, GUI, and serial monitors first. From this folder:

```bash
./setup.sh
```

This installs the local CLI and Python environment if needed, installs the pinned
board core and LCD library, uploads the I²C scanner, records its results, generates
`firmware/lcd_serial/lcd_config.h` with the detected address, and uploads/verifies the
LCD control firmware. It then runs the real hardware checks. Internet access is
needed to download missing dependencies. No administrator access was needed on this
laptop; the account already belongs to `dialout`.

To reprogram with dependencies already installed:

```bash
.venv/bin/python program.py
```

If more than one UNO or LCD backpack is connected, select explicitly:

```bash
.venv/bin/python program.py --port /dev/ttyACM0 --address 0x27
```

The shared detection code uses the UNO USB identity and the device recorded in
`device_info.json`. It does not probe unrelated serial adapters, including the
robot's FT232H adapter.

## Hardware checks and logs

With the game and standalone GUI closed, run:

```bash
.venv/bin/python check_hardware.py
```

This writes all four complete rows, verifies the LCD controller's actual display RAM,
checks replacement by shorter text and clearing omitted rows, exercises backlight commands, verifies clearing,
and checks that malformed serial commands are rejected without breaking subsequent
commands. It leaves `Laptop connected` / `LCD ready` on the display.

The GUI controls and reconnection were also exercised against the real UNO. An
actual reset through its USB DTR line triggered automatic reconnection and restored
the last text and backlight setting. A readback confirms display RAM contents;
backlight tests confirm command acknowledgments and the firmware's reported state.

Local diagnostic files:

- `device_info.json`: detected board, serial identity, LCD address, and programming time.
- `logs/setup.log` and `logs/program.log`: installation/compiler/upload output.
- `logs/i2c_scan.txt`: scanner output, including `I2C 0x27`.
- `logs/hardware_check.json`: real hardware check results.
- `logs/gui_check.json` and `logs/gui_verified.png`: GUI/reconnection check results.
- `logs/game_lcd_check.json`: all four player names and reconnect restoration verified
  through the game's player setter and the real LCD, without starting cameras or robot services.
- `logs/app.log`: standalone GUI connection and command history.

Generated dependencies, caches, virtual environments, and logs are ignored by Git.

If the port is busy, close the other application using it. If access is denied,
check that your login session belongs to `dialout`. If display RAM verification
passes but the characters are hard to see, adjust the LCD backpack's contrast
trimmer. If an I²C scan finds no devices, check the four connections above.

## Files and serial protocol

- `app.py`: standalone GUI for two centered 18-character lines inside a custom LCD border.
- `lcd_worker.py`: shared reconnecting Qt worker used by the GUI and game.
- `lcd_device.py`: USB discovery, serial transport, and LCD commands.
- `program.py`: scanner upload, address selection, firmware upload, and checks.
- `firmware/i2c_scanner/`: I²C scanner sketch.
- `firmware/lcd_serial/`: serial LCD firmware and generated address configuration.
- `cli.sh`: Arduino CLI wrapper that keeps directories and build caches local.

The firmware uses 115200 baud, 8N1, with newline-terminated ASCII commands:

| Command | Response / behavior |
| --- | --- |
| `HELLO` | `READY LCD_SERIAL_2 20 4 0x27` |
| `TEXT <160 hexadecimal characters>` | Writes 80 bytes: 20 padded characters per row; responds `OK TEXT` |
| `CLEAR` | Clears all four rows; responds `OK CLEAR` |
| `LIGHT 0` / `LIGHT 1` | Backlight off / on; responds `OK LIGHT` |
| `STATUS` | `STATE <0-or-1> <160-hex-characters>` describing cached text and light setting |
| `VERIFY` | Reads LCD display RAM and compares it with cached text; responds `OK VERIFY` |
| `PING` | `OK PING` |

Errors start with `ERR`. The firmware uses fixed-size buffers and rejects invalid
or oversized commands. The GUI verifies display RAM after each text or clear command.
Python maps `┌ ┐ └ ┘ ─ │` to LCD character codes 1–6, respectively; printable ASCII
retains its normal byte values. The firmware initializes those six 5×8 glyphs at startup.
Serial commands remain ASCII because character bytes are carried as hexadecimal.

References: [Arduino CLI](https://docs.arduino.cc/arduino-cli/installation),
[hd44780 library](https://github.com/duinoWitchery/hd44780),
[pyserial](https://pyserial.readthedocs.io/en/stable/tools.html).
