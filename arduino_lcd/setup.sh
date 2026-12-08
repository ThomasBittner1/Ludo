#!/usr/bin/env bash
# Install into this folder only, scan the UNO, upload firmware, and verify the LCD.
set -euo pipefail
LCD_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$LCD_PROJECT_DIR"
mkdir -p .tools/bin .downloads .arduino/data .arduino/downloads .arduino/user logs
export PIP_CACHE_DIR="$LCD_PROJECT_DIR/.downloads/pip"

if [[ ! -x .tools/bin/arduino-cli ]]; then
    case "$(uname -s):$(uname -m)" in
        Linux:x86_64) LCD_CLI_PLATFORM=Linux_64bit ;;
        *) echo "This bootstrap supports Linux x86_64 (the detected laptop)." >&2; exit 1 ;;
    esac
    LCD_CLI_VERSION=1.6.0
    LCD_CLI_ARCHIVE="arduino-cli_${LCD_CLI_VERSION}_${LCD_CLI_PLATFORM}.tar.gz"
    LCD_CLI_RELEASE="https://github.com/arduino/arduino-cli/releases/download/v${LCD_CLI_VERSION}"
    curl -fL --retry 3 "$LCD_CLI_RELEASE/$LCD_CLI_ARCHIVE" -o ".downloads/$LCD_CLI_ARCHIVE"
    curl -fsSL --retry 3 "$LCD_CLI_RELEASE/${LCD_CLI_VERSION}-checksums.txt" -o .downloads/checksums.txt
    (
        cd .downloads
        awk -v archive="$LCD_CLI_ARCHIVE" '$2 == archive {print}' checksums.txt > selected-checksum.txt
        test -s selected-checksum.txt
        sha256sum --check selected-checksum.txt
    )
    tar -xzf ".downloads/$LCD_CLI_ARCHIVE" -C .tools/bin arduino-cli
fi
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install -r requirements.txt
./cli.sh core update-index
./cli.sh core install arduino:avr@1.8.8
./cli.sh lib install hd44780@1.3.2
exec .venv/bin/python program.py "$@"
