#!/usr/bin/env bash
set -euo pipefail
LCD_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ARDUINO_DIRECTORIES_DATA="$LCD_PROJECT_DIR/.arduino/data"
export ARDUINO_DIRECTORIES_DOWNLOADS="$LCD_PROJECT_DIR/.arduino/downloads"
export ARDUINO_DIRECTORIES_USER="$LCD_PROJECT_DIR/.arduino/user"
export ARDUINO_BUILD_CACHE_PATH="$LCD_PROJECT_DIR/.build/cache"
exec "$LCD_PROJECT_DIR/.tools/bin/arduino-cli" "$@"

