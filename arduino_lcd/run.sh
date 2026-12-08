#!/usr/bin/env bash
set -euo pipefail
LCD_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$LCD_PROJECT_DIR"
exec "$LCD_PROJECT_DIR/.venv/bin/python" "$LCD_PROJECT_DIR/app.py" "$@"
