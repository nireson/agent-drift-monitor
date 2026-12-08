#!/usr/bin/env bash
# Regenerate docs/demo.gif and docs/demo.png from the offline scripted demo.
# Needs Google Chrome or Chromium (set CHROME=... if it isn't found) and ffmpeg.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/render_demo.py
