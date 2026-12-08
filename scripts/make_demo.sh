#!/usr/bin/env bash
# Regenerate docs/demo.gif, demo.png and demo-flag.png from the offline demo
# (synthetic agents, verdicts replayed from a recorded qwen3.5:9b run).
# Needs Google Chrome or Chromium (set CHROME=... if it isn't found) and ffmpeg.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/render_demo.py
