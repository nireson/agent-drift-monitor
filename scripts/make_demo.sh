#!/usr/bin/env bash
# Regenerate the demo media in docs/.
#   docs/demo.gif, demo.png, demo-flag.png: the offline demo (synthetic agents,
#     verdicts replayed from a recorded qwen3.5:9b run);
#   docs/real-demo.gif, real-demo.png, real-loop.png: real public trajectories
#     from evals/real (see SOURCES.md), verdicts replayed from the recorded
#     Claude Haiku 5.5 run that `drift-monitor eval` replays.
# Needs Google Chrome or Chromium (set CHROME=... if it isn't found) and ffmpeg.
# No model is called and nothing outside the repo is read.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/render_demo.py
uv run python scripts/render_real.py
uv run python scripts/build_demo.py
uv run python scripts/render_shots.py
