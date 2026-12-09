"""Render the README screenshots from real `drift-monitor` output.

Writes docs/report-desktop.png, report-phone.png (the HTML run report in
docs/demo/), docs/term-report.png (`drift-monitor report`) and docs/term-eval.png
(the tail of `drift-monitor eval`). Both commands replay the committed
claude-haiku-5-5 verdicts (evals/real/replay-claude-haiku-5-5.json): no model is
called. Needs Google Chrome or Chromium and pngquant (images stay small).

    uv run python scripts/render_shots.py
"""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_demo import FONT_STACK, ansi_to_html, find_chrome

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CASE = "swe-agent-dvc-7497-r3061"
LINE_PX = 20
FONT_PX = 14.5


def cli(*args: str) -> list[str]:
    env = {**os.environ, "FORCE_COLOR": "1", "COLUMNS": "100"}
    env.pop("NO_COLOR", None)
    out = subprocess.run(
        [sys.executable, "-m", "agent_drift_monitor", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
        check=True,
    ).stdout
    return out.rstrip("\n").split("\n")


def window(title: str, lines: list[str]) -> str:
    body = "\n".join(ansi_to_html(x) for x in lines)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;background:#0b0f17;}}
.w{{margin:18px;background:#161b22;border:1px solid #30363d;border-radius:10px;overflow:hidden}}
.bar{{background:#1f252e;padding:11px 16px;font:{FONT_PX}px {FONT_STACK};color:#9aa4b0;
display:flex;gap:8px;align-items:center}}
.d{{width:12px;height:12px;border-radius:50%;display:inline-block}}
pre{{margin:0;padding:16px 20px 20px;color:#d0d7de;font:{FONT_PX}px/{LINE_PX}px {FONT_STACK};
white-space:pre;font-variant-ligatures:none}}
</style></head><body><div class="w"><div class="bar">
<span class="d" style="background:#ff5f56"></span><span class="d" style="background:#ffbd2e"></span>
<span class="d" style="background:#27c93f"></span>&nbsp;&nbsp;{html.escape(title)}</div>
<pre>{body}</pre></div></body></html>"""


def shoot(chrome: str, src: Path, out: Path, width: int, height: int, scale: float) -> None:
    subprocess.run(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--force-device-scale-factor={scale}",
            f"--screenshot={out}",
            f"--window-size={width},{height}",
            src.as_uri(),
        ],
        capture_output=True,
        check=True,
    )


def shrink(path: Path) -> None:
    subprocess.run(
        ["pngquant", "--force", "--quality=70-95", "--output", str(path), str(path)], check=True
    )
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")


def terminal(chrome: str, tmp: Path, name: str, title: str, lines: list[str]) -> None:
    src = tmp / f"{name}.html"
    src.write_text(window(title, lines), encoding="utf-8")
    height = len(lines) * LINE_PX + 36 + 36 + 40
    out = DOCS / f"{name}.png"
    shoot(chrome, src, out, 960, height, 2)
    shrink(out)


def main() -> None:
    chrome = find_chrome()
    if not shutil.which("pngquant"):
        sys.exit("pngquant not found")
    report = (DOCS / "demo" / f"{CASE}.html").as_uri()
    with tempfile.TemporaryDirectory(prefix="drift-shots-") as t:
        tmp = Path(t)
        terminal(chrome, tmp, "term-report", f"$ drift-monitor report {CASE}", cli("report", CASE))
        tail = cli("eval")[-15:]
        terminal(chrome, tmp, "term-eval", "$ drift-monitor eval | tail -n 15", tail)
        for name, width, height, scale in (
            ("report-desktop", 900, 920, 1.333),
            ("report-phone", 390, 1000, 1.333),
        ):
            out = DOCS / f"{name}.png"
            shoot(chrome, Path(report.removeprefix("file://")), out, width, height, scale)
            shrink(out)


if __name__ == "__main__":
    main()
