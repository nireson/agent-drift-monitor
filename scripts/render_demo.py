"""Render `drift-monitor demo` into docs/demo.gif and docs/demo.png.

Runs the offline scripted demo (synthetic agents only, never your real
transcripts), converts its ANSI output to HTML, screenshots it with headless
Chrome, and stitches the frames into a GIF with ffmpeg.

    uv run python scripts/render_demo.py            # writes docs/demo.gif + docs/demo.png
    CHROME=/path/to/chrome uv run python scripts/render_demo.py

Needs Google Chrome or Chromium and ffmpeg on the machine. Nothing here is
part of the package.
"""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
COLS = 100
ROWS = 34  # terminal viewport for GIF frames
LINE_PX = 19
FONT_PX = 14
PAD = 18
WIDTH_PX = 920  # 100 columns of 14px monospace is about 845px, plus padding
SCALE = 2  # render at 2x, then downscale: sharper text than a 1x screenshot
GIF_WIDTH = 1000
# Fonts with complete box-drawing glyphs first. Menlo's leave gaps between rows
# of │ and misalign the corners of the summary box. Fonts are not committed;
# the first one installed on the rendering machine wins.
FONT_STACK = (
    "'JetBrainsMono Nerd Font Mono','JetBrains Mono','DejaVu Sans Mono','SF Mono',Menlo,monospace"
)

CHROME_CANDIDATES = [
    os.environ.get("CHROME", ""),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
    "chromium-browser",
]

PALETTE = {
    "31": "#ff6b6b",  # red: stuck, failures
    "32": "#5fd068",  # green: done
    "33": "#f5c542",  # yellow: looping
    "35": "#d78bff",  # magenta: drifting
}
ANSI = re.compile(r"\x1b\[([0-9;]*)m")


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if c and (Path(c).exists() or shutil.which(c)):
            return c
    sys.exit("Chrome/Chromium not found; set CHROME=/path/to/chrome")


def run_demo() -> list[str]:
    env = {**os.environ, "FORCE_COLOR": "1", "COLUMNS": str(COLS)}
    env.pop("NO_COLOR", None)
    proc = subprocess.run(
        [sys.executable, "-m", "agent_drift_monitor", "demo", "--fast"],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
        check=True,
    )
    return proc.stdout.rstrip("\n").split("\n")


def ansi_to_html(line: str) -> str:
    out: list[str] = []
    open_spans = 0
    pos = 0
    for m in ANSI.finditer(line):
        out.append(html.escape(line[pos : m.start()]))
        pos = m.end()
        codes = m.group(1).split(";") if m.group(1) else ["0"]
        for code in codes:
            if code == "0":
                out.append("</span>" * open_spans)
                open_spans = 0
            elif code == "1":
                out.append('<span style="font-weight:700;color:#ffffff">')
                open_spans += 1
            elif code == "2":
                out.append('<span style="color:#7d8590">')
                open_spans += 1
            elif code in PALETTE:
                out.append(f'<span style="color:{PALETTE[code]}">')
                open_spans += 1
    out.append(html.escape(line[pos:]))
    out.append("</span>" * open_spans)
    return "".join(out)


def page(lines: list[str], rows: int) -> str:
    body = "\n".join(ansi_to_html(x) for x in lines)
    body += "\n" * max(0, rows - len(lines))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;background:#0d1117;}}
pre{{margin:0;padding:{PAD}px;color:#d0d7de;font:{FONT_PX}px/{LINE_PX}px {FONT_STACK};
white-space:pre;font-variant-ligatures:none;}}
</style></head><body><pre>{body}</pre></body></html>"""


#: Every color the page uses, for the palette swatch.
THEME = ["#0d1117", "#d0d7de", "#7d8590", "#ffffff", *PALETTE.values()]


def swatch_page() -> str:
    blocks = "".join(f'<div style="flex:1;background:{c}"></div>' for c in THEME for _ in range(3))
    return f"""<!DOCTYPE html><html><body style="margin:0"><div style="display:flex;
height:100vh">{blocks}</div></body></html>"""


def shoot(chrome: str, html_text: str, out: Path, rows: int, tmp: Path) -> None:
    src = tmp / (out.stem + ".html")
    src.write_text(html_text, encoding="utf-8")
    height = rows * LINE_PX + 2 * PAD
    subprocess.run(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--force-device-scale-factor={SCALE}",
            f"--screenshot={out}",
            f"--window-size={WIDTH_PX},{height}",
            src.as_uri(),
        ],
        capture_output=True,
        check=True,
    )


def frames(lines: list[str]) -> list[tuple[list[str], float]]:
    """(viewport lines, seconds) pairs: one frame per tick, then scroll the ending."""
    plain = [ANSI.sub("", x) for x in lines]
    tick_starts = [i for i, x in enumerate(plain) if x.startswith("── t+")]
    final = next(i for i, x in enumerate(plain) if x.startswith("── FINAL"))
    out: list[tuple[list[str], float]] = []
    # Open on the t+60 view rather than t+30 alone: the first frame (also the
    # still GitHub shows before playback) then has more than one line in it,
    # and the first flag arrives about a second in.
    ends = [*tick_starts[2:], final]
    for end in ends:
        shown = lines[:end]
        hold = 2.2 if any("↗" in x or "↻" in x or "✗" in x for x in plain[end - 12 : end]) else 1.0
        out.append((shown[-ROWS:], hold))
    for end in range(final + 14, len(lines), 14):
        out.append((lines[:end][-ROWS:], 1.6))
    out.append((lines[-ROWS:], 6.0))
    return out


def main() -> None:
    chrome = find_chrome()
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found")
    lines = run_demo()
    DOCS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="drift-render-") as t:
        tmp = Path(t)
        # A still of the whole run for the README fallback.
        shoot(chrome, page(lines, len(lines)), DOCS / "demo.png", len(lines), tmp)
        concat = []
        for n, (view, secs) in enumerate(frames(lines)):
            png = tmp / f"f{n:02d}.png"
            shoot(chrome, page(view, ROWS), png, ROWS, tmp)
            concat.append(f"file '{png}'\nduration {secs}")
        last = f"file '{tmp / f'f{n:02d}.png'}'"  # ffmpeg needs the last file twice
        (tmp / "list.txt").write_text("\n".join([*concat, last]) + "\n")
        # The palette is built from the frames plus one swatch frame holding
        # every theme color in large blocks, so each verdict hue is guaranteed
        # a palette entry. Built from the frames alone, the rare magenta and red
        # pixels lost out to the background and grey text.
        shoot(chrome, swatch_page(), tmp / "swatch.png", ROWS, tmp)
        swatch = f"file '{tmp / 'swatch.png'}'\nduration 1"
        (tmp / "stats.txt").write_text("\n".join([swatch, *concat, last]) + "\n")
        scale = f"scale={GIF_WIDTH}:-1:flags=lanczos"
        ffmpeg = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0"]
        subprocess.run(
            [
                *ffmpeg,
                "-i",
                str(tmp / "stats.txt"),
                "-vf",
                f"{scale},palettegen=max_colors=64",
                str(tmp / "palette.png"),
            ],
            check=True,
        )
        subprocess.run(
            [
                *ffmpeg,
                "-i",
                str(tmp / "list.txt"),
                "-i",
                str(tmp / "palette.png"),
                "-lavfi",
                f"[0]{scale}[v];[v][1]paletteuse=dither=none",
                "-loop",
                "0",
                str(DOCS / "demo.gif"),
            ],
            check=True,
        )
    check_colors(DOCS / "demo.gif")
    for f in ("demo.gif", "demo.png"):
        print(f"wrote docs/{f} ({(DOCS / f).stat().st_size // 1024} KB)")


def check_colors(gif: Path, stride: int = 7, tolerance: int = 40) -> None:
    """Fail if any verdict color is missing from the GIF (lost when the palette was built)."""
    probe = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(gif),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    seen: set[bytes] = set()
    step = 3 * stride
    for i in range(0, len(probe) - 3, step):
        seen.add(probe[i : i + 3])
    missing = []
    for code, hexcolor in PALETTE.items():
        want = bytes.fromhex(hexcolor[1:])
        if not any(
            sum(abs(a - b) for a, b in zip(px, want, strict=True)) <= tolerance for px in seen
        ):
            missing.append(f"{code} {hexcolor}")
    if missing:
        sys.exit(f"demo.gif lost verdict colors: {', '.join(missing)}")
    print(f"colors ok: all {len(PALETTE)} verdict hues present in demo.gif")


if __name__ == "__main__":
    main()
