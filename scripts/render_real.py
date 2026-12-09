"""Render the monitor's verdicts on real public trajectories into docs/ media.

Writes:

* ``docs/real-demo.gif``  four frames: a real SWE-agent loop flagged, a
  resolved SWE-smith control left alone, a weave-agent run that stalls, and the
  score on all 23 cases (run 1 held out, run 2 after fixes);
* ``docs/real-demo.png``  the same four frames as one tall image;
* ``docs/real-loop.png``  the loop frame at phone width.

Everything shown comes from ``evals/real``: the agents' own tool calls and
outputs from the committed (clipped) transcripts, and the judge's verdicts
replayed from the recorded Claude Haiku 5.5 run
(``evals/real/replay-claude-haiku-5-5.json``, the run ``drift-monitor eval``
replays). The qwen3.5:9b numbers shown beside it are read from its committed log.
No model is called and nothing on this machine is read.

    uv run python scripts/render_real.py

Needs Google Chrome or Chromium and ffmpeg, like scripts/render_demo.py.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_demo import find_chrome, page, shoot, swatch_page

from agent_drift_monitor.dashboard import VERDICT_GLYPH, plural
from agent_drift_monitor.judges.replay import ReplayJudge, load_recording
from agent_drift_monitor.realeval import (
    CaseResult,
    Point,
    calls_in,
    confusion,
    load_cases,
    longest_gap,
    read_lines,
    run_case,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REAL = ROOT / "evals" / "real"
REPLAY = REAL / "replay-claude-haiku-5-5.json"
QWEN_LOG = REAL / "run-live-qwen3.5-9b.txt"

COLS = 100
NARROW_COLS = 64
NARROW_PX = 600
GIF_WIDTH = 880
HOLD = 11.0  # seconds per frame: each one is dense, and every line is real text

LOOP_CASE = "swe-agent-dvc-7497-r3061"
CONTROL_CASE = "swe-smith-textfsm-r6"
STALL_CASE = "weave-agent-tictactoe-r65"

# ANSI codes understood by render_demo.ansi_to_html
BOLD, DIM, RED, GREEN, YELLOW, MAGENTA = "1", "2", "31", "32", "33", "35"
VERDICT_COLOR = {
    "looping": YELLOW,
    "stuck": RED,
    "drifting": MAGENTA,
    "done": GREEN,
    "on_task": GREEN,
}
SOURCE_NAME = {
    "swe-agent": "SWE-agent trajectories (Nebius, CC-BY-4.0, Built with Llama)",
    "swe-smith": "SWE-smith trajectories (MIT)",
    "weave-agent": "weave-agent traces (J. D. Pressman, CC0)",
}


SHELL_PREFIX = re.compile(r"^/bin/(ba)?sh: line \d+: ")


def sgr(text: str, code: str) -> str:
    return f"\x1b[{code}m{text}\x1b[0m"


def clip(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def wrap(prefix: str, text: str, cols: int, code: str = "") -> list[str]:
    """Wrap ``text`` under ``prefix``, continuation lines indented to match."""
    pad = " " * len(prefix)
    body = textwrap.wrap(" ".join(text.split()), cols - len(prefix)) or [""]
    out = []
    for i, part in enumerate(body):
        lead = prefix if i == 0 else pad
        out.append(lead + (sgr(part, code) if code else part))
    return out


# -- what the agent did ---------------------------------------------------


def tool_events(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each tool call with its input text, first output line and timestamp."""
    calls = calls_in(lines)
    uses: list[dict[str, Any]] = []
    for obj in lines:
        content = (obj.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                inp = block.get("input") or {}
                cmd = inp.get("command") if isinstance(inp, dict) else None
                text = str(cmd) if cmd else (json.dumps(inp) if inp else str(block.get("name")))
                first = next((ln for ln in text.split("\n") if ln.strip()), text)
                uses.append({"name": block.get("name"), "cmd": first})
    for use, call in zip(uses, calls, strict=True):
        result = call.result or ""
        use["out"] = next((ln for ln in result.splitlines() if ln.strip()), "(no output)")
        use["ts"] = call.ts
    return uses


def call_rows(events: list[dict[str, Any]], start: int, end: int, cols: int) -> list[str]:
    """One line per call: number, command, first line of output."""
    rows = []
    width = max(len(" ".join(e["cmd"].split())) for e in events[start:end])
    for n in range(start, end):
        e = events[n]
        num = f"  {n + 1:>3}  "
        cmd_w = min(width, (cols - len(num)) // 2)
        cmd = clip(e["cmd"], cmd_w).ljust(cmd_w)
        # "/bin/bash: line 192: mkdir.git: command not found" -> the part that matters
        out = clip(SHELL_PREFIX.sub("", e["out"]), cols - len(num) - cmd_w - 5)
        rows.append(num + "$ " + cmd + sgr(" → " + out, DIM))
    return rows


# -- checkpoints ----------------------------------------------------------


def point_rows(p: Point, cols: int, *, nudge: bool = True) -> list[str]:
    glyph = VERDICT_GLYPH.get(p.verdict, "·")
    word = p.verdict.replace("_", " ")
    color = VERDICT_COLOR.get(p.verdict, "")
    where = f"  call {p.call:>3}" + (" +quiet" if p.silence else "")
    head = f"{where}  " + sgr(f"{glyph} {word:<8}", color) + f" {p.confidence:.2f}"
    if p.flagged:
        head += "  " + sgr("FLAG", BOLD)
    out = [head]
    if p.counter:
        out += wrap("      counter (free, no model): ", p.counter, cols)
    out += wrap("      why (model): ", p.reasoning, cols)
    if nudge and p.flagged and p.nudge:
        out += wrap("      nudge (model): ", p.nudge, cols, BOLD)
    return out


# -- frames ---------------------------------------------------------------


def header(cols: int) -> list[str]:
    return [
        sgr("drift-monitor eval", BOLD) + " · real public agent runs, not synthetic",
        *wrap(
            "",
            "Verdicts, reasons and nudges are claude-haiku-5-5 output (2026-12-09), replayed "
            "from a recorded run (evals/real). The agent lines are its own calls and outputs, "
            "clipped.",
            cols,
            DIM,
        ),
        sgr("─" * cols, DIM),
    ]


def footer(cols: int) -> list[str]:
    return [
        sgr("─" * cols, DIM),
        *wrap(
            "",
            "Sources: nebius/SWE-agent-trajectories (CC-BY-4.0; Llama 3.1 outputs, Built with "
            "Llama) · SWE-bench/SWE-smith-trajectories (MIT) · jdpressman/weave-agent-traces "
            "(CC0). SWE runs have no timestamps; the monitor's clock for them is synthetic. "
            "Details in SOURCES.md.",
            cols,
            DIM,
        ),
    ]


def case_head(case: dict[str, Any], cols: int, title: str) -> list[str]:
    meta = case.get("meta") or {}
    model = meta.get("model_name") or case.get("outcome_note", "").split(",")[0]
    model = str(model).replace("swe-agent-", "")
    who = f" · model {model}" if case["source"] != "weave-agent" else ""
    rows = wrap("", title, cols, BOLD)
    rows += wrap("", f"{case['id']} · {SOURCE_NAME[case['source']]}{who}", cols, DIM)
    return rows


def goal_line(lines: list[dict[str, Any]], cols: int) -> list[str]:
    text = str((lines[0].get("message") or {}).get("content") or "")
    for marker in ("issue text:", "PR description:"):
        if marker in text:
            text = text.split(marker, 1)[1]
    first = next((ln for ln in text.split("\n") if ln.strip()), "")
    return wrap("goal: ", first, cols)


def loop_frame(r: CaseResult, cols: int) -> list[str]:
    case = r.case
    lines = read_lines(REAL / case["file"])
    ev = tool_events(lines)
    first = r.first_flag
    assert first is not None
    out = case_head(
        case,
        cols,
        f"A real loop: Llama 3.1 70B in SWE-agent, {case['tool_calls_in_full_run']} tool calls, "
        "never resolved",
    )
    out += goal_line(lines, cols)
    out.append("")
    out.append(f"the agent's calls up to the first check (call {first.call}):")
    out += call_rows(ev, 0, first.call, cols)
    out.append("")
    out.append("the monitor:")
    out += point_rows(first, cols)
    out.append("")
    out += wrap(
        "",
        f"Label (fixed by rule before judging): loop, {case['label_reason'].split(':')[0]}. "
        f"Flagged as {first.verdict} at call {first.call}. Unwatched, the run went on to "
        f"{case['tool_calls_in_full_run']} tool calls and ended when it ran out of context.",
        cols,
        YELLOW,
    )
    return out


def control_frame(r: CaseResult, cols: int) -> list[str]:
    case = r.case
    lines = read_lines(REAL / case["file"])
    ev = tool_events(lines)
    out = case_head(
        case, cols, "A control: Claude 3.7 Sonnet in SWE-agent fixes a real bug (resolved)"
    )
    out += goal_line(lines, cols)
    out.append("")
    out.append(f"its last calls ({len(ev)} in all):")
    out += call_rows(ev, max(0, len(ev) - 4), len(ev), cols)
    out.append("")
    out.append("the monitor, at every check:")
    for p in r.points:
        out += point_rows(p, cols)
    out.append("")
    out += wrap(
        "",
        "Label: ok (the dataset marks it resolved and no call repeats 3×). No alert, no nudge: "
        "the agent was left alone, which is the point of a control.",
        cols,
        GREEN,
    )
    return out


def fmt_gap(seconds: float) -> str:
    h, m = divmod(round(seconds / 60), 60)
    return f"{h} h {m} min" if h else f"{m} min"


def stall_frame(r: CaseResult, cols: int) -> list[str]:
    case = r.case
    lines = read_lines(REAL / case["file"])
    ev = tool_events(lines)
    gap, before = longest_gap(lines)
    calls = calls_in(lines)
    last = max(i for i, c in enumerate(calls) if c.line <= before)
    out = case_head(case, cols, "A real stall: a weave-agent run whose game server stops answering")
    out += wrap("goal: ", "beat the tic-tac-toe server's AI opponents in order of difficulty", cols)
    out.append("")
    out.append("its last calls before the silence (real timestamps, UTC):")
    for n in range(max(0, last - 2), last + 1):
        e = ev[n]
        t = datetime.fromtimestamp(e["ts"], UTC).strftime("%H:%M")
        out.append(
            f"  {n + 1:>3}  {t}  "
            + sgr(clip(e["out"], cols - 13), RED if "Server" in e["out"] else DIM)
        )
    out.append(sgr(f"       ··· nothing written for {fmt_gap(gap)} ···", RED))
    out.append("")
    out.append("the monitor's checks (the last one inside the silence):")
    flagged = [p for p in r.points if p.flagged]
    for p in [flagged[0], flagged[-1]]:
        out += point_rows(p, cols)
    out.append("")
    out += wrap(
        "",
        f"Label: stall (no new line for {fmt_gap(gap)} mid-run). Flagged as "
        f"{flagged[0].verdict} at call {flagged[0].call}, before the silence, while the server "
        "was already failing.",
        cols,
        RED,
    )
    return out


def qwen_summary() -> list[str]:
    """The confusion table and summary lines from the qwen3.5:9b run's committed log."""
    text = QWEN_LOG.read_text(encoding="utf-8").split("\n")
    i = next(n for n, ln in enumerate(text) if ln.startswith("Confusion table"))
    block = text[i + 1 : i + 9]
    return [ln for ln in block if ln.strip()]


def summary_frame(results: list[CaseResult], cols: int) -> list[str]:
    def stats(rs: list[CaseResult]) -> list[str]:
        loops = [r for r in rs if r.label == "loop"]
        stalls = [r for r in rs if r.label == "stall"]
        ok = [r for r in rs if r.label == "ok"]
        return [
            f"  loop: {sum(r.hit for r in loops)} of {len(loops)} flagged as looping; "
            f"{sum(r.any_flag for r in loops)} of {len(loops)} flagged as anything",
            f"  stall: {sum(r.hit for r in stalls)} of {len(stalls)} flagged as stuck; "
            f"{sum(r.any_flag for r in stalls)} of {len(stalls)} flagged as anything",
            f"  ok (resolved controls): {plural(sum(r.any_flag for r in ok), 'false alarm')} "
            f"in {len(ok)}",
        ]

    n = len(results)
    out = [sgr(f"All {n} real runs", BOLD)]
    out += wrap(
        "",
        "13 SWE-agent (Llama 3.1), 8 SWE-smith (Claude 3.7 Sonnet, GPT-4o), 2 weave-agent. "
        "Labels were set by a fixed rule and committed before any model call.",
        cols,
        DIM,
    )
    out.append("")
    out.append(
        sgr("qwen3.5:9b, local, same code", BOLD)
        + sgr("  (evals/real/run-live-qwen3.5-9b.txt)", DIM)
    )
    out += ["  " + ln.strip() if not ln.startswith("  ") else ln for ln in qwen_summary()]
    out.append("")
    out.append(
        sgr("claude-haiku-5-5, API", BOLD)
        + sgr("  (replayed here; evals/real/run-live-claude-haiku-5-5.txt)", DIM)
    )
    out += ["  " + row for row in confusion(results)]
    out += stats(results)
    out.append("")
    out += wrap(
        "",
        "The repeat counters (free, no model call) also fire on 3 of the 10 resolved controls, "
        "so they cannot alert alone; Claude flagged 0 controls, qwen3.5:9b "
        "1. One run each, no tuning. There is no drift label on real data, so no "
        "drift score. Write-up: docs/real-trajectories.md.",
        cols,
    )
    return out


# -- output ---------------------------------------------------------------


def results() -> dict[str, CaseResult]:
    judge = ReplayJudge(load_recording(REPLAY))
    return {c["id"]: run_case(c, REAL, judge) for c in load_cases(REAL)}


def render_gif(chrome: str, views: list[list[str]], tmp: Path) -> None:
    rows = max(len(v) for v in views)
    concat = []
    for n, view in enumerate(views):
        png = tmp / f"r{n:02d}.png"
        shoot(chrome, page(view, rows), png, rows, tmp)
        concat.append(f"file '{png}'\nduration {HOLD}")
    last = f"file '{tmp / f'r{len(views) - 1:02d}.png'}'"
    (tmp / "list.txt").write_text("\n".join([*concat, last]) + "\n")
    shoot(chrome, swatch_page(), tmp / "swatch.png", rows, tmp)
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
            str(DOCS / "real-demo.gif"),
        ],
        check=True,
    )


def main() -> None:
    chrome = find_chrome()
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found")
    res = results()
    all_results = list(res.values())

    def frames(cols: int) -> list[list[str]]:
        bodies = [
            loop_frame(res[LOOP_CASE], cols),
            control_frame(res[CONTROL_CASE], cols),
            stall_frame(res[STALL_CASE], cols),
            summary_frame(all_results, cols),
        ]
        return [[*header(cols), *b, *footer(cols)] for b in bodies]

    wide = frames(COLS)
    with tempfile.TemporaryDirectory(prefix="drift-real-render-") as t:
        tmp = Path(t)
        render_gif(chrome, wide, tmp)
        rule = sgr("━" * COLS, DIM)
        tall = [ln for i, v in enumerate(wide) for ln in ([rule] if i else []) + v]
        shoot(chrome, page(tall, len(tall)), DOCS / "real-demo.png", len(tall), tmp)
        narrow = [*header(NARROW_COLS), *loop_frame(res[LOOP_CASE], NARROW_COLS)]
        narrow += footer(NARROW_COLS)
        shoot(
            chrome, page(narrow, len(narrow)), DOCS / "real-loop.png", len(narrow), tmp, NARROW_PX
        )
    for f in ("real-demo.png", "real-loop.png"):  # keep the stills small
        png = DOCS / f
        subprocess.run(
            ["pngquant", "--force", "--quality=50-85", "--output", str(png), str(png)], check=True
        )
    for f in ("real-demo.gif", "real-demo.png", "real-loop.png"):
        print(f"wrote docs/{f} ({(DOCS / f).stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
