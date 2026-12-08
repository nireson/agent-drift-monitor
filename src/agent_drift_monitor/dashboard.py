"""Render status snapshots and intervention logs as plain text."""

from __future__ import annotations

import os
import sys
import time
from typing import Any

STATUS_GLYPH = {"active": "●", "stalled": "■", "idle": "○", "starting": "◌"}
VERDICT_GLYPH = {
    "on_task": "✓",
    "drifting": "↗",
    "looping": "↻",
    "stuck": "✗",
    "done": "✓",
    "unclear": "·",
}
_COLOR = {"drifting": "33", "looping": "33", "stuck": "31", "on_task": "32", "done": "32"}


def use_color() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _paint(text: str, verdict: str, color: bool) -> str:
    code = _COLOR.get(verdict)
    return f"\033[{code}m{text}\033[0m" if color and code else text


def fmt_age(seconds: float) -> str:
    s = int(max(0, seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def render_status(
    snap: dict[str, Any], verbose: bool = False, color: bool = False, now: float | None = None
) -> str:
    now = now if now is not None else time.time()
    age = fmt_age(now - snap.get("generated_at", now))
    counts = " ".join(f"{k}:{v}" for k, v in sorted(snap.get("counts", {}).items()))
    out = [f"drift-monitor  snapshot {age} ago  [{counts or 'no agents'}]", ""]
    agents = snap.get("agents", [])
    if not agents:
        out.append("  (no agents being tracked)")
    for a in agents:
        ev = a.get("last_eval")
        verdict = ""
        if ev:
            v = ev["verdict"]
            verdict = _paint(f"{VERDICT_GLYPH.get(v, '·')} {v}", v, color)
        glyph = STATUS_GLYPH.get(a["status"], "?")
        out.append(
            f"  {glyph} {a['label']:<26} {a['status']:<8} idle {fmt_age(a['idle_seconds']):<6} "
            f"{verdict}"
        )
        out.append(f"      goal:  {a['goal'][:88]}")
        if ev and ev["verdict"] not in ("on_task", "done"):
            if ev.get("nudge"):
                out.append(f"      nudge: {ev['nudge'][:88]}")
            elif verbose and ev.get("reasoning"):
                out.append(f"      why:   {ev['reasoning'][:88]}")
        if verbose:
            for e in a.get("recent", [])[-4:]:
                out.append(f"        · [{e['kind']}] {e['summary'][:80]}")
    return "\n".join(out)


def render_interventions(
    rows: list[dict[str, Any]], verbose: bool = False, now: float | None = None
) -> str:
    if not rows:
        return "No interventions recorded yet."
    now = now if now is not None else time.time()
    out = [f"interventions ({len(rows)} shown, newest last)", ""]
    for r in rows:
        sent = "sent" if r.get("delivered") else "recorded"
        out.append(
            f"  {fmt_age(now - r.get('at', now)):>5} ago  {r.get('label', ''):<26} "
            f"{r.get('verdict', ''):<9} {r.get('channel', '')}/{sent}"
        )
        out.append(f"      nudge:  {r.get('nudge', '')[:96]}")
        if verbose:
            out.append(f"      why:    {r.get('reasoning', '')[:96]}")
            out.append(f"      detail: {r.get('detail', '')[:96]}")
    return "\n".join(out)
