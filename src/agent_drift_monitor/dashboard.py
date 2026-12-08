"""Terminal rendering: verdict lines, the status dashboard and the intervention log.

Shared by ``watch``, ``status``, ``interventions`` and ``demo`` so a verdict
looks the same everywhere. Color is optional and never the only signal: every
verdict also has its own glyph and word.
"""

from __future__ import annotations

import os
import shutil
import sys
import textwrap
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Judgement

STATUS_GLYPH = {"active": "●", "stalled": "■", "idle": "○", "starting": "◌", "finished": "◆"}
VERDICT_GLYPH = {
    "on_task": "✓",
    "drifting": "↗",
    "looping": "↻",
    "stuck": "✗",
    "done": "◆",
    "unclear": "·",
}
VERDICT_WORD = {"on_task": "on task"}
# Distinct hues per failure mode; on_task stays quiet.
_VERDICT_COLOR = {
    "drifting": "35",  # magenta
    "looping": "33",  # yellow
    "stuck": "31",  # red
    "done": "32",  # green
    "on_task": "2",  # dim
    "unclear": "2",
}

MAX_WIDTH = 100


def use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return bool(os.environ.get("FORCE_COLOR")) or sys.stdout.isatty()


def term_width() -> int:
    return min(MAX_WIDTH, shutil.get_terminal_size((MAX_WIDTH, 24)).columns)


class Style:
    """ANSI helpers that turn into no-ops when color is off."""

    def __init__(self, color: bool) -> None:
        self.color = color

    def sgr(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color and code else text

    def bold(self, text: str) -> str:
        return self.sgr(text, "1")

    def dim(self, text: str) -> str:
        return self.sgr(text, "2")

    def red(self, text: str) -> str:
        return self.sgr(text, "31")

    def green(self, text: str) -> str:
        return self.sgr(text, "32")

    def verdict(self, verdict: str, pad: int = 0) -> str:
        """``↗ drifting`` in the verdict's color, padded to ``pad`` visible chars."""
        word = VERDICT_WORD.get(verdict, verdict)
        text = f"{VERDICT_GLYPH.get(verdict, '·')} {word}"
        return self.sgr(text, _VERDICT_COLOR.get(verdict, "")) + " " * max(0, pad - len(text))


def wrap(label: str, text: str, width: int, indent: int = 7) -> list[str]:
    """``label`` then ``text`` wrapped with a hanging indent under the text."""
    head = " " * indent + f"{label:<7}"
    return textwrap.wrap(
        " ".join(text.split()),
        width=max(40, width),
        initial_indent=head,
        subsequent_indent=" " * len(head),
        break_on_hyphens=False,
    ) or [head.rstrip()]


def shorten(text: str, width: int) -> str:
    """One line, cut on a word boundary with an ellipsis."""
    return textwrap.shorten(" ".join(text.split()), width=max(20, width), placeholder="…")


def fmt_age(seconds: float) -> str:
    s = int(max(0, seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def rule(title: str, style: Style, width: int) -> str:
    """``── title ─────`` at a fixed width, dimmed."""
    return style.dim(f"── {title} ".ljust(width, "─"))


def evidence(agent: Any, verdict: str = "", n: int = 2) -> str:
    """What a flag is about: the repeated failing call for a loop, else the last calls."""
    if verdict == "looping":
        from .signals import repeated_failure

        if rep := repeated_failure(agent.recent):
            return f"{rep[0]}  ×{rep[1]}, failed each time"
    calls = [shorten(e.summary, 60) for e in agent.recent if e.kind == "tool_use"][-n:]
    return " · ".join(calls)


# -- verdict lines (watch + demo) -------------------------------------------


def render_judgements(
    results: Iterable[Judgement],
    style: Style,
    width: int | None = None,
    show_evidence: bool = True,
    suggest: bool = False,
) -> list[str]:
    """Lines for one judge pass. Quiet agents are folded into one line.

    ``suggest`` shows the judge's nudge even though nothing was recorded or
    sent (``drift-monitor check``).
    """
    width = width or term_width()
    out: list[str] = []
    quiet: list[str] = []
    failures: dict[str, list[str]] = {}
    for r in results:
        name = r.agent.label
        if r.error:
            failures.setdefault(r.error, []).append(name)
            continue
        ev = r.evaluation
        assert ev is not None
        v = ev.verdict.value
        if r.recovered:
            # Say "after nudge" only when a nudge was actually typed into the
            # session; a recorded nudge can't have caused anything.
            how = "after nudge" if r.nudge_delivered else "after flag"
            out.append(f"   {style.verdict(v, 11)} {name}  {style.green('↩ back on task ' + how)}")
            out.extend(wrap("why", ev.reasoning, width))
            continue
        if not ev.actionable:
            if v == "done":
                out.append(f"   {style.verdict(v, 11)} {name}")
                out.extend(wrap("why", ev.reasoning, width))
            else:
                quiet.append(name.rsplit(":", 1)[0])  # drop the session id
            continue
        conf = style.dim(f"{ev.confidence:.2f}")
        seen = evidence(r.agent, v) if show_evidence else ""
        if r.previous is ev.verdict and r.intervention is None and not r.below_threshold:
            # Same problem as last pass and the nudge is on cooldown: one line is enough.
            note = (
                "still " + v + ("; confirming" if r.held_for_confirmation else "; nudged already")
            )
            out.append(f"   {style.verdict(v, 11)} {name}  {style.dim(note)}")
            if seen:
                out.extend(wrap("saw", seen, width))
            continue
        if r.intervention and r.intervention.repeat:
            # Cooldown elapsed and it is still in trouble: a shorter repeat block.
            n = r.intervention.repeat + 1
            note = f"nudge #{n}, cooldown elapsed"
            out.append(f"   {style.verdict(v, 11)} {style.bold(name)}  {conf}  {style.dim(note)}")
            if seen:
                out.extend(wrap("saw", seen, width))
            out.extend(wrap("nudge", r.intervention.nudge, width))
            continue
        out.append(f"   {style.verdict(v, 11)} {style.bold(name)}  {conf}")
        if seen:
            out.extend(wrap("saw", seen, width))
        out.extend(wrap("why", ev.reasoning, width))
        if r.relabelled:
            out.extend(wrap("note", f"judge said stuck; relabelled ({r.relabelled})", width))
        if r.intervention:
            out.extend(wrap("nudge", r.intervention.nudge, width))
        elif suggest and ev.nudge:
            out.extend(wrap("nudge", ev.nudge + " (not sent)", width))
        elif r.held_for_confirmation:
            out.append(style.dim("       (held: waiting for a second actionable verdict)"))
        elif r.below_threshold:
            out.append(style.dim("       (below min_confidence: not acted on)"))
        else:
            out.append(style.dim("       (nudge held back: this agent was nudged recently)"))
    if quiet:
        out.append(f"   {style.verdict('on_task', 11)} {style.dim(', '.join(quiet))}")
    for err, names in failures.items():
        # One block per distinct error: a missing model fails every call the same way.
        who = names[0] if len(names) == 1 else f"{len(names)} agents"
        out.append(f"   {style.red('! judge failed')}  {who}")
        out.extend(wrap("error", err, width))
        if len(names) > 1:
            out.extend(wrap("agents", ", ".join(names), width))
    return out


# -- status dashboard -------------------------------------------------------


def _display_status(a: dict[str, Any]) -> str:
    ev = a.get("last_eval")
    if ev and ev.get("verdict") == "done" and a["status"] in ("active", "idle"):
        return "finished"
    return a["status"]


def render_status(
    snap: dict[str, Any],
    verbose: bool = False,
    color: bool = False,
    now: float | None = None,
    width: int | None = None,
) -> str:
    style = Style(color)
    width = width or term_width()
    now = now if now is not None else time.time()
    age = fmt_age(now - snap.get("generated_at", now))
    agents = snap.get("agents", [])
    counts: dict[str, int] = {}
    for a in agents:
        s = _display_status(a)
        counts[s] = counts.get(s, 0) + 1
    summary = ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) or "no agents"
    out = [
        style.bold("drift-monitor") + f"  {len(agents)} agents ({summary})  ·  snapshot {age} ago"
    ]
    stats = snap.get("judge_stats") or {}
    if stats:
        line = f"judge {snap.get('judge', '?')}  ·  {stats.get('calls', 0)} calls"
        if stats.get("errors"):
            line += "  ·  " + style.red(
                f"{stats['errors']} failed (last: {stats.get('last_error', '')})"
            )
        if snap.get("judging"):
            line += f"  ·  judging {snap['judging']} agent(s) now"
            if since := snap.get("judging_since"):
                line += f" ({fmt_age(now - since)})"
        out.append(style.dim(line) if not stats.get("errors") else line)
    if snap.get("unreadable_transcripts"):
        out.append(style.dim(f"{snap['unreadable_transcripts']} unreadable transcript(s) hidden"))
    out.append("")
    if not agents:
        out.append("  (no agents being tracked)")
    label_w = max([len(a["label"]) for a in agents] + [20])
    text_w = width - 14
    for a in agents:
        ev = a.get("last_eval")
        verdict = style.verdict(ev["verdict"]) if ev else style.dim("· not judged yet")
        status = _display_status(a)
        glyph = STATUS_GLYPH.get(status, "?")
        idle = "" if status == "active" else f"idle {fmt_age(a['idle_seconds'])}"
        out.append(f"  {glyph} {a['label']:<{label_w}}  {status:<8} {idle:<10} {verdict}")
        if verbose:
            out.extend(wrap("goal", a["goal"], width))
        else:
            out.append(f"       {'goal':<7}{shorten(a['goal'], text_w)}")
        if ev and ev["verdict"] not in ("on_task", "done"):
            if verbose and ev.get("reasoning"):
                out.extend(wrap("why", ev["reasoning"], width))
            if ev.get("nudge"):
                if verbose:
                    out.extend(wrap("nudge", ev["nudge"], width))
                else:
                    out.append(f"       {'nudge':<7}{shorten(ev['nudge'], text_w)}")
        if verbose:
            for e in a.get("recent", [])[-4:]:
                out.append(style.dim(f"         · [{e['kind']}] {shorten(e['summary'], text_w)}"))
    return "\n".join(out)


def render_interventions(
    rows: list[dict[str, Any]],
    verbose: bool = False,
    now: float | None = None,
    color: bool = False,
    width: int | None = None,
) -> str:
    if not rows:
        return "No interventions recorded yet."
    style = Style(color)
    width = width or term_width()
    now = now if now is not None else time.time()
    label_w = max([len(r.get("label", "")) for r in rows] + [20])
    out = [style.bold(f"{len(rows)} nudges") + style.dim("  (newest last)"), ""]
    for r in rows:
        where = "sent to tmux" if r.get("delivered") else "recorded"
        if r.get("repeat"):
            where += f" (repeat #{r['repeat'] + 1})"
        out.append(
            f"  {fmt_age(now - r.get('at', now)):>5} ago  {r.get('label', ''):<{label_w}}  "
            f"{style.verdict(r.get('verdict', ''), 11)} {style.dim(where)}"
        )
        if verbose:
            out.extend(wrap("nudge", r.get("nudge", ""), width))
            out.extend(wrap("why", r.get("reasoning", ""), width))
            out.extend(wrap("detail", r.get("detail", ""), width))
        else:
            out.append(f"       {'nudge':<7}{shorten(r.get('nudge', ''), width - 14)}")
    return "\n".join(out)
