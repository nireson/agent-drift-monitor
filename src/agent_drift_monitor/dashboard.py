"""Terminal rendering: verdict lines, the status dashboard and the intervention log.

Shared by ``watch``, ``status``, ``interventions`` and ``demo`` so a verdict
looks the same everywhere. Color is optional and never the only signal: every
verdict also has its own glyph and word.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import textwrap
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Judgement

# Neutral shapes, distinct from the verdict glyphs, so a row never shows ◆ twice.
STATUS_GLYPH = {"active": "●", "stalled": "■", "idle": "○", "starting": "◌", "finished": "·"}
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


# C0 and C1 control characters plus DEL, except tab and newline.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def sanitize(text: object) -> str:
    """Make transcript or model text safe to print.

    Tool results are untrusted (web pages, file contents), so they can carry
    escape sequences that clear the screen, retitle the terminal or plant
    hyperlinks. ESC and BEL become a visible ``␛``; other control characters
    are dropped.
    """
    s = str(text)
    if not _CONTROL.search(s):
        return s
    return _CONTROL.sub(lambda m: "␛" if m.group() in "\x1b\x07\x9b\x9d" else "", s)


def plural(n: int, word: str, many: str | None = None) -> str:
    """``1 call``, ``3 calls``."""
    return f"{n} {word if n == 1 else (many or word + 's')}"


def fit(text: str, width: int) -> str:
    """Cut a label to ``width``, giving up its least specific parts first.

    Labels look like ``project › role:sessionid`` or ``project:sessionid``.
    The project prefix is shortened first (many agents share it), then the
    session id is dropped, then what is left is cut in the middle.
    """
    text = sanitize(text)
    if len(text) <= width:
        return text
    project, arrow, rest = text.partition(" › ")
    if arrow:
        room = width - len(rest) - 3
        if room >= 6:
            return project[: room - 1] + "…" + arrow + rest
        return fit(rest, width)
    head, sep, tail = text.rpartition(":")
    if sep and len(tail) == 8 and len(head) <= width:
        return head  # the session id is the least useful part when space is short
    if width < 8:
        return text[:width]
    tail = (width - 1) * 3 // 5
    return text[: width - 1 - tail] + "…" + text[-tail:]


def fit_labels(labels: list[str], width: int) -> list[str]:
    """Fit a column of labels so they stay aligned.

    When any ``project › role`` label is too wide, the project prefix is dropped
    from every such row (rather than cut to a different length on each), so
    the column reads evenly. Each label is then fitted on its own.
    """
    clean = [sanitize(x) for x in labels]
    if any(len(x) > width and " › " in x for x in clean):
        clean = [x.partition(" › ")[2] or x for x in clean]
    return [fit(x, width) for x in clean]


def wrap(
    label: str, text: str, width: int, indent: int = 7, max_lines: int | None = None
) -> list[str]:
    """``label`` then ``text`` wrapped with a hanging indent under the text."""
    head = " " * indent + f"{label:<7}"
    lines = textwrap.wrap(
        " ".join(sanitize(text).split()),
        width=max(40, width),
        initial_indent=head,
        subsequent_indent=" " * len(head),
        break_on_hyphens=False,
    ) or [head.rstrip()]
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][: max(40, width) - 1].rstrip() + "…"
    return lines


def shorten(text: str, width: int) -> str:
    """One line, cut on a word boundary with an ellipsis."""
    return textwrap.shorten(" ".join(sanitize(text).split()), width=max(20, width), placeholder="…")


def fmt_age(seconds: float) -> str:
    s = int(max(0, seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    if s < 2 * 86400:
        return f"{s // 3600}h{(s % 3600) // 60:02d}m"
    return f"{s // 86400}d"


def rule(title: str, style: Style, width: int) -> str:
    """``── title ─────`` at a fixed width, dimmed."""
    return style.dim(f"── {title} ".ljust(width - 1, "─"))


def evidence(agent: Any, verdict: str = "", n: int = 2) -> str:
    """What a flag is about: the repeated failing call for a loop, else the last calls.

    Identical consecutive calls are collapsed to ``call ×N``.
    """
    if verdict == "looping":
        from .signals import loop_evidence, repeated_failure

        if rep := repeated_failure(agent.recent):
            return f"{rep[0]}  ×{rep[1]}, failed each time"
        if (found := loop_evidence(agent.recent)) and "failed" in found:
            return found + ", with different flags"
    runs: list[list[Any]] = []
    for e in agent.recent:
        if e.kind != "tool_use":
            continue
        if runs and runs[-1][0] == e.summary:
            runs[-1][1] += 1
        else:
            runs.append([e.summary, 1])
    parts = [shorten(s, 60) + (f" ×{k}" if k > 1 else "") for s, k in runs[-n:]]
    return " · ".join(parts)


# -- verdict lines (watch + demo) -------------------------------------------


def render_judgements(
    results: Iterable[Judgement],
    style: Style,
    width: int | None = None,
    show_evidence: bool = True,
    suggest: bool = False,
    verbose: bool = False,
) -> list[str]:
    """Lines for one judge pass. Quiet agents are folded into one line.

    ``suggest`` shows the judge's nudge even though nothing was recorded or
    sent (``drift-monitor check``). ``verbose`` gives every verdict its own
    line and reason, on-task ones included.
    """
    width = width or term_width()
    out: list[str] = []
    quiet: list[str] = []

    def headline(v: str, name: str, note: str = "", styled: str = "", bold: bool = False) -> None:
        """The verdict line. A note that would overflow goes on its own line."""
        line = f"   {style.verdict(v, 11)} {style.bold(name) if bold else name}"
        if not note:
            out.append(line)
        elif 15 + len(name) + 2 + len(note) <= width:
            out.append(f"{line}  {styled or note}")
        else:
            out.extend([line, " " * 15 + (styled or note)])

    failures: dict[str, list[str]] = {}
    for r in results:
        name = sanitize(r.agent.label)
        if r.error:
            failures.setdefault(r.error, []).append(name)
            continue
        ev = r.evaluation
        assert ev is not None
        v = ev.verdict.value
        if r.recovered:
            # Say "after nudge" only when a nudge was actually typed into the
            # session; a recorded nudge can't have caused anything.
            note = "↩ back on task " + ("after nudge" if r.nudge_delivered else "after flag")
            headline(v, name, note, style.green(note))
            out.extend(wrap("why", ev.reasoning, width))
            continue
        if not ev.actionable:
            if v == "unclear" and r.relabelled:
                headline(v, name, r.relabelled, style.dim(r.relabelled))
                continue
            if v == "done" or verbose:
                out.append(f"   {style.verdict(v, 11)} {name}")
                out.extend(wrap("why", ev.reasoning, width))
            else:
                quiet.append(name)
            continue
        conf = style.dim(f"{ev.confidence:.2f}")
        seen = evidence(r.agent, v) if show_evidence else ""
        if r.previous is ev.verdict and r.intervention is None and not r.below_threshold:
            # Same problem as last pass and the nudge is on cooldown: one line is enough.
            note = f"still {v} " + ("(confirming)" if r.held_for_confirmation else "(nudged)")
            headline(v, name, note, style.dim(note))
            if seen:
                out.extend(wrap("saw", seen, width))
            continue
        if r.intervention and r.intervention.repeat:
            # Cooldown elapsed and it is still in trouble: a shorter repeat block.
            n = r.intervention.repeat + 1
            note = f"{ev.confidence:.2f}  nudge #{n}, cooldown elapsed"
            headline(v, name, note, f"{conf}  {style.dim(note[6:])}", bold=True)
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
        # Drop the session id unless two folded agents would then look the same;
        # keep "project › role" together when wrapping.
        short = [q.rsplit(":", 1)[0] for q in quiet]
        quiet = [
            (q if short.count(s) > 1 else s).replace(" › ", "\u00a0›\u00a0")
            for q, s in zip(quiet, short, strict=True)
        ]
        names = textwrap.wrap(", ".join(quiet), width=max(30, width - 15), break_on_hyphens=False)
        out.append(f"   {style.verdict('on_task', 11)} {style.dim(names[0])}")
        out.extend(" " * 15 + style.dim(x) for x in names[1:])
    for err, names in failures.items():
        # One block per distinct error: a missing model fails every call the same way.
        who = names[0] if len(names) == 1 else plural(len(names), "agent")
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
    show_age: bool = True,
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
        style.bold("drift-monitor") + f"  {plural(len(agents), 'agent')} ({summary})",
    ]
    if show_age:
        out.append(style.dim(f"snapshot {age} ago"))
    stats = snap.get("judge_stats") or {}
    if stats:
        line = (
            f"judge {sanitize(snap.get('judge', '?'))}  ·  {plural(stats.get('calls', 0), 'call')}"
        )
        if stats.get("errors"):
            line += "  ·  " + style.red(f"{stats['errors']} failed")
        if snap.get("judging"):
            line += f"  ·  judging {plural(snap['judging'], 'agent')} now"
            if since := snap.get("judging_since"):
                line += f" ({fmt_age(now - since)})"
        out.append(style.dim(line) if not stats.get("errors") else line)
        if stats.get("errors") and stats.get("last_error"):
            out.append(style.red(f"last error: {shorten(stats['last_error'], width - 12)}"))
    if snap.get("unreadable_transcripts"):
        n = snap["unreadable_transcripts"]
        out.append(style.dim(f"{plural(n, 'unreadable transcript')} hidden"))
    if agents:
        shown = {_display_status(a) for a in agents}
        legend = "  ".join(f"{g} {s}" for s, g in STATUS_GLYPH.items() if s in shown)
        out.append(style.dim(legend))
    out.append("")
    if not agents:
        out.append("   (no agents being tracked)")
    # glyph, label, status (8), when (10), verdict (~12)
    label_w = min(max([len(a["label"]) for a in agents] + [20]), max(20, width - 39))
    labels = fit_labels([a["label"] for a in agents], label_w)
    text_w = width - 14
    for a, label in zip(agents, labels, strict=True):
        ev = a.get("last_eval")
        verdict = style.verdict(ev["verdict"]) if ev else style.dim("· not judged")
        status = _display_status(a)
        glyph = STATUS_GLYPH.get(status, "?")
        when = "" if status == "active" else f"{fmt_age(a['idle_seconds'])} ago"
        out.append(f"   {glyph} {label:<{label_w}}  {status:<8} {when:<8} {verdict}")
        if verbose:
            out.extend(wrap("goal", a["goal"], width, max_lines=6))
        else:
            out.append(f"       {'goal':<7}{shorten(a['goal'], text_w)}")
        if a.get("latest"):
            # A later instruction can change the job; show it next to the goal
            # so an "on task" verdict that follows it doesn't look wrong.
            if verbose:
                out.extend(wrap("latest", a["latest"], width, max_lines=3))
            else:
                out.append(f"       {'latest':<7}{shorten(a['latest'], text_w)}")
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
    label_w = min(max([len(r.get("label", "")) for r in rows] + [12]), max(12, width - 46))
    labels = fit_labels([r.get("label", "") for r in rows], label_w)
    out = [style.bold(plural(len(rows), "nudge")) + style.dim("  (newest last)"), ""]
    for r, label in zip(rows, labels, strict=True):
        where = "sent to tmux" if r.get("delivered") else "recorded"
        if r.get("repeat"):
            where += f" (repeat #{r['repeat'] + 1})"
        out.append(
            f"   {fmt_age(now - r.get('at', now)):<4} ago  {label:<{label_w}}  "
            f"{style.verdict(r.get('verdict', ''), 11)} {style.dim(where)}"
        )
        if verbose:
            out.extend(wrap("nudge", r.get("nudge", ""), width))
            out.extend(wrap("why", r.get("reasoning", ""), width))
            out.extend(wrap("detail", r.get("detail", ""), width))
        else:
            out.append(f"       {'nudge':<7}{shorten(r.get('nudge', ''), width - 14)}")
    return "\n".join(out)
