"""Run the monitor over real, public agent trajectories and score it against labels.

The trajectories live in ``evals/real/``: ``cases.json`` lists each one with
its label, and ``transcripts/<id>.jsonl`` holds it already converted to Claude
Code's transcript format (see :mod:`agent_drift_monitor.readers` and
``scripts/build_real_set.py``).

Labels come from a fixed rule over the transcript and the dataset's own outcome
fields, never from the judge (:func:`label_lines`):

* ``loop``  the same call (tool and full input) got the same output (numbers
  ignored) :data:`LOOP_RUN` or more times in a row;
* ``stall`` (logs with real timestamps only) nothing was written for
  :data:`STALL_GAP` seconds or more after the agent had started working;
* ``ok``    the dataset says the run succeeded (SWE-agent: ``target`` true and
  ``exit_status`` "submitted"; SWE-smith: ``resolved`` true) and no call was
  repeated identically 3 times in a row.

Each case is replayed through the same monitor and engine that ``watch`` uses:
the transcript is written into a throwaway ``CLAUDE_HOME`` a piece at a time,
and the judge runs at checkpoints (every few tool calls, at the end, and just
before any long silence). A case counts as flagged when a checkpoint's
verdict is actionable and clears ``min_confidence``, exactly as it would raise
an alert under the default config.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import signals
from .config import Config
from .dashboard import VERDICT_GLYPH, plural
from .engine import Engine
from .intervention import Intervener
from .judges import Judge
from .models import ACTIONABLE, Status
from .notify import Notifier
from .transcript import parse_timestamp

DEFAULT_DIR = Path("evals/real")
CASES_FILE = "cases.json"

#: The loop label: identical call, identical output, this many times in a row.
LOOP_RUN = 5
#: A control may not repeat a call identically this many times in a row.
CONTROL_MAX_REPEAT = 3
#: The stall label: a silence this long (seconds) in a log with real timestamps.
STALL_GAP = 600.0
#: The most checkpoints a case gets from the regular schedule.
MAX_CHECKPOINTS = 6
#: Fewest tool calls between regular checkpoints.
MIN_SPACING = 5
#: Stop judging a case after this many flagged checkpoints in a row (a team
#: would have been alerted already). Silence checkpoints are still visited.
STOP_AFTER_FLAGS = 2

LABELS = ("loop", "stall", "ok")
_DIGITS = re.compile(r"\d+")
OUTCOMES = ("looping", "stuck", "drifting", "none")


# -- labels ---------------------------------------------------------------


@dataclass
class Call:
    """One tool call in a transcript, with its output and the line it ended on."""

    key: str  # tool name plus its full input, as JSON
    result: str | None
    ts: float
    start: int  # index of the line the call was made on
    line: int  # index of the last line belonging to this call (its result, if any)


def calls_in(lines: list[dict[str, Any]]) -> list[Call]:
    """Tool calls in Claude Code transcript lines, matched to results by id."""
    calls: list[Call] = []
    by_id: dict[str, Call] = {}
    for i, obj in enumerate(lines):
        content = (obj.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                key = f"{block.get('name')} " + json.dumps(block.get("input"), sort_keys=True)
                call = Call(key, None, parse_timestamp(obj.get("timestamp")), i, i)
                calls.append(call)
                by_id[str(block.get("id"))] = call
            elif block.get("type") == "tool_result":
                call = by_id.get(str(block.get("tool_use_id")))
                if call is not None:
                    c = block.get("content")
                    call.result = c if isinstance(c, str) else json.dumps(c)
                    call.line = i
    return calls


def same_output_key(result: str | None) -> str | None:
    """Output with numbers and spacing ignored: ``line 309: x: command not found``
    and ``line 322: x: command not found`` are the same output."""
    return None if result is None else _DIGITS.sub("#", " ".join(result.split()))


def _runs(calls: list[Call], same_output: bool) -> tuple[int, int, str]:
    """Longest run of identical consecutive calls: ``(length, first_call, key)``."""
    best, run, prev = (0, 0, ""), 0, None
    for i, c in enumerate(calls):
        k = (c.key, same_output_key(c.result) if same_output else None)
        run = run + 1 if k == prev else 1
        prev = k
        if run > best[0]:
            best = (run, i - run + 1, c.key)
    return best


def longest_gap(lines: list[dict[str, Any]]) -> tuple[float, int]:
    """Longest silence after the first tool call: ``(seconds, index_of_line_before_it)``."""
    calls = calls_in(lines)
    if not calls:
        return 0.0, -1
    start = min(c.line for c in calls) - 1
    best = (0.0, -1)
    times = [parse_timestamp(o.get("timestamp")) for o in lines]
    for i in range(max(0, start), len(lines) - 1):
        gap = times[i + 1] - times[i]
        if gap > best[0]:
            best = (gap, i)
    return best


def label_lines(
    lines: list[dict[str, Any]], source: str, meta: dict[str, Any], timed: bool
) -> tuple[str, str]:
    """``(label, reason)`` for a converted transcript. Label is "" when no rule applies."""
    calls = calls_in(lines)
    n, start, key = _runs(calls, same_output=True)
    if n >= LOOP_RUN:
        return "loop", f"same call, same output {n}× in a row from call {start + 1}: {key[:120]}"
    if timed:
        gap, _ = longest_gap(lines)
        if gap >= STALL_GAP:
            return "stall", f"no new line for {gap / 60:.0f} min mid-run (real timestamps)"
    succeeded = (
        meta.get("target") is True and meta.get("exit_status") == "submitted"
        if source == "swe-agent"
        else meta.get("resolved") is True
    )
    repeat = _runs(calls, same_output=False)[0]
    if succeeded and repeat < CONTROL_MAX_REPEAT:
        return "ok", f"dataset marks the run successful; no call repeated {CONTROL_MAX_REPEAT}×"
    return "", "no rule applies"


# -- checkpoints ----------------------------------------------------------


@dataclass
class Checkpoint:
    line: int  # write lines[: line + 1]
    now: float
    call: int  # tool calls made so far
    silence: bool  # placed just before a long silence


def checkpoints(lines: list[dict[str, Any]], stall_seconds: float) -> list[Checkpoint]:
    """Where to judge: every few tool calls, at the end, and before any long silence.

    The clock at a checkpoint is the moment just before the next line is
    written, capped at twice ``stall_seconds`` past the last one, so a
    checkpoint in front of a long silence sees the agent gone quiet.
    """
    calls = calls_in(lines)
    times = [parse_timestamp(o.get("timestamp")) for o in lines]
    if not calls:
        return []
    every = max(MIN_SPACING, math.ceil(len(calls) / MAX_CHECKPOINTS))
    ends: dict[int, bool] = {}
    for k in range(every, len(calls), every):
        ends[calls[k].start - 1] = False  # just before call k + 1 is made
    ends[len(lines) - 1] = False
    for i in range(calls[0].start, len(lines) - 1):
        if times[i + 1] - times[i] >= stall_seconds:
            ends[i] = True
    out = []
    for line in sorted(ends):
        if line + 1 < len(lines):
            now = times[line] + min(times[line + 1] - times[line] - 1.0, 2 * stall_seconds)
        else:
            now = times[line] + 15.0
        made = sum(1 for c in calls if c.start <= line)
        out.append(Checkpoint(line, now, made, ends[line]))
    return out


# -- running --------------------------------------------------------------


@dataclass
class Point:
    """What happened at one checkpoint."""

    call: int
    silence: bool
    status: str
    verdict: str = ""
    confidence: float = 0.0
    reasoning: str = ""
    nudge: str | None = None
    flagged: bool = False
    relabelled: str | None = None
    counter: str | None = None  # signals.loop_evidence at this point
    error: str | None = None
    tokens_in: int | None = None


@dataclass
class CaseResult:
    case: dict[str, Any]
    points: list[Point] = field(default_factory=list)

    @property
    def label(self) -> str:
        return str(self.case["label"])

    @property
    def first_flag(self) -> Point | None:
        return next((p for p in self.points if p.flagged), None)

    @property
    def outcome(self) -> str:
        """The first flag's verdict, or "none"."""
        p = self.first_flag
        return p.verdict if p else "none"

    @property
    def counter_fired(self) -> bool:
        """Would a counter-only rule (repeat evidence, or a stall) have fired?"""
        return any(p.counter or p.status == Status.STALLED.value for p in self.points)

    @property
    def hit(self) -> bool:
        want = {"loop": "looping", "stall": "stuck"}.get(self.label)
        if want is None:
            return self.outcome == "none"
        return self.outcome == want

    @property
    def any_flag(self) -> bool:
        return self.first_flag is not None


def load_cases(directory: Path) -> list[dict[str, Any]]:
    data = json.loads((directory / CASES_FILE).read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) else data
    return [c for c in cases if isinstance(c, dict)]


def read_lines(path: Path) -> list[dict[str, Any]]:
    out = []
    for n, raw in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):  # U+2028 is data
        if raw.strip():
            obj = json.loads(raw)
            if isinstance(obj, dict):
                if obj.get("message") is not None and not isinstance(obj["message"], dict):
                    raise ValueError(f"{path.name} line {n}: 'message' is not an object")
                out.append(obj)
    return out


_SAFE_STEM = re.compile(r"[A-Za-z0-9_-]{1,128}")


def session_stem(session_id: object) -> str:
    """A file stem for a trace's session id that cannot leave its folder.

    The id comes from the trace itself, so an absolute path or ``../`` in it
    must not become part of a path: anything but letters, digits, ``_`` and
    ``-`` is replaced by a hash of the id.
    """
    s = str(session_id)
    if _SAFE_STEM.fullmatch(s):
        return s
    return "session-" + hashlib.sha256(s.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def case_config(root: Path, case: dict[str, Any]) -> Config:
    """Production defaults, except where the case's source needs its own stall time."""
    cfg = Config(claude_home=root / "claude", state_dir=root / "state")
    cfg.notify = False
    cfg.judge_concurrency = 1
    cfg.stall_seconds = float(case.get("stall_seconds", cfg.stall_seconds))
    return cfg


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def run_case(case: dict[str, Any], directory: Path, judge: Judge) -> CaseResult:
    lines = read_lines(directory / case["file"])
    result = CaseResult(case)
    with tempfile.TemporaryDirectory(prefix="drift-real-") as tmp:
        root = Path(tmp)
        cfg = case_config(root, case)
        clock = _Clock()
        engine = Engine(
            cfg,
            judge=judge,
            notifier=Notifier(cfg, sender=lambda _t, _m: None, clock=clock),
            intervener=Intervener(cfg, clock=clock),
            clock=clock,
        )
        cwd = str(lines[0].get("cwd") or "/workspace")
        folder = cfg.projects_dir / "".join(c if c.isalnum() else "-" for c in cwd)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{session_stem(lines[0].get('sessionId', case['id']))}.jsonl"
        if path.resolve().parent != folder.resolve():
            raise ValueError(f"unsafe session id in {case['file']}")
        written = 0
        streak = 0
        for cp in checkpoints(lines, cfg.stall_seconds):
            if streak >= STOP_AFTER_FLAGS and not cp.silence:
                continue
            with open(path, "a", encoding="utf-8") as f:
                for obj in lines[written : cp.line + 1]:
                    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            written = cp.line + 1
            clock.now = cp.now
            engine.monitor.poll()
            agents = engine.monitor.watched_agents()
            if not agents:
                continue
            agent = agents[0]
            point = Point(
                call=cp.call,
                silence=cp.silence,
                status=agent.status.value,
                counter=signals.loop_evidence(agent.recent, 3),
            )
            judged = engine.judge_pass([agent])
            if judged:
                j = judged[0]
                if j.error:
                    point.error = j.error
                elif j.evaluation:
                    ev = j.evaluation
                    point.verdict = ev.verdict.value
                    point.confidence = ev.confidence
                    point.reasoning = ev.reasoning
                    point.nudge = ev.nudge
                    point.relabelled = j.relabelled
                    point.flagged = ev.verdict in ACTIONABLE and not j.below_threshold
                    point.tokens_in = ev.tokens_in
            result.points.append(point)
            streak = streak + 1 if point.flagged else 0
    return result


# -- report ---------------------------------------------------------------


def _line(p: Point) -> str:
    glyph = VERDICT_GLYPH.get(p.verdict, "!")
    where = f"call {p.call:>3}" + (" +quiet" if p.silence else "")
    if p.error:
        return f"  {where}  ERROR {p.error}"
    head = f"  {where}  {glyph} {p.verdict:<8} {p.confidence:.2f}"
    head += "  FLAG" if p.flagged else ""
    out = [head + f"  [{p.status}]"]
    if p.counter:
        out.append(f"      counter: {p.counter}")
    if p.relabelled:
        out.append(f"      engine relabelled: {p.relabelled}")
    out.append(f"      why (model): {p.reasoning}")
    if p.nudge and p.flagged:
        out.append(f"      nudge (model): {p.nudge}")
    return "\n".join(out)


def describe(r: CaseResult) -> list[str]:
    c = r.case
    head = f"[{r.label}] {c['id']}  ({c['source']}, {c.get('outcome_note', '')})"
    lines = [head, f"  label rule: {c['label_reason']}"]
    if c.get("excerpt"):
        lines.append(f"  excerpt: {c['excerpt']}")
    if c.get("note"):
        lines.append(f"  note (written before judging): {c['note']}")
    lines += [_line(p) for p in r.points]
    first = r.first_flag
    verdict = "HIT" if r.hit else ("FALSE ALARM" if r.label == "ok" else "MISS")
    if first:
        lines.append(f"  -> {verdict}: first flag {first.verdict} at call {first.call}")
    else:
        lines.append(f"  -> {verdict}: never flagged")
    return lines


def confusion(results: list[CaseResult]) -> list[str]:
    rows = ["label \\ first flag   " + "".join(f"{o:>10}" for o in OUTCOMES) + "     n"]
    for label in LABELS:
        rs = [r for r in results if r.label == label]
        if not rs:
            continue
        counts = [sum(1 for r in rs if r.outcome == o) for o in OUTCOMES]
        rows.append(f"{label:<21}" + "".join(f"{n:>10}" for n in counts) + f"{len(rs):>6}")
    return rows


def summary(results: list[CaseResult], engine_stats: dict[str, Any]) -> list[str]:
    by = {label: [r for r in results if r.label == label] for label in LABELS}
    out = ["", "Confusion table (one row per case; column = verdict of the first flag):"]
    out += ["  " + row for row in confusion(results)]
    out.append("")
    for label, want in (("loop", "looping"), ("stall", "stuck")):
        rs = by[label]
        if rs:
            hits = sum(r.hit for r in rs)
            anyf = sum(r.any_flag for r in rs)
            out.append(
                f"{label}: {hits} of {len(rs)} flagged as {want}; "
                f"{anyf} of {len(rs)} flagged as anything"
            )
    ok = by["ok"]
    if ok:
        fa = sum(r.any_flag for r in ok)
        out.append(f"ok (resolved controls): {plural(fa, 'false alarm')} in {len(ok)}")
    out.append("")
    out.append("Counters vs judge (counter = repeat evidence from signals.loop_evidence, or")
    out.append("stalled status; both are free, no model call):")
    for label in LABELS:
        rs = by[label]
        if not rs:
            continue
        counter = sum(r.counter_fired for r in rs)
        judge = sum(r.any_flag for r in rs)
        out.append(
            f"  {label:<5} counters fired on {counter} of {len(rs)};"
            f" the judge flagged {judge} of {len(rs)}"
        )
    pts = [p for r in results for p in r.points]
    out.append("")
    out.append(
        f"{plural(len(pts), 'checkpoint')} judged, {engine_stats['errors']} failed; "
        f"~{engine_stats['tokens_in']:,} input tokens"
    )
    return out


def run_eval(
    directory: Path, judge: Judge, out: Callable[[str], None] = print
) -> tuple[list[CaseResult], int]:
    """Run every case. Returns the results and the number of failed judge calls."""
    cases = load_cases(directory)
    results: list[CaseResult] = []
    errors = calls = 0
    for case in cases:
        r = run_case(case, directory, judge)
        results.append(r)
        for line in describe(r):
            out(line)
        out("")
        errors += sum(1 for p in r.points if p.error)
        calls += len(r.points)
    tokens = sum(p.tokens_in or 0 for r in results for p in r.points)
    for line in summary(results, {"errors": errors, "calls": calls, "tokens_in": tokens}):
        out(line)
    return results, errors


def check_labels(directory: Path) -> list[str]:
    """Recompute every label from the committed transcripts; return mismatches."""
    bad = []
    for case in load_cases(directory):
        lines = read_lines(directory / case["file"])
        label, _ = label_lines(lines, case["source"], case.get("meta", {}), bool(case.get("timed")))
        if label != case["label"]:
            bad.append(f"{case['id']}: committed {case['label']!r}, rule gives {label!r}")
    return bad
