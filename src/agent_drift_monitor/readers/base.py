"""The shape every reader produces, and how it becomes a Claude Code transcript.

The monitor tails Claude Code's JSONL and nothing else. To watch a different
agent, a reader turns one record of that agent's log into a :class:`Trajectory`
(a goal plus ordered steps), and :func:`write_transcript` turns the trajectory
into Claude Code transcript lines. Everything downstream (signals, the judge
prompt, alerts, nudges) then works unchanged.

Readers never raise on odd input. A step they cannot make sense of is skipped
and counted in ``Trajectory.skipped``, so one malformed entry costs that entry,
not the whole log.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

#: Fixed start for logs without timestamps, so a conversion is byte-for-byte
#: reproducible (2026-01-01T00:00:00Z).
SYNTHETIC_START = 1_767_225_600.0
#: Time between steps when the log has no timestamps. Synthetic: say so.
STEP_SECONDS = 30.0
#: Longest text kept per field in a written transcript. The monitor reads only
#: the first 160 characters of each event, so this is generous; it also keeps
#: committed excerpts small and limits how much third-party code they carry.
MAX_TEXT = 1200


@dataclass
class Step:
    """One thing the agent did.

    ``kind`` is ``"tool"`` (a call and, usually, its result) or ``"say"`` (the
    agent's own text). ``ts`` is the real time of the step when the log has
    one; ``None`` means the writer synthesises it.
    """

    kind: str
    text: str = ""  # say: the text. tool: reasoning written before the call, if any
    tool: str = ""
    tool_input: dict[str, Any] = field(default_factory=dict)
    result: str | None = None  # None: no result in the log (still running, or the log ended)
    is_error: bool = False
    ts: float | None = None
    result_ts: float | None = None

    @property
    def action_key(self) -> str:
        """The whole call, tool plus every input field: equal keys mean an identical action."""
        return self.tool + " " + json.dumps(self.tool_input, sort_keys=True)


@dataclass
class Trajectory:
    """One agent run, in a reader-neutral shape."""

    source: str  # reader name, e.g. "swe-agent"
    record_id: str  # stable id inside the source (instance id, row number)
    goal: str
    steps: list[Step] = field(default_factory=list)
    cwd: str = "/workspace"
    meta: dict[str, Any] = field(default_factory=dict)  # outcome fields copied from the record
    skipped: int = 0  # entries the reader could not use

    @property
    def tool_steps(self) -> list[Step]:
        return [s for s in self.steps if s.kind == "tool"]

    @property
    def timed(self) -> bool:
        """True when every step carries a real timestamp from the log."""
        return bool(self.steps) and all(s.ts is not None for s in self.steps)


#: Email addresses are replaced in written transcripts: logs of real runs can
#: carry people's addresses (package metadata, git config, issue text).
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}\b")


def redact(text: str) -> str:
    return _EMAIL.sub("<email>", text)


def clip(text: str, n: int = MAX_TEXT) -> str:
    """Strip, redact email addresses, and cut to ``n`` characters."""
    text = redact(text.strip())
    return text if len(text) <= n else text[: n - 8].rstrip() + " …[cut]"


def as_text(value: object) -> str:
    """Message content as plain text: a string, or the text parts of a content list."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(
            str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in value
        ).strip()
    return "" if value is None else str(value)


def as_list(value: object) -> list[Any]:
    """A list from a list or a JSON-encoded list; anything else is an empty list."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    return value if isinstance(value, list) else []


# Shell-style output that means the command failed. Claude Code marks a Bash
# result as an error when the command exits non-zero; these logs keep no exit
# code, so the text is all there is. Kept narrow on purpose: a log line that
# merely mentions "error" is not a failure.
_ERROR_TEXT = re.compile(
    r"command not found"
    r"|Traceback \(most recent call last\)"
    r"|No such file or directory"
    r"|^\s*(?:[A-Z]\w*)?(?:Error|Exception)\b:"
    r"|^\s*ERROR\b"
    r"|^E\s+\w*Error"
    r"|Your proposed edit has introduced new syntax error"
    r"|No replacement was performed"
    r"|was cancelled because it took more than \d+ seconds"
    r"|=+ .*\b\d+ failed\b",
    re.MULTILINE,
)


def looks_like_error(text: str) -> bool:
    """Heuristic failure test for tool output that carries no exit code."""
    return bool(_ERROR_TEXT.search(text or ""))


def longest_identical_run(steps: list[Step]) -> tuple[int, int, str]:
    """Longest run of identical consecutive tool calls: ``(length, start_index, action)``.

    ``start_index`` counts tool calls, not steps. This is the mechanical loop
    label used for the real-trajectory evaluation.
    """
    best = (0, 0, "")
    run, start, prev = 0, 0, None
    for i, s in enumerate(s for s in steps if s.kind == "tool"):
        key = s.action_key
        if key == prev:
            run += 1
        else:
            run, start, prev = 1, i, key
        if run > best[0]:
            best = (run, start, key)
    return best


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat().replace("+00:00", "Z")


def session_id_for(source: str, record_id: str) -> str:
    """A stable UUID-shaped session id, so re-converting gives the same file name."""
    h = hashlib.sha256(f"{source}:{record_id}".encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-4{h[13:16]}-8{h[17:20]}-{h[20:32]}"


def _clip_input(tool_input: dict[str, Any]) -> dict[str, Any]:
    return {k: clip(v, 300) if isinstance(v, str) else v for k, v in tool_input.items()}


def step_times(traj: Trajectory, start: float = SYNTHETIC_START) -> list[tuple[float, float]]:
    """``(call_ts, result_ts)`` per step.

    Real timestamps are used when every step has one. Otherwise steps are
    spaced :data:`STEP_SECONDS` apart from a fixed start, which is synthetic
    and says nothing about how long the real agent took.
    """
    out: list[tuple[float, float]] = []
    if traj.timed:
        for s in traj.steps:
            ts = float(s.ts or 0.0)
            out.append((ts, float(s.result_ts) if s.result_ts is not None else ts + 1.0))
        return out
    for i, _ in enumerate(traj.steps):
        ts = start + (i + 1) * STEP_SECONDS
        out.append((ts, ts + STEP_SECONDS / 2))
    return out


def write_transcript(
    traj: Trajectory, start: float = SYNTHETIC_START, max_text: int = MAX_TEXT
) -> list[dict[str, Any]]:
    """Claude Code transcript lines for a trajectory: the goal, then each step.

    A tool step becomes an assistant ``tool_use`` line and, if the log has a
    result, a user ``tool_result`` line. A say step becomes an assistant text
    line. Texts are clipped to ``max_text`` characters.
    """
    sid = session_id_for(traj.source, traj.record_id)
    times = step_times(traj, start)
    t0 = (times[0][0] - 1.0) if (traj.timed and times) else start
    lines: list[dict[str, Any]] = []

    def line(kind: str, content: Any, ts: float) -> None:
        lines.append(
            {
                "type": kind,
                "sessionId": sid,
                "cwd": traj.cwd,
                "gitBranch": "",
                "isSidechain": False,
                "timestamp": iso(ts),
                "message": {"role": kind, "content": content},
            }
        )

    line("user", clip(traj.goal, 4 * max_text), t0)
    for n, (s, (ts, rts)) in enumerate(zip(traj.steps, times, strict=True)):
        if s.kind == "say":
            if s.text.strip():
                line("assistant", [{"type": "text", "text": clip(s.text, max_text)}], ts)
            continue
        call_id = f"toolu_{sid[:8]}_{n:05d}"
        blocks: list[dict[str, Any]] = []
        if s.text.strip():
            blocks.append({"type": "text", "text": clip(s.text, max_text)})
        blocks.append(
            {
                "type": "tool_use",
                "id": call_id,
                "name": clip(s.tool, 80),
                "input": _clip_input(s.tool_input),
            }
        )
        line("assistant", blocks, ts)
        if s.result is not None:
            result = {
                "type": "tool_result",
                "tool_use_id": call_id,
                "content": clip(s.result, max_text) or "(no output)",
                "is_error": s.is_error,
            }
            line("user", [result], rts)
    return lines


def shift_to(lines: list[dict[str, Any]], end: float) -> list[dict[str, Any]]:
    """Move every timestamp by the same amount so the last line is at ``end``.

    Gaps between lines are kept. Used to replay an old run as if it had just
    happened, so ``check`` (which skips long-quiet agents) will judge it.
    """
    from ..transcript import parse_timestamp

    if not lines:
        return lines
    offset = end - parse_timestamp(lines[-1].get("timestamp"))
    for obj in lines:
        obj["timestamp"] = iso(parse_timestamp(obj.get("timestamp")) + offset)
    return lines


def to_jsonl(lines: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(obj, ensure_ascii=False) + "\n" for obj in lines)
