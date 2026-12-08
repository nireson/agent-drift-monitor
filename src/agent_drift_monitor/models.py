"""Core data structures.

Everything the monitor knows comes from one durable signal: the append-only
JSONL transcript Claude Code writes for every session, under
``~/.claude/projects/<encoded-cwd>/<session-id>.jsonl``. An :class:`Agent` is a
distilled, rolling view of one of those files.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class Status(StrEnum):
    """Coarse lifecycle state, computed cheaply from timestamps alone."""

    STARTING = "starting"  # transcript exists but has no timestamped events yet
    ACTIVE = "active"  # produced activity recently
    STALLED = "stalled"  # quiet for a while in the middle of work
    IDLE = "idle"  # quiet, but its last move was a message to the user
    FINISHED = "finished"  # a sub-agent that handed back its result


class Verdict(StrEnum):
    """The judge's call on whether an agent is doing its job."""

    ON_TASK = "on_task"
    DRIFTING = "drifting"  # working, but on something other than the goal
    LOOPING = "looping"  # repeating the same failing action
    STUCK = "stuck"  # blocked, no path forward
    DONE = "done"
    UNCLEAR = "unclear"  # not enough evidence to decide


#: Verdicts worth interrupting a human (or the agent) for.
ACTIONABLE = frozenset({Verdict.DRIFTING, Verdict.LOOPING, Verdict.STUCK})


@dataclass(frozen=True)
class Event:
    """One meaningful thing pulled out of a transcript line."""

    ts: float  # epoch seconds
    kind: str  # user | text | thinking | tool_use | tool_result
    summary: str = ""
    tool: str | None = None
    is_error: bool = False


@dataclass
class Evaluation:
    """A verdict from the judge."""

    verdict: Verdict
    confidence: float
    reasoning: str
    nudge: str | None = None
    at: float = field(default_factory=time.time)
    # Token usage when the backend reports it (OpenAI-compatible and API judges).
    tokens_in: int | None = None
    tokens_out: int | None = None

    @property
    def actionable(self) -> bool:
        return self.verdict in ACTIONABLE

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        return d


@dataclass
class Agent:
    """A single tracked agent session."""

    session_id: str
    transcript: Path
    cwd: str = ""
    git_branch: str = ""
    goal_prompt: str = ""  # the opening user prompt, which states the goal
    is_subagent: bool = False
    is_judge: bool = False  # one of our own judge calls; never supervised
    role: str = ""  # sub-agent name or description from its .meta.json, if any
    parent_id: str = ""  # the session that spawned this sub-agent
    finished: bool = False  # .meta.json says the sub-agent finished
    followups: list[str] = field(default_factory=list)  # later user prompts, newest last
    followup_count: int = 0  # all later user prompts seen, including ones dropped from followups
    project_hint: str = ""  # encoded project folder name, used when cwd is missing
    goal_wrapped: bool = False  # goal came from a harness wrapper; a later task may refine it

    # live tracking state
    offset: int = 0  # bytes of the transcript consumed so far
    last_activity: float = 0.0
    status: Status = Status.STARTING
    recent: list[Event] = field(default_factory=list)
    last_eval: Evaluation | None = None
    eval_signature: str = ""  # hash of the activity last judged
    actionable_streak: int = 0  # consecutive actionable verdicts (for confirm_passes)
    flagged: bool = False  # we alerted or nudged, and it has not recovered yet
    nudge_delivered: bool = False  # a nudge was actually typed into its session

    @property
    def goal(self) -> str:
        return self.goal_prompt or "(unknown goal)"

    @property
    def project(self) -> str:
        """The project folder name: from cwd, else the last part of the encoded folder."""
        if self.cwd:
            return Path(self.cwd).name
        hint = self.project_hint.strip("-")
        return hint.rsplit("-", 1)[-1] if hint else "?"

    @property
    def judgeable_goal(self) -> bool:
        """False when no prompt was found, so there's nothing to judge against."""
        return bool(self.goal_prompt)

    @property
    def label(self) -> str:
        project = self.project
        sid = self.session_id.removeprefix("agent-")[:8]
        if self.role:
            return f"{project} › {self.role}:{sid}"
        return f"{project}:{sid}"

    @property
    def readable(self) -> bool:
        """True once we have parsed anything useful out of the transcript."""
        return bool(self.recent or self.goal_prompt or self.last_activity)

    @property
    def tool_calls(self) -> int:
        return sum(1 for e in self.recent if e.kind == "tool_use")

    def idle_seconds(self, now: float | None = None) -> float:
        if not self.last_activity:
            return 0.0
        return max(0.0, (now or time.time()) - self.last_activity)

    def to_dict(self, now: float | None = None) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "label": self.label,
            "cwd": self.cwd,
            "git_branch": self.git_branch,
            "kind": "subagent" if self.is_subagent else "session",
            "role": self.role,
            "parent_id": self.parent_id,
            "goal": self.goal,
            "latest": self.followups[-1] if self.followups else "",
            "status": self.status.value,
            "last_activity": self.last_activity,
            "idle_seconds": round(self.idle_seconds(now), 1),
            "recent": [asdict(e) for e in self.recent[-8:]],
            "last_eval": self.last_eval.to_dict() if self.last_eval else None,
            "flagged": self.flagged,
        }
