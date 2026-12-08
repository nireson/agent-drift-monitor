"""Discover agent sessions and keep their state current.

Each :meth:`Monitor.poll`:

1. scans ``<claude_home>/projects/`` for transcripts (a new file is a new agent):
   sessions live at ``<project>/<session>.jsonl`` and sub-agents, including
   workflow agents, under ``<project>/<session>/subagents/**/agent-*.jsonl``,
2. tails each transcript from its saved byte offset,
3. reads a sub-agent's ``agent-*.meta.json`` (role, and whether it finished),
4. recomputes each agent's coarse :class:`Status`,
5. forgets agents that have been silent past the forget window.

No LLM calls happen here. Discovery is cheap and runs often; judging is
expensive and runs on its own, slower cadence in the engine.
"""

from __future__ import annotations

import json
import logging
import stat
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from . import transcript
from .config import Config
from .judges.prompt import SELF_EVAL_MARKER
from .models import Agent, Event, Status

log = logging.getLogger(__name__)

#: A transcript bigger than this is read from its tail on first sight, after a
#: skim of its head for the goal. Only the last ``recent_window`` events are
#: kept anyway, so parsing hundreds of MB of history would be wasted work.
BIG_FILE = 8 * 1024 * 1024
TAIL_BYTES = 2 * 1024 * 1024
HEAD_BYTES = 1024 * 1024

#: Later user prompts kept for the judge, and how much of each.
MAX_FOLLOWUPS = 3
FOLLOWUP_CHARS = 400

#: Tool calls that end a sub-agent's run: it returned its result to the caller.
TERMINAL_TOOLS = frozenset({"StructuredOutput", "SubagentHandback"})


class Monitor:
    def __init__(self, config: Config, clock: Callable[[], float] = time.time) -> None:
        self.cfg = config
        self.clock = clock
        self.agents: dict[str, Agent] = {}
        self._meta_mtime: dict[str, float] = {}
        self.read_errors: dict[str, str] = {}  # transcripts skipped in the last poll

    def _transcripts(self) -> Iterator[Path]:
        yield from find_transcripts(self.cfg.projects_dir)

    def poll(self) -> dict[str, list[Event]]:
        """Run one scan. Returns ``{session_id: new_events}`` for agents that changed.

        A transcript that can't be read (permissions, a directory named
        ``*.jsonl``, an I/O error) is skipped and counted in :attr:`read_errors`;
        it never stops the scan for every other agent.
        """
        changes: dict[str, list[Event]] = {}
        self.read_errors = {}
        horizon = self.clock() - self.cfg.forget_seconds
        for path in self._transcripts():
            try:
                new_events = self._poll_one(path, horizon)
            except Exception as exc:  # one bad file must not stop the scan
                self.read_errors[str(path)] = f"{type(exc).__name__}: {exc}"
                log.warning("skipped %s: %s", path, exc)
                continue
            if new_events:
                changes[path.stem] = new_events

        now = self.clock()
        self._reclassify(now)
        self._forget_stale(now)
        return changes

    def _poll_one(self, path: Path, horizon: float) -> list[Event]:
        try:
            st = path.stat()
        except OSError:
            return []
        if not stat.S_ISREG(st.st_mode):
            return []
        size = st.st_size
        sid = path.stem
        agent = self.agents.get(sid)
        if agent is None and st.st_mtime < horizon:
            return []  # untouched for longer than the forget window: don't parse it
        if agent is None:
            agent = Agent(session_id=sid, transcript=path)
            agent.is_subagent = "subagents" in path.parts
            if agent.is_subagent:
                agent.parent_id = path.parts[path.parts.index("subagents") - 1]
            project = _project_dir(path, self.cfg.projects_dir)
            agent.project_hint = project
            if size > BIG_FILE:
                self._skim_head(agent, path)
                agent.offset = transcript.line_start_after(path, size - TAIL_BYTES)
            self.agents[sid] = agent
        elif size < agent.offset:
            agent.offset = 0  # truncated or replaced: start over
        if agent.is_subagent:
            self._read_meta(agent, path)
        if size == agent.offset:
            return []

        new_events: list[Event] = []
        keep = self.cfg.recent_window
        for end, line in transcript.iter_new(path, agent.offset):
            agent.offset = end
            if line.raw is not None:
                self._apply_meta(agent, line.raw)
            if line.events:
                new_events.extend(line.events)
                if len(new_events) > 4 * keep:
                    new_events = new_events[-keep:]  # a long backlog: keep memory flat
        for ev in new_events:
            agent.last_activity = max(agent.last_activity, ev.ts)
        if new_events:
            agent.recent = (agent.recent + new_events)[-keep:]
        return new_events

    def _skim_head(self, agent: Agent, path: Path) -> None:
        """Read the start of a big transcript for its goal and cwd only."""
        for _, line in transcript.iter_new(path, 0, limit=HEAD_BYTES):
            if line.raw is not None:
                self._apply_meta(agent, line.raw)
            if agent.goal_prompt and agent.cwd and not agent.goal_wrapped:
                return

    @staticmethod
    def _apply_meta(agent: Agent, obj: dict[str, Any]) -> None:
        if not agent.cwd and isinstance(obj.get("cwd"), str):
            agent.cwd = obj["cwd"]
        if isinstance(obj.get("gitBranch"), str) and obj["gitBranch"]:
            agent.git_branch = obj["gitBranch"]
        if obj.get("isSidechain"):
            agent.is_subagent = True  # a spawned sub-agent's own transcript
        text, kind = transcript.prompt_parts(obj)
        if not text:
            return
        if agent.goal_prompt and not agent.goal_wrapped:
            # A later message from the user can change the job ("leave that,
            # do this first"). The judge sees these next to the goal.
            if text != agent.goal_prompt:
                clipped = transcript.clip_goal(text, FOLLOWUP_CHARS)
                agent.followups = [*agent.followups, clipped][-MAX_FOLLOWUPS:]
                agent.followup_count += 1
            return
        if not agent.goal_prompt:
            # A sub-agent's transcript opens with the task it was handed, so the
            # first prompt works as the goal for sessions and sub-agents alike.
            agent.goal_prompt = text
            agent.goal_wrapped = kind == "request"
            if SELF_EVAL_MARKER in text:
                agent.is_judge = True
        elif kind == "task":
            # Workflow sub-agents get the relayed human request first and their
            # concrete assignment second. The assignment is the better goal.
            agent.goal_prompt = text
            agent.goal_wrapped = False
        else:
            agent.goal_wrapped = False  # an ordinary follow-up; keep the first goal
            agent.followups = [*agent.followups, transcript.clip_goal(text, FOLLOWUP_CHARS)][
                -MAX_FOLLOWUPS:
            ]
            agent.followup_count += 1

    def _read_meta(self, agent: Agent, path: Path) -> None:
        """Pick up role and ``finished`` from ``agent-<id>.meta.json``, when present.

        Re-read only when the file changes. Unknown or malformed files are ignored.
        """
        meta = path.with_name(path.stem + ".meta.json")
        try:
            mtime = meta.stat().st_mtime
        except OSError:
            return
        if self._meta_mtime.get(agent.session_id) == mtime:
            return
        self._meta_mtime[agent.session_id] = mtime
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        agent.finished = data.get("finished") is True
        role = data.get("name") or data.get("description") or ""
        if not role and data.get("agentType") not in (None, "general-purpose"):
            role = data.get("agentType", "")
        if isinstance(role, str) and role.strip():
            agent.role = transcript.truncate(role, 40)

    def _reclassify(self, now: float) -> None:
        for agent in self.agents.values():
            if not agent.last_activity:
                agent.status = Status.STARTING
            elif agent.finished or handed_back(agent.recent):
                agent.status = Status.FINISHED
            elif now - agent.last_activity < self.cfg.stall_seconds:
                agent.status = Status.ACTIVE
            elif agent.recent and agent.recent[-1].kind == "text":
                agent.status = Status.IDLE  # ended its turn talking to the user
            else:
                agent.status = Status.STALLED  # went quiet mid-work

    def _forget_stale(self, now: float) -> None:
        stale = [
            sid
            for sid, a in self.agents.items()
            if a.last_activity and now - a.last_activity > self.cfg.forget_seconds
        ]
        for sid in stale:
            del self.agents[sid]
            self._meta_mtime.pop(sid, None)

    def unreadable(self) -> int:
        """Transcripts that yielded no events and no goal (empty, partial or not ours)."""
        return sum(1 for a in self.agents.values() if not a.readable)

    def watched_agents(self) -> list[Agent]:
        """Agents in scope, most recently active first.

        Excludes our own judge calls and transcripts we could not read anything
        from, so junk files don't show up as agents.
        """
        agents = [
            a
            for a in self.agents.values()
            if a.readable and not a.is_judge and self.cfg.should_watch(a.cwd)
        ]
        return sorted(agents, key=lambda a: a.last_activity, reverse=True)


def handed_back(events: list[Event]) -> bool:
    """True if the newest tool call is a terminal one that did not fail.

    A workflow sub-agent ends by calling ``StructuredOutput`` (or
    ``SubagentHandback``), and its transcript then stops on that call's result.
    Without this, every finished sub-agent would look stalled mid-task.
    """
    for i in range(len(events) - 1, -1, -1):
        ev = events[i]
        if ev.kind == "tool_use":
            if ev.tool not in TERMINAL_TOOLS:
                return False
            return not any(e.kind == "tool_result" and e.is_error for e in events[i + 1 :])
    return False


#: Files under projects/ that are not agent transcripts.
NOT_TRANSCRIPTS = frozenset({"journal.jsonl"})


def find_transcripts(projects_dir: Path) -> list[Path]:
    """Every agent transcript under ``projects_dir``, sessions and sub-agents alike."""
    if not projects_dir.is_dir():
        return []
    return sorted(
        p for p in projects_dir.rglob("*.jsonl") if p.name not in NOT_TRANSCRIPTS and p.is_file()
    )


def _project_dir(path: Path, projects_dir: Path) -> str:
    """The encoded project folder a transcript lives in, e.g. ``-home-dev-app``."""
    try:
        return path.relative_to(projects_dir).parts[0]
    except (ValueError, IndexError):
        return ""
