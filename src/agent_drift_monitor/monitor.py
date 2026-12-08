"""Discover agent sessions and keep their state current.

Each :meth:`Monitor.poll`:

1. scans ``<claude_home>/projects/`` for transcripts (a new file is a new agent):
   sessions live at ``<project>/<session>.jsonl`` and sub-agents, including
   workflow agents, under ``<project>/<session>/subagents/**/agent-*.jsonl``,
2. tails each transcript from its saved byte offset,
3. recomputes each agent's coarse :class:`Status`,
4. forgets agents that have been silent past the forget window.

No LLM calls happen here. Discovery is cheap and runs often; judging is
expensive and runs on its own, slower cadence in the engine.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from . import transcript
from .config import Config
from .judges.prompt import SELF_EVAL_MARKER
from .models import Agent, Event, Status


class Monitor:
    def __init__(self, config: Config, clock: Callable[[], float] = time.time) -> None:
        self.cfg = config
        self.clock = clock
        self.agents: dict[str, Agent] = {}

    def _transcripts(self) -> Iterator[Path]:
        yield from find_transcripts(self.cfg.projects_dir)

    def poll(self) -> dict[str, list[Event]]:
        """Run one scan. Returns ``{session_id: new_events}`` for agents that changed."""
        changes: dict[str, list[Event]] = {}
        for path in self._transcripts():
            try:
                size = path.stat().st_size
            except OSError:
                continue
            sid = path.stem
            agent = self.agents.get(sid)
            if agent is None:
                agent = self.agents[sid] = Agent(session_id=sid, transcript=path)
                agent.is_subagent = "subagents" in path.parts
            elif size < agent.offset:
                agent.offset = 0  # truncated or replaced: start over
            if size == agent.offset:
                continue

            agent.offset, lines = transcript.read_new(path, agent.offset)
            new_events: list[Event] = []
            for line in lines:
                if line.raw is not None:
                    self._apply_meta(agent, line.raw)
                new_events.extend(line.events)
            for ev in new_events:
                agent.last_activity = max(agent.last_activity, ev.ts)
            if new_events:
                agent.recent = (agent.recent + new_events)[-self.cfg.recent_window :]
                changes[sid] = new_events

        now = self.clock()
        self._reclassify(now)
        self._forget_stale(now)
        return changes

    @staticmethod
    def _apply_meta(agent: Agent, obj: dict[str, Any]) -> None:
        if not agent.cwd and isinstance(obj.get("cwd"), str):
            agent.cwd = obj["cwd"]
        if isinstance(obj.get("gitBranch"), str) and obj["gitBranch"]:
            agent.git_branch = obj["gitBranch"]
        if obj.get("isSidechain"):
            agent.is_subagent = True  # a spawned sub-agent's own transcript
        if not agent.goal_prompt and (text := transcript.prompt_text(obj)):
            # A sub-agent's transcript opens with the task it was handed, so the
            # first prompt works as the goal for sessions and sub-agents alike.
            agent.goal_prompt = text
            if SELF_EVAL_MARKER in text:
                agent.is_judge = True

    def _reclassify(self, now: float) -> None:
        for agent in self.agents.values():
            if not agent.last_activity:
                agent.status = Status.STARTING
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


#: Files under projects/ that are not agent transcripts.
NOT_TRANSCRIPTS = frozenset({"journal.jsonl"})


def find_transcripts(projects_dir: Path) -> list[Path]:
    """Every agent transcript under ``projects_dir``, sessions and sub-agents alike."""
    if not projects_dir.is_dir():
        return []
    return sorted(p for p in projects_dir.rglob("*.jsonl") if p.name not in NOT_TRANSCRIPTS)
