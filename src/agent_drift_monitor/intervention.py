"""Act on a misbehaving agent.

Typing into someone's live coding agent is consequential, so this layer is
conservative by design:

* Every nudge is appended to ``interventions.jsonl`` first. The default
  ``record`` mode does only that and never touches a running session.
* ``tmux`` mode is opt-in. It types the nudge into the agent's pane only when
  exactly one pane matches the agent's working directory, and by default it
  does not press Enter, so a human reviews and submits.
* A per-agent cooldown stops repeated nudges to an agent that stays stuck.

All shelling out goes through an injectable runner so this is testable
without tmux.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import Config
from .models import Agent, Evaluation

NUDGE_PREFIX = "[drift-monitor] "

#: argv -> (returncode, stdout)
Runner = Callable[[Sequence[str]], tuple[int, str]]


def _runner(argv: Sequence[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(list(argv), capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return 127, ""
    return proc.returncode, proc.stdout


@dataclass
class Intervention:
    at: float
    session_id: str
    label: str
    cwd: str
    verdict: str
    reasoning: str
    nudge: str
    channel: str  # record | tmux
    delivered: bool = False
    detail: str = ""
    repeat: int = 0  # earlier nudges to this agent since the supervisor started

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Intervener:
    """Default backend: record the nudge, deliver nothing."""

    channel = "record"

    def __init__(
        self,
        config: Config,
        runner: Runner = _runner,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.cfg = config
        self.runner = runner
        self.clock = clock
        self._last: dict[str, float] = {}
        self._sent: dict[str, int] = {}

    def intervene(self, agent: Agent, ev: Evaluation) -> Intervention | None:
        """Record (and maybe deliver) a nudge. None if there is no nudge or we're in cooldown."""
        nudge = (ev.nudge or "").strip()
        if not nudge:
            return None
        now = self.clock()
        last = self._last.get(agent.session_id)
        if last is not None and now - last < self.cfg.intervene_cooldown:
            return None
        self._last[agent.session_id] = now

        record = Intervention(
            at=now,
            session_id=agent.session_id,
            label=agent.label,
            cwd=agent.cwd,
            verdict=ev.verdict.value,
            reasoning=ev.reasoning,
            nudge=nudge,
            channel=self.channel,
            repeat=self._sent.get(agent.session_id, 0),
        )
        self._sent[agent.session_id] = record.repeat + 1
        try:
            self._deliver(agent, record)
        except Exception as exc:  # delivery must never take the daemon down
            record.detail = f"delivery error: {exc}"
        self._record(record)
        return record

    def _deliver(self, agent: Agent, record: Intervention) -> None:
        record.detail = "recorded only (intervene = record)"

    def _record(self, record: Intervention) -> None:
        self.cfg.interventions_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cfg.interventions_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict()) + "\n")


class TmuxIntervener(Intervener):
    """Type the nudge into the agent's tmux pane with ``send-keys``."""

    channel = "tmux"
    _CLAUDE_COMMANDS = ("claude", "node")

    def _panes(self) -> list[dict[str, str]]:
        fmt = "#{pane_id}\t#{pane_current_path}\t#{pane_current_command}"
        rc, out = self.runner(["tmux", "list-panes", "-a", "-F", fmt])
        if rc != 0:
            return []
        panes = []
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                panes.append({"id": parts[0], "path": parts[1], "cmd": parts[2]})
        return panes

    def resolve_pane(self, agent: Agent) -> tuple[str | None, str]:
        """Return ``(pane_id, detail)``; pane_id is None unless exactly one pane matches."""
        if not agent.cwd:
            return None, "agent cwd unknown"
        panes = self._panes()
        if not panes:
            return None, "tmux not running or no panes"
        # tmux reports resolved paths (e.g. /tmp -> /private/tmp on macOS) while
        # the transcript may record the symlinked form, so compare realpaths.
        target = os.path.realpath(agent.cwd)
        in_cwd = [p for p in panes if os.path.realpath(p["path"]) == target]
        if not in_cwd:
            return None, "no pane in the agent's cwd"
        claude_like = [
            p for p in in_cwd if any(c in p["cmd"].lower() for c in self._CLAUDE_COMMANDS)
        ]
        candidates = claude_like or in_cwd
        if len(candidates) != 1:
            return None, f"ambiguous: {len(candidates)} candidate panes"
        return candidates[0]["id"], candidates[0]["cmd"]

    def _deliver(self, agent: Agent, record: Intervention) -> None:
        pane, why = self.resolve_pane(agent)
        if pane is None:
            record.detail = f"not delivered: {why}"
            return
        # -l sends literally, so punctuation is not interpreted as key names
        rc, _ = self.runner(["tmux", "send-keys", "-t", pane, "-l", NUDGE_PREFIX + record.nudge])
        if rc != 0:
            record.detail = f"send-keys failed for pane {pane}"
            return
        if self.cfg.intervene_submit:
            self.runner(["tmux", "send-keys", "-t", pane, "Enter"])
        record.delivered = True
        record.detail = f"typed into pane {pane}" + (
            " and submitted" if self.cfg.intervene_submit else " (waiting for you to press Enter)"
        )


def read_interventions(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load recorded interventions, oldest first, skipping malformed lines."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows[-limit:] if limit else rows


def make_intervener(
    config: Config, runner: Runner = _runner, clock: Callable[[], float] = time.time
) -> Intervener:
    cls = TmuxIntervener if config.intervene == "tmux" else Intervener
    return cls(config, runner, clock)
