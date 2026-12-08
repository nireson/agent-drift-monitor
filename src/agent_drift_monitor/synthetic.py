"""Write synthetic Claude Code transcripts.

Used by the demo and the tests. The line shape mirrors what Claude Code writes
(``type``, ``sessionId``, ``cwd``, ``gitBranch``, ``timestamp``, ``message``
with content blocks, tool results as user turns), but every session, path and
message here is invented.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat().replace("+00:00", "Z")


def encode_cwd(cwd: str) -> str:
    """Claude Code names each project folder after its cwd with separators replaced."""
    return "".join(c if c.isalnum() else "-" for c in cwd)


@dataclass
class TranscriptWriter:
    """Appends transcript lines for one synthetic session."""

    projects_dir: Path
    cwd: str
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    git_branch: str = "main"
    sidechain: bool = False
    _parent: str | None = None
    _open_call: str | None = None  # a tool call still running (see ``call``)

    @property
    def path(self) -> Path:
        return self.projects_dir / encode_cwd(self.cwd) / f"{self.session_id}.jsonl"

    def _line(self, kind: str, content: Any, ts: float) -> dict[str, Any]:
        line_id = str(uuid.uuid4())
        obj = {
            "type": kind,
            "uuid": line_id,
            "parentUuid": self._parent,
            "sessionId": self.session_id,
            "cwd": self.cwd,
            "gitBranch": self.git_branch,
            "isSidechain": self.sidechain,
            "userType": "external",
            "timestamp": iso(ts),
            "message": {"role": kind, "content": content},
        }
        self._parent = line_id
        return obj

    def _append(self, *objs: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            for obj in objs:
                f.write(json.dumps(obj) + "\n")

    def user(self, text: str, ts: float) -> None:
        self._append(self._line("user", text, ts))

    def say(self, text: str, ts: float) -> None:
        self._append(self._line("assistant", [{"type": "text", "text": text}], ts))

    def think(self, text: str, ts: float) -> None:
        self._append(self._line("assistant", [{"type": "thinking", "thinking": text}], ts))

    def tool(
        self, name: str, tool_input: dict[str, Any], result: str, ts: float, is_error: bool = False
    ) -> None:
        call_id = "toolu_" + uuid.uuid4().hex[:20]
        call = self._line(
            "assistant",
            [{"type": "tool_use", "id": call_id, "name": name, "input": tool_input}],
            ts,
        )
        res = self._line(
            "user",
            [
                {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": result,
                    "is_error": is_error,
                }
            ],
            ts + 1,
        )
        self._append(call, res)

    def call(self, name: str, tool_input: dict[str, Any], ts: float) -> None:
        """Start a tool call whose result comes later (a long test run, say)."""
        self._open_call = "toolu_" + uuid.uuid4().hex[:20]
        self._append(
            self._line(
                "assistant",
                [{"type": "tool_use", "id": self._open_call, "name": name, "input": tool_input}],
                ts,
            )
        )

    def result(self, text: str, ts: float, is_error: bool = False) -> None:
        """Finish the call started with :meth:`call`."""
        block = {
            "type": "tool_result",
            "tool_use_id": self._open_call,
            "content": text,
            "is_error": is_error,
        }
        self._open_call = None
        self._append(self._line("user", [block], ts))

    def step(self, action: tuple[Any, ...], ts: float) -> None:
        """Apply one scripted action.

        Actions are ``("user" | "say" | "think", text)``,
        ``("tool", name, input, result[, is_error])``, or a split call:
        ``("call", name, input)`` now and ``("result", text[, is_error])`` later.
        """
        kind, *args = action
        if kind == "user":
            self.user(args[0], ts)
        elif kind == "say":
            self.say(args[0], ts)
        elif kind == "think":
            self.think(args[0], ts)
        elif kind == "tool":
            self.tool(*args[:3], ts=ts, is_error=bool(args[3]) if len(args) > 3 else False)
        elif kind == "call":
            self.call(args[0], args[1], ts)
        elif kind == "result":
            self.result(args[0], ts, is_error=bool(args[1]) if len(args) > 1 else False)
        else:
            raise ValueError(f"unknown action {kind!r}")
