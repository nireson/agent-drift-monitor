"""Readers for agent logs other than Claude Code's.

Each reader is a function ``read(record, record_id=None) -> Trajectory`` over one
record (one agent run) of its format. ``drift-monitor convert`` uses them to
write Claude Code-shaped transcripts that ``watch``, ``check`` and ``eval``
read like any other session. See docs/adapting.md for writing your own.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from . import swe_agent, swe_smith, weave_agent
from .base import Step, Trajectory, longest_identical_run, to_jsonl, write_transcript

Reader = Callable[..., Trajectory]

READERS: dict[str, Reader] = {
    swe_agent.NAME: swe_agent.read,
    swe_smith.NAME: swe_smith.read,
    weave_agent.NAME: weave_agent.read,
}

__all__ = [
    "READERS",
    "Step",
    "Trajectory",
    "iter_records",
    "longest_identical_run",
    "to_jsonl",
    "write_transcript",
]


def iter_records(path: Path) -> Iterator[tuple[int, dict[str, Any] | None]]:
    """``(line_number, record)`` for each line of a JSONL file; ``None`` for a bad line."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                yield n, None
                continue
            yield n, obj if isinstance(obj, dict) else None
