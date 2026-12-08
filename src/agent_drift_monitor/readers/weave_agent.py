"""Reader for weave-agent traces (jdpressman/weave-agent-traces-2025-11-05).

One record is ``{"trace": <list or JSON string of blocks>, "category": ...}``.
weave-agent writes one block per step of its loop, each with a real Unix
``timestamp``: ``orientation`` and ``debug`` blocks are its reasoning,
``action`` and ``evaluation`` blocks are Python callbacks it runs, and an
``error`` block is the traceback when one fails. The task is stated in the
first docstring of the ``bootstrap`` block.

Mapping onto Claude Code:

* the bootstrap docstring becomes the goal;
* ``orientation`` and ``debug`` blocks become assistant text;
* ``action`` and ``evaluation`` blocks become calls of tools with those names,
  whose input is the callback's code;
* the ``error`` blocks after a call (before the next one) become its failed
  result; a call with no error gets an ``ok`` result timed at the next block,
  and a call that is the last thing in the trace has no result at all;
* an error block with no call to attach to (an observation callback or the
  framework's own check failed) becomes a failed call of a tool named
  ``framework``, whose input is the error's first line: it is the environment
  answering, not the agent talking to anyone;
* other blocks (observations, expectations, task reminders, scores) are left
  out: they are the framework's bookkeeping, not the agent's moves.

Timestamps are the real ones, so gaps between steps are real gaps.
"""

from __future__ import annotations

import re
from typing import Any

from .base import Step, Trajectory, as_list

NAME = "weave-agent"

_DOCSTRING = re.compile(r'"""(.*?)"""', re.DOTALL)
SAY_BLOCKS = frozenset({"orientation", "debug"})
TOOL_BLOCKS = frozenset({"action", "evaluation"})


def _body(block: dict[str, Any]) -> str:
    for key in ("body", "program", "message", "content"):
        value = block.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _ts(block: dict[str, Any]) -> float | None:
    try:
        return float(block["timestamp"])
    except (KeyError, TypeError, ValueError):
        return None


def goal_of(bootstrap: str) -> str:
    m = _DOCSTRING.search(bootstrap)
    return (m.group(1) if m else bootstrap).strip()


def read(record: dict[str, Any], record_id: str | None = None) -> Trajectory:
    traj = Trajectory(source=NAME, record_id=record_id or "?", goal="", cwd="/app")
    traj.meta = {"category": record.get("category")}
    pending: Step | None = None
    last_ts: float | None = None
    for block in as_list(record.get("trace")):
        if not isinstance(block, dict):
            traj.skipped += 1
            continue
        kind = block.get("type")
        ts = _ts(block)
        if ts is not None:
            if pending is not None and kind != "error":
                if pending.result is None:
                    # The call returned before this block was written.
                    pending.result, pending.result_ts = "ok", ts
                pending = None
            last_ts = ts
        if kind == "bootstrap" and not traj.goal:
            traj.goal = goal_of(_body(block))
        elif kind in SAY_BLOCKS:
            text = _body(block).strip().strip('"').strip()
            if text and ts is not None:
                traj.steps.append(Step(kind="say", text=text, ts=ts))
        elif kind in TOOL_BLOCKS:
            code = _body(block)
            if not code.strip() or ts is None:
                traj.skipped += 1
                continue
            pending = Step(kind="tool", tool=kind, tool_input={"command": code.strip()}, ts=ts)
            traj.steps.append(pending)
        elif kind == "error":
            msg = _body(block).strip()
            if pending is not None:
                pending.result = (pending.result + "\n" if pending.result else "") + msg
                pending.is_error = True
                pending.result_ts = pending.result_ts or ts
            elif msg and (when := ts if ts is not None else last_ts) is not None:
                # The framework's own step failed (an observation callback, the
                # tick check). It is the environment answering, not the agent
                # talking, so it is a failed call named after what failed.
                what = msg.splitlines()[0].strip("# ").rstrip(":") or "framework error"
                traj.steps.append(
                    Step(
                        kind="tool",
                        tool="framework",
                        tool_input={"command": what},
                        result=msg,
                        is_error=True,
                        ts=when,
                        result_ts=when,
                    )
                )
    return traj
