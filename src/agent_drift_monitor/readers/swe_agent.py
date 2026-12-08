"""Reader for SWE-agent trajectories as published in nebius/SWE-agent-trajectories.

One record is one run: ``trajectory`` is a list (or JSON string) of
``{"role": "system" | "user" | "ai", "text": ...}`` entries. The first user
entry states the GitHub issue. Each ``ai`` entry is the model's reasoning
followed by one command in a fenced block; the next ``user`` entry is what the
shell printed. The record also carries ``instance_id``, ``target`` (whether
the final patch passed the issue's tests) and ``exit_status``.

Mapping onto Claude Code:

* the issue text (between ``ISSUE:`` and ``INSTRUCTIONS:``), after the
  template's opening sentence ("We're currently solving the following issue
  within our repository…"), becomes the goal;
* each command becomes a ``Bash`` call (SWE-agent's ``open``, ``edit`` and
  ``search_dir`` are shell functions in its bash session);
* the observation becomes the result, minus SWE-agent's ``(Open file: …)``
  footer, and counts as an error when it reads like a failed command
  (see :func:`~agent_drift_monitor.readers.base.looks_like_error`);
* a reply with no command block becomes plain assistant text, and the
  environment's answer to it (usually a format complaint) a failed call named
  ``(no command)``, so the judge still sees the agent fumbling.

The log has no timestamps: steps are spaced 30 s apart, synthetically.
"""

from __future__ import annotations

import re
from typing import Any

from .base import Step, Trajectory, as_list, as_text, looks_like_error

NAME = "swe-agent"

_FENCE = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)
_FOOTER = re.compile(r"\(Open file: [^\n]*\)\s*|\(Current directory: ([^\n]*)\)\s*|bash-\$\s*$")
_ISSUE = re.compile(r"ISSUE:\s*(.*?)\s*(?:\n\s*INSTRUCTIONS:|\Z)", re.DOTALL)


def command_of(text: str) -> str | None:
    """The command in an ``ai`` entry: its last fenced block, or None."""
    blocks = _FENCE.findall(text)
    if not blocks:
        return None
    cmd = blocks[-1].strip()
    return cmd or None


def _observation(text: str) -> tuple[str, str]:
    """``(output, cwd)``: the output without SWE-agent's footer, and the cwd it names."""
    cwd = ""
    m = re.search(r"\(Current directory: ([^\n)]*)\)", text)
    if m:
        cwd = m.group(1).strip()
    out = _FOOTER.sub("", text).strip()
    return out, cwd


def goal_of(text: str) -> str:
    """The issue, with the sentence that says it is the agent's job to solve it.

    The template's long INSTRUCTIONS section is dropped. The framing sentence
    is kept: without it the issue reads like a user's complaint, and a judge
    took editing the project's own source for drift (see
    docs/real-trajectories.md).
    """
    m = _ISSUE.search(text)
    if not m:
        return text.strip()
    frame = text[: m.start()].strip()
    return f"{frame}\n{m.group(1).strip()}" if frame else m.group(1).strip()


def read(record: dict[str, Any], record_id: str | None = None) -> Trajectory:
    rid = record_id or str(record.get("instance_id") or "?")
    traj = Trajectory(source=NAME, record_id=rid, goal="")
    traj.meta = {k: record.get(k) for k in ("instance_id", "model_name", "target", "exit_status")}
    entries = as_list(record.get("trajectory"))
    pending: Step | None = None
    for entry in entries:
        if not isinstance(entry, dict):
            traj.skipped += 1
            continue
        role = entry.get("role")
        text = as_text(entry.get("text"))
        if role == "system":
            continue
        if role == "user":
            if not traj.goal:
                traj.goal = goal_of(text)
                continue
            if pending is None:
                traj.skipped += 1  # an observation with no command before it
                continue
            out, cwd = _observation(text)
            if cwd and traj.cwd == "/workspace":
                traj.cwd = cwd
            pending.result = out
            pending.is_error = pending.is_error or looks_like_error(out)
            pending = None
        elif role == "ai":
            if not text.strip():
                traj.skipped += 1
                continue
            cmd = command_of(text)
            if cmd is None:
                traj.steps.append(Step(kind="say", text=text))
                pending = Step(kind="tool", tool="(no command)", is_error=True)
                traj.steps.append(pending)
                continue
            reasoning = _FENCE.sub("", text).strip()
            if reasoning.upper().startswith("DISCUSSION"):
                reasoning = reasoning[len("DISCUSSION") :].strip()
            pending = Step(kind="tool", text=reasoning, tool="Bash", tool_input={"command": cmd})
            traj.steps.append(pending)
        else:
            traj.skipped += 1
    # A "(no command)" placeholder the log never answered is not a step.
    traj.steps = [s for s in traj.steps if not (s.tool == "(no command)" and s.result is None)]
    return traj
