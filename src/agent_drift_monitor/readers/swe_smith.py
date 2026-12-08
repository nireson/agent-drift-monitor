"""Reader for SWE-smith trajectories (SWE-bench/SWE-smith-trajectories, ``tool`` split).

One record is one run: ``messages`` is a list (or JSON string) of OpenAI-style
chat messages. The first user message holds the task inside
``<pr_description>``. Each assistant message is reasoning followed by one call
written as::

    <function=bash>
    <parameter=command>pytest tests/</parameter>
    </function>

and the next user message, starting ``OBSERVATION:``, is its output. The
record also carries ``instance_id`` and ``resolved``.

Mapping onto Claude Code:

* the PR description, between the prompt's own opening sentence and its
  closing ask, becomes the goal;
* ``bash`` becomes ``Bash`` with the same command;
* ``str_replace_editor`` keeps its name, and its ``command`` input becomes
  ``"<subcommand> <path>"`` (plus ``view_range``), so viewing two different
  files never looks like the same call twice; the edit strings are kept as
  extra input fields, which the identical-action label rule compares;
* ``submit`` stays ``submit``;
* an assistant message with no call becomes plain assistant text.

The log has no timestamps: steps are spaced 30 s apart, synthetically.
"""

from __future__ import annotations

import re
from typing import Any

from .base import Step, Trajectory, as_list, as_text, looks_like_error

NAME = "swe-smith"

_CALL = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|\Z)", re.DOTALL)
_PARAM = re.compile(r"<parameter=([\w.-]+)>(.*?)(?:</parameter>|(?=<parameter=)|\Z)", re.DOTALL)
_PR = re.compile(r"<pr_description>\s*(.*?)\s*(?:</pr_description>|\Z)", re.DOTALL)
_OBS = re.compile(r"^\s*OBSERVATION:\s*", re.IGNORECASE)


_UPLOADED = re.compile(r"<uploaded_files>.*?</uploaded_files>\s*", re.DOTALL)


def goal_of(text: str) -> str:
    """The PR description, framed by the prompt's own first and last sentences.

    Keeps "I've uploaded a python code repository … Consider the following PR
    description:" before it and the first sentence after it ("Can you help me
    implement the necessary changes …?"), so the judge knows the job is to
    change the repository. The step-by-step guidance after that is dropped.
    """
    m = _PR.search(text)
    if not m:
        return text.strip()
    before = _UPLOADED.sub("", text[: m.start()]).strip()
    after = text[m.end() :].strip()
    ask = re.split(r"(?<=[?.!])\s", after, maxsplit=1)[0].strip() if after else ""
    return "\n".join(p for p in (before, m.group(1).strip(), ask) if p)


def parse_call(text: str) -> tuple[str, str, dict[str, str]] | None:
    """``(reasoning, function, params)`` for the last call in a message, or None."""
    calls = list(_CALL.finditer(text))
    if not calls:
        return None
    m = calls[-1]
    params = {k: v.strip("\n") for k, v in _PARAM.findall(m.group(2))}
    return text[: calls[0].start()].strip(), m.group(1), params


def to_step(reasoning: str, fn: str, params: dict[str, str]) -> Step:
    if fn == "bash":
        command = params.get("command", "")
        return Step(kind="tool", text=reasoning, tool="Bash", tool_input={"command": command})
    if fn == "str_replace_editor":
        sub = params.get("command", "?")
        cmd = f"{sub} {params.get('path', '')}".strip()
        if params.get("view_range"):
            cmd += f" {params['view_range']}"
        extra = {k: v for k, v in params.items() if k not in ("command", "path", "view_range")}
        return Step(kind="tool", text=reasoning, tool=fn, tool_input={"command": cmd, **extra})
    return Step(kind="tool", text=reasoning, tool=fn, tool_input=dict(params))


def read(record: dict[str, Any], record_id: str | None = None) -> Trajectory:
    rid = record_id or str(record.get("traj_id") or record.get("instance_id") or "?")
    traj = Trajectory(source=NAME, record_id=rid, goal="", cwd="/testbed")
    traj.meta = {k: record.get(k) for k in ("instance_id", "model", "resolved", "traj_id")}
    pending: Step | None = None
    for msg in as_list(record.get("messages")):
        if not isinstance(msg, dict):
            traj.skipped += 1
            continue
        role = msg.get("role")
        text = as_text(msg.get("content"))
        if role == "system":
            continue
        if role == "user":
            if not traj.goal:
                traj.goal = goal_of(text)
                continue
            if pending is None:
                traj.skipped += 1
                continue
            out = _OBS.sub("", text, count=1).strip()
            pending.result = out
            pending.is_error = looks_like_error(out)
            pending = None
        elif role == "assistant":
            call = parse_call(text)
            if call is None:
                if text.strip():
                    traj.steps.append(Step(kind="say", text=text))
                else:
                    traj.skipped += 1
                continue
            pending = to_step(*call)
            traj.steps.append(pending)
        else:
            # "tool" role messages appear in some exports in place of user observations.
            if role == "tool" and pending is not None:
                out = _OBS.sub("", text, count=1).strip()
                pending.result, pending.is_error = out, looks_like_error(out)
                pending = None
            else:
                traj.skipped += 1
    return traj
