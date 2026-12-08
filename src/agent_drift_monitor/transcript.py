"""Parse Claude Code transcript JSONL into :class:`Event` objects.

Transcript schemas change between Claude Code releases, so this module is
deliberately tolerant: anything it does not recognise is skipped, never fatal.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .models import Event

# Fields of a tool input that best describe what the call is doing, in order.
_TOOL_HINT_KEYS = ("command", "file_path", "path", "pattern", "url", "description")


def truncate(text: str, n: int = 160) -> str:
    """Collapse whitespace and cut to ``n`` characters."""
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def parse_timestamp(raw: object) -> float:
    if not isinstance(raw, str) or not raw:
        return 0.0
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _tool_result_text(content: object) -> str:
    if isinstance(content, list):
        return " ".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
    return str(content or "")


def _block_event(block: dict[str, Any], ts: float, role: str) -> Event | None:
    kind = block.get("type")
    if role == "user":
        if kind == "tool_result":
            return Event(
                ts=ts,
                kind="tool_result",
                summary=truncate(_tool_result_text(block.get("content"))),
                is_error=bool(block.get("is_error")),
            )
        if kind == "text":
            return Event(ts=ts, kind="user", summary=truncate(str(block.get("text", ""))))
        return None

    if kind == "text":
        return Event(ts=ts, kind="text", summary=truncate(str(block.get("text", ""))))
    if kind == "thinking":
        return Event(ts=ts, kind="thinking", summary=truncate(str(block.get("thinking", ""))))
    if kind == "tool_use":
        name = str(block.get("name", "?"))
        inp = block.get("input") or {}
        hint = ""
        if isinstance(inp, dict):
            hint = next((str(inp[k]) for k in _TOOL_HINT_KEYS if inp.get(k)), "")
        return Event(ts=ts, kind="tool_use", tool=name, summary=truncate(f"{name} {hint}".strip()))
    return None


@dataclass
class ParsedLine:
    """One transcript line: its raw object (if it was valid JSON) and events."""

    raw: dict[str, Any] | None
    events: list[Event] = field(default_factory=list)


def parse_line(line: str) -> ParsedLine:
    """Parse one JSONL line. Never raises."""
    line = line.strip()
    if not line:
        return ParsedLine(None)
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return ParsedLine(None)
    if not isinstance(obj, dict):
        return ParsedLine(None)

    role = obj.get("type")
    if role not in ("user", "assistant"):
        return ParsedLine(obj)

    ts = parse_timestamp(obj.get("timestamp"))
    content = (obj.get("message") or {}).get("content", [])
    events: list[Event] = []
    if isinstance(content, str):
        if role == "user":
            events.append(Event(ts=ts, kind="user", summary=truncate(content)))
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and (ev := _block_event(block, ts, role)):
                events.append(ev)
    return ParsedLine(obj, events)


def read_new(path: Path, offset: int) -> tuple[int, list[ParsedLine]]:
    """Read complete lines appended to ``path`` after byte ``offset``.

    Returns ``(new_offset, parsed_lines)``. A trailing partial line (the writer
    is mid-append) is left in place and picked up on the next call.
    """
    with open(path, "rb") as f:
        f.seek(offset)
        chunk = f.read()
    last_nl = chunk.rfind(b"\n")
    if last_nl == -1:
        return offset, []
    complete = chunk[: last_nl + 1]
    lines = complete.decode("utf-8", errors="replace").splitlines()
    return offset + len(complete), [parse_line(raw) for raw in lines]


def prompt_text(obj: dict[str, Any]) -> str:
    """The human-written prompt in a user line, or "" if it isn't one.

    Tool results, slash-command wrappers and other system-injected turns (which
    start with an XML-ish tag) are not prompts.
    """
    if obj.get("type") != "user":
        return ""
    content = (obj.get("message") or {}).get("content", "")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = " ".join(
            str(b.get("text", ""))
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    else:
        return ""
    text = text.strip()
    if not text or text.startswith("<"):
        return ""
    return truncate(text, 400)
