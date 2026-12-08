"""Parse Claude Code transcript JSONL into :class:`Event` objects.

Transcript schemas change between Claude Code releases, so this module is
deliberately tolerant: anything it does not recognise is skipped, never fatal.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterator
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


def _message_content(obj: dict[str, Any]) -> object:
    """``obj["message"]["content"]``, or None when ``message`` isn't an object."""
    msg = obj.get("message")
    return msg.get("content") if isinstance(msg, dict) else None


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
        text = str(block.get("text", ""))
        return Event(ts=ts, kind="text", summary=truncate(text)) if text.strip() else None
    if kind == "thinking":
        # Recent Claude Code versions store thinking with the text redacted.
        # An empty [THINKING] line tells the judge nothing and takes a slot.
        text = str(block.get("thinking", ""))
        return Event(ts=ts, kind="thinking", summary=truncate(text)) if text.strip() else None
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
    content = _message_content(obj)
    events: list[Event] = []
    if isinstance(content, str):
        if role == "user":
            events.append(Event(ts=ts, kind="user", summary=truncate(content)))
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and (ev := _block_event(block, ts, role)):
                events.append(ev)
    return ParsedLine(obj, events)


#: Lines longer than this are not JSON-decoded in full. Claude Code writes the
#: whole tool output into a line, so one ``cat`` of a log can be tens of MB.
#: The line is rebuilt as a stub that keeps its type, timestamp and cwd.
MAX_LINE_BYTES = 256 * 1024

_HEAD_KEYS = re.compile(rb'"(type|timestamp|cwd|isSidechain)"\s*:\s*("(?:[^"\\]|\\.)*"|true|false)')


#: How much of an oversized user prompt's text the stub keeps.
STUB_TEXT_BYTES = 4096

_PROMPT_START = re.compile(rb'"(?:content|text)"\s*:\s*"')


def _prompt_head(head: bytes) -> str | None:
    """The first few KB of a user prompt's text, if ``head`` starts a prompt line.

    Tool results (the usual oversized user line) return None.
    """
    if b'"tool_result"' in head:
        return None
    m = _PROMPT_START.search(head)
    if not m:
        return None
    chunk = head[m.end() : m.end() + STUB_TEXT_BYTES].decode("utf-8", errors="ignore")
    # Cut at the closing quote if the string ends here, else drop a dangling escape.
    for _ in range(8):
        try:
            return str(json.loads('"' + chunk + '"'))
        except ValueError:
            end = re.search(r'(?<!\\)"', chunk)
            chunk = chunk[: end.start()] if end else chunk[:-1]
    return None


def _stub_line(raw: bytes) -> str:
    """A small JSON line standing in for an oversized one.

    Keeps the top-level ``type``, ``timestamp`` and ``cwd`` (found by a regex
    over the line's first and last 4 KB) and one placeholder event, so the
    activity still counts without decoding a 20 MB tool output.
    """
    probe = raw[:4096] + b" " + raw[-4096:]
    obj: dict[str, Any] = {}
    for key, val in _HEAD_KEYS.findall(probe):
        k = key.decode()
        if k not in obj:
            with contextlib.suppress(ValueError):
                obj[k] = json.loads(val)
    if obj.get("type") == "user":
        text = _prompt_head(raw[: STUB_TEXT_BYTES * 2])
        if text is not None:
            # A pasted log in the first prompt: keep its start so the goal
            # can still be found and the agent judged.
            obj["message"] = {"role": "user", "content": text + " …"}
        else:
            obj["message"] = {"content": [{"type": "tool_result", "content": "(large output)"}]}
    elif obj.get("type") == "assistant":
        obj["message"] = {"content": [{"type": "text", "text": "(large message)"}]}
    return json.dumps(obj)


def iter_new(path: Path, offset: int, limit: int | None = None) -> Iterator[tuple[int, ParsedLine]]:
    """Yield ``(offset_after_line, parsed)`` for each complete line after ``offset``.

    Reads line by line, so memory stays bounded however much is unread.
    Oversized lines are stubbed (see :data:`MAX_LINE_BYTES`). A trailing partial
    line (the writer is mid-append) is not yielded and is picked up next time.
    ``limit`` stops after that many bytes.
    """
    with open(path, "rb") as f:
        f.seek(offset)
        pos = offset
        while limit is None or pos - offset < limit:
            raw = f.readline(MAX_LINE_BYTES + 1)
            if not raw:
                return
            if len(raw) > MAX_LINE_BYTES and not raw.endswith(b"\n"):
                # Oversized: skim to the end of the line, keeping its tail.
                head, tail = raw, raw[-4096:]
                while True:
                    more = f.readline(1 << 20)
                    if not more:
                        return  # no newline yet: the writer is mid-append
                    tail = (tail + more)[-4096:]
                    if more.endswith(b"\n"):
                        break
                pos = f.tell()
                yield pos, parse_line(_stub_line(head[: STUB_TEXT_BYTES * 2] + tail))
                continue
            if not raw.endswith(b"\n"):
                return
            pos += len(raw)
            if len(raw) > MAX_LINE_BYTES:
                yield pos, parse_line(_stub_line(raw))
            else:
                yield pos, parse_line(raw.decode("utf-8", errors="replace"))


def read_new(path: Path, offset: int) -> tuple[int, list[ParsedLine]]:
    """Read complete lines appended to ``path`` after byte ``offset``.

    Returns ``(new_offset, parsed_lines)``. Kept for callers that want a list;
    the monitor streams with :func:`iter_new`.
    """
    lines: list[ParsedLine] = []
    end = offset
    for end, parsed in iter_new(path, offset):  # noqa: B007 - end is used after the loop
        lines.append(parsed)
    return end, lines


def line_start_after(path: Path, pos: int) -> int:
    """The byte offset of the first line that starts at or after ``pos``."""
    if pos <= 0:
        return 0
    with open(path, "rb") as f:
        f.seek(pos - 1)
        if f.read(1) == b"\n":
            return pos
        f.readline()
        return f.tell()


#: How much of the opening prompt is kept as the goal. Long prompts keep their
#: head and tail, since the ask is often restated at the end.
GOAL_CHARS = 2000
_GOAL_TAIL = 500

#: Orchestrators wrap a sub-agent's task in a preamble, with the real text
#: indented below a ``[header]`` line. ``request`` is the relayed human ask;
#: ``task`` is the concrete assignment and makes the better goal.
_WRAPPERS = (
    ("[Workflow harness — computed task]", "task"),
    ("[Workflow harness — user request]", "request"),
)


def clip_goal(text: str, n: int = GOAL_CHARS) -> str:
    """Collapse whitespace; if longer than ``n``, keep the head and the tail."""
    text = " ".join(text.split())
    if len(text) <= n:
        return text
    tail = min(_GOAL_TAIL, n // 4)
    return text[: n - tail - 3] + " … " + text[-tail:]


def unwrap_prompt(text: str) -> tuple[str, str]:
    """Strip a known orchestration wrapper. Returns ``(body, kind)``.

    ``kind`` is ``"plain"`` for an ordinary prompt, else ``"task"`` or
    ``"request"``. The body of a wrapped prompt is its indented lines, dedented.
    """
    for marker, kind in _WRAPPERS:
        if text.startswith(marker):
            body = [ln[2:] for ln in text.splitlines() if ln.startswith("  ")]
            return "\n".join(body).strip() or text, kind
    return text, "plain"


def prompt_parts(obj: dict[str, Any]) -> tuple[str, str]:
    """The human-written prompt in a user line as ``(text, kind)``, or ``("", "")``.

    Tool results, slash-command wrappers and other system-injected turns (which
    start with an XML-ish tag) are not prompts. Text blocks that are tagged
    system reminders are skipped, so a prompt that carries one still counts.
    """
    if obj.get("type") != "user":
        return "", ""
    content = _message_content(obj)
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(
            str(b.get("text", ""))
            for b in content
            if isinstance(b, dict)
            and b.get("type") == "text"
            and not str(b.get("text", "")).lstrip().startswith("<")
        )
    else:
        return "", ""
    text = text.strip()
    if not text or text.startswith("<"):
        return "", ""
    body, kind = unwrap_prompt(text)
    return clip_goal(body), kind


def prompt_text(obj: dict[str, Any]) -> str:
    """The human-written prompt in a user line, or "" if it isn't one."""
    return prompt_parts(obj)[0]
