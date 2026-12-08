from __future__ import annotations

import json
from pathlib import Path

from agent_drift_monitor import transcript
from conftest import FIXTURES


def test_fixture_parses_into_expected_events() -> None:
    offset, lines = transcript.read_new(FIXTURES / "drifting_session.jsonl", 0)
    events = [ev for line in lines for ev in line.events]
    kinds = [e.kind for e in events]
    assert kinds == [
        "user",
        "user",  # the /clear command wrapper still shows up as a user event
        "tool_use",
        "tool_result",
        "thinking",
        "tool_use",
        "tool_result",
        "tool_use",
        "tool_result",
        "text",
    ]
    assert events[2].tool == "Bash"
    assert events[2].summary == "Bash pytest tests/test_invoice.py -x"
    assert events[3].is_error
    assert events[6].summary.startswith("<html>")  # list-form tool result content
    assert offset == (FIXTURES / "drifting_session.jsonl").stat().st_size


def test_garbage_lines_are_skipped() -> None:
    assert transcript.parse_line("").raw is None
    assert transcript.parse_line("{not json").raw is None
    assert transcript.parse_line("[1, 2]").raw is None
    summary = transcript.parse_line(json.dumps({"type": "summary"}))
    assert summary.raw == {"type": "summary"} and summary.events == []


def test_partial_trailing_line_is_left_for_next_read(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    full = json.dumps({"type": "user", "message": {"content": "hello"}})
    path.write_text(full + "\n" + full[:10])
    offset, lines = transcript.read_new(path, 0)
    assert len(lines) == 1
    assert offset == len(full) + 1

    with open(path, "a") as f:
        f.write(full[10:] + "\n")
    offset2, lines2 = transcript.read_new(path, offset)
    assert len(lines2) == 1 and lines2[0].events[0].summary == "hello"
    assert offset2 == path.stat().st_size


def test_no_complete_line_keeps_offset(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text('{"type": "us')
    assert transcript.read_new(path, 0) == (0, [])


def test_prompt_text_ignores_tool_results_and_wrappers() -> None:
    assert transcript.prompt_text({"type": "user", "message": {"content": "  do X  "}}) == "do X"
    assert transcript.prompt_text({"type": "user", "message": {"content": "<command-name>"}}) == ""
    tool_turn = {"type": "user", "message": {"content": [{"type": "tool_result", "content": "x"}]}}
    assert transcript.prompt_text(tool_turn) == ""
    blocks = {"type": "user", "message": {"content": [{"type": "text", "text": "do Y"}]}}
    assert transcript.prompt_text(blocks) == "do Y"
    assert transcript.prompt_text({"type": "assistant", "message": {"content": "hi"}}) == ""


def test_truncate_and_timestamps() -> None:
    assert transcript.truncate("a   b\n c") == "a b c"
    assert len(transcript.truncate("x" * 500, 50)) == 50
    assert transcript.parse_timestamp("2026-01-15T08:00:00Z") == 1_768_464_000.0
    assert transcript.parse_timestamp("nonsense") == 0.0
    assert transcript.parse_timestamp(None) == 0.0
