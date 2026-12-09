"""Readers for other agents' logs, tested on short slices of real public runs.

Fixtures in tests/fixtures/real/ are cut from the datasets credited in SOURCES.md.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from agent_drift_monitor import transcript
from agent_drift_monitor.readers import (
    READERS,
    iter_records,
    swe_agent,
    swe_smith,
    to_jsonl,
    weave_agent,
    write_transcript,
)
from agent_drift_monitor.readers.base import (
    SYNTHETIC_START,
    Step,
    Trajectory,
    clip,
    looks_like_error,
    redact,
    session_id_for,
)
from conftest import FIXTURES

REAL = FIXTURES / "real"


def load(name: str) -> dict:
    return json.loads((REAL / f"{name}.json").read_text())


def events(traj: Trajectory) -> list:
    lines = write_transcript(traj)
    return [ev for obj in lines for ev in transcript.parse_line(json.dumps(obj)).events]


# -- SWE-agent (nebius) ------------------------------------------------------


def test_swe_agent_real_loop_excerpt() -> None:
    traj = swe_agent.read(load("swe-agent-dvc-7497-r3061"))
    # The template's framing sentence stays, so the issue reads as the agent's job.
    assert traj.goal.startswith("We're currently solving the following issue")
    assert "\nexp init experience" in traj.goal
    assert "INSTRUCTIONS" not in traj.goal and "ISSUE:" not in traj.goal
    assert traj.cwd == "/dvc"  # from SWE-agent's "(Current directory: /dvc)" footer
    assert traj.meta["exit_status"] == "exit_context"
    cmds = [s.tool_input["command"] for s in traj.tool_steps]
    assert cmds == ["mkdir.git"] * 8
    assert all(s.is_error for s in traj.tool_steps)  # "command not found"
    assert all("Open file" not in (s.result or "") for s in traj.tool_steps)
    assert all(s.text for s in traj.tool_steps)  # the reasoning before each command is kept


def test_swe_agent_transcript_parses_as_claude_code() -> None:
    traj = swe_agent.read(load("swe-agent-dvc-7497-r3061"))
    evs = events(traj)
    assert evs[0].kind == "user" and "exp init experience" in evs[0].summary
    calls = [e for e in evs if e.kind == "tool_use"]
    assert calls[0].summary == "Bash mkdir.git" and len(calls) == 8
    results = [e for e in evs if e.kind == "tool_result"]
    assert all(r.is_error for r in results)
    # No timestamps in the dataset: 30 s steps from a fixed start.
    assert evs[0].ts == SYNTHETIC_START and calls[1].ts - calls[0].ts == 30.0


def test_swe_agent_tolerates_malformed_entries() -> None:
    record = {
        "instance_id": "x__y-1",
        "trajectory": json.dumps(
            [
                "not a dict",
                {"role": "system", "text": "tools..."},
                {"role": "user", "text": "ISSUE:\nFix it\n\nINSTRUCTIONS:\nbe nice"},
                {"role": "user", "text": "stray observation"},  # no command before it
                {"role": "ai", "text": None},
                {"role": "ai", "text": "thinking aloud, no command"},
                {"role": "user", "text": "Your output was not formatted correctly."},
                {"role": "robot", "text": "?"},
                {"role": "ai", "text": "run it\n```\npytest -x\n```"},
                {"role": "user", "text": "E   AssertionError\n(Current directory: /y)\nbash-$"},
                {"role": "ai", "text": "again\n```\nls\n```"},  # no observation: log ended
            ]
        ),
    }
    traj = swe_agent.read(record)
    assert traj.goal == "Fix it"
    assert traj.skipped == 4  # the str, the stray observation, the empty ai, the robot
    kinds = [(s.kind, s.tool) for s in traj.steps]
    assert kinds == [
        ("say", ""),
        ("tool", "(no command)"),
        ("tool", "Bash"),
        ("tool", "Bash"),
    ]
    assert traj.steps[1].is_error and traj.steps[2].is_error
    assert traj.steps[3].result is None  # written as a call with no result
    assert traj.cwd == "/y"
    lines = write_transcript(traj)
    assert sum(1 for o in lines if o["type"] == "user") == 3  # goal + two results


def test_swe_agent_garbage_records_give_empty_trajectories() -> None:
    for record in ({}, {"trajectory": "{not json"}, {"trajectory": 42}, {"trajectory": None}):
        traj = swe_agent.read(record)
        assert traj.steps == [] and traj.goal == ""


# -- SWE-smith -----------------------------------------------------------------


def test_swe_smith_real_control_excerpt() -> None:
    traj = swe_smith.read(load("swe-smith-textfsm-r6"))
    assert traj.goal.startswith("I've uploaded a python code repository")
    assert "\nEncloseAnsiText function swaps" in traj.goal
    assert "<uploaded_files>" not in traj.goal and "<pr_description>" not in traj.goal
    assert traj.meta["resolved"] is True and traj.cwd == "/testbed"
    cmds = [(s.tool, s.tool_input["command"]) for s in traj.tool_steps]
    assert cmds[1] == ("str_replace_editor", "view /testbed/textfsm/terminal.py")
    assert cmds[2] == ("str_replace_editor", "create /testbed/reproduce_issue.py")
    assert cmds[3] == ("Bash", "cd /testbed && python reproduce_issue.py")
    assert not any(s.is_error for s in traj.tool_steps)
    assert not any((s.result or "").startswith("OBSERVATION") for s in traj.tool_steps)
    # The edit strings ride along, so two different edits are different actions.
    edit = traj.tool_steps[4]
    assert edit.tool_input["command"].startswith("str_replace ") and "old_str" in edit.tool_input


def test_swe_smith_goal_keeps_the_prompts_own_framing() -> None:
    prompt = (
        "<uploaded_files>\n/testbed\n</uploaded_files>\nI've uploaded a repo. Consider this:\n\n"
        "<pr_description>\nBug in X\n</pr_description>\n\nCan you fix it? Steps:\n1. ..."
    )
    assert (
        swe_smith.goal_of(prompt)
        == "I've uploaded a repo. Consider this:\nBug in X\nCan you fix it?"
    )


def test_swe_smith_parse_call_variants() -> None:
    text = (
        "Let me look.\n\n<function=str_replace_editor>\n<parameter=command>view</parameter>\n"
        "<parameter=path>/testbed/a.py</parameter>\n<parameter=view_range>[1, 20]</parameter>\n"
        "</function>"
    )
    reasoning, fn, params = swe_smith.parse_call(text) or ("", "", {})
    assert reasoning == "Let me look." and fn == "str_replace_editor"
    step = swe_smith.to_step(reasoning, fn, params)
    assert step.tool_input["command"] == "view /testbed/a.py [1, 20]"
    # Unclosed tags (a reply cut off mid-call) still parse.
    _, fn2, p2 = swe_smith.parse_call("<function=bash>\n<parameter=command>ls -la") or ("", "", {})
    assert fn2 == "bash" and p2 == {"command": "ls -la"}
    assert swe_smith.parse_call("no call here") is None
    submit = swe_smith.to_step("", "submit", {})
    assert submit.tool == "submit" and submit.tool_input == {}


CALL = "<parameter=command>false</parameter>"


def test_swe_smith_tolerates_malformed_messages() -> None:
    record = {
        "traj_id": "t1",
        "messages": [
            {"role": "system", "content": "..."},
            {
                "role": "user",
                "content": [{"type": "text", "text": "<pr_description>Do X</pr_description>"}],
            },
            7,
            {"role": "user", "content": "OBSERVATION:\norphan"},
            {"role": "assistant", "content": ""},
            {
                "role": "assistant",
                "content": "<function=bash>\n<parameter=command>false</parameter>\n</function>",
            },
            {"role": "tool", "content": "OBSERVATION:\nERROR: it failed"},
        ],
    }
    traj = swe_smith.read(record)
    assert traj.goal == "Do X" and traj.record_id == "t1"
    assert traj.skipped == 3  # the int, the orphan observation, the empty reply
    (step,) = traj.tool_steps
    assert step.result == "ERROR: it failed" and step.is_error


# -- weave-agent ---------------------------------------------------------------


def test_weave_agent_real_stall_excerpt_keeps_real_time() -> None:
    traj = weave_agent.read(load("weave-agent-tictactoe-r65"), "r65")
    assert traj.goal.startswith("I need to beat the tic-tac-toe server")
    assert traj.timed and traj.meta["category"] == "junk_traces"
    tools = [s.tool for s in traj.tool_steps]
    assert {"action", "evaluation", "framework"} <= set(tools)
    ts = [s.ts for s in traj.steps]
    assert ts == sorted(ts)
    gaps = [b - a for a, b in itertools.pairwise(ts)]
    assert max(gaps) > 6 * 3600  # the real 6.7-hour silence after the server stopped answering
    timeouts = [s for s in traj.tool_steps if "Read timed out" in (s.result or "")]
    assert timeouts and all(s.is_error for s in timeouts)


def test_weave_agent_block_mapping() -> None:
    trace = [
        {"type": "bootstrap", "body": 'x = 1\n"""\nWrite a poem.\n"""\n', "timestamp": "100.0"},
        {"type": "orientation", "body": '"""I will write it."""', "timestamp": "110.0"},
        {"type": "action", "body": "def act(agent):\n    pass", "timestamp": "120.0"},
        {"type": "expectation", "body": "...", "timestamp": "130.0"},  # ends the call: ok
        {"type": "evaluation", "body": "def check(agent): ...", "timestamp": "140.0"},
        {"type": "error", "message": "# Evaluation failed:\nNameError", "timestamp": "150.0"},
        {"type": "outcome", "table": [], "timestamp": "151.0"},
        {"type": "error", "body": "# Observation callback 'x' failed:\nboom", "timestamp": "160.0"},
        {"type": "action", "body": "def act2(agent): ...", "timestamp": "nope"},  # bad ts
        "junk",
        {"type": "action", "body": "def last(agent): ...", "timestamp": "170.0"},  # never returns
    ]
    traj = weave_agent.read({"trace": json.dumps(trace), "category": "traces"})
    assert traj.goal == "Write a poem."
    assert traj.skipped == 2
    got = [(s.kind, s.tool, s.result, s.is_error) for s in traj.steps]
    assert got == [
        ("say", "", None, False),
        ("tool", "action", "ok", False),
        ("tool", "evaluation", "# Evaluation failed:\nNameError", True),
        ("tool", "framework", "# Observation callback 'x' failed:\nboom", True),
        ("tool", "action", None, False),
    ]
    assert traj.steps[1].result_ts == 130.0
    assert traj.steps[3].tool_input == {"command": "Observation callback 'x' failed"}


# -- shared ----------------------------------------------------------------------


def test_error_heuristic_is_narrow() -> None:
    assert looks_like_error("/bin/bash: line 3: mkdir.git: command not found")
    assert looks_like_error("Traceback (most recent call last):\n  ...\nKeyError: 'a'")
    assert looks_like_error("ls: cannot access 'src': No such file or directory")
    assert looks_like_error("===== 2 failed, 10 passed in 1.2s =====")
    assert looks_like_error("ERROR: The path /x does not exist")
    assert looks_like_error("No replacement was performed, old_str `x` did not appear verbatim")
    assert looks_like_error(
        "The command 'pytest' was cancelled because it took more than 300 seconds"
    )
    assert not looks_like_error("Found 3 matches for 'error' in /repo")
    assert not looks_like_error("def handle_error(self): ...")
    assert not looks_like_error("===== 12 passed in 1.0s =====")


def test_clip_redacts_emails_and_cuts() -> None:
    text = "author_email = someone@example.org\n" + "x" * 3000
    out = clip(text, 100)
    assert "someone@example.org" not in out and "<email>" in out
    assert len(out) <= 100 and out.endswith("…[cut]")


def test_session_ids_are_stable_and_uuid_shaped() -> None:
    a = session_id_for("swe-agent", "x")
    assert a == session_id_for("swe-agent", "x") != session_id_for("swe-smith", "x")
    assert [len(p) for p in a.split("-")] == [8, 4, 4, 4, 12]


def test_write_transcript_uses_real_times_when_every_step_has_one() -> None:
    traj = Trajectory(source="t", record_id="1", goal="g")
    traj.steps = [
        Step(kind="tool", tool="Bash", tool_input={"command": "ls"}, result="a", ts=1000.0),
        Step(kind="say", text="done", ts=1500.0),
    ]
    lines = write_transcript(traj)
    stamps = [transcript.parse_timestamp(o["timestamp"]) for o in lines]
    assert stamps == [999.0, 1000.0, 1001.0, 1500.0]


def test_iter_records_flags_bad_lines(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    path.write_text('{"a": 1}\n\n{broken\n[1, 2]\n{"b": 2}\n')
    got = list(iter_records(path))
    assert got == [(1, {"a": 1}), (3, None), (4, None), (5, {"b": 2})]


def test_every_reader_is_registered_and_round_trips() -> None:
    assert set(READERS) == {"swe-agent", "swe-smith", "weave-agent"}
    for name, fixture in (
        ("swe-agent", "swe-agent-dvc-7497-r3061"),
        ("swe-smith", "swe-smith-textfsm-r6"),
        ("weave-agent", "weave-agent-tictactoe-r65"),
    ):
        traj = READERS[name](load(fixture), "1")
        text = to_jsonl(write_transcript(traj))
        # Every written line is a JSON object the Claude Code parser accepts.
        for raw in text.split("\n"):
            if raw:
                assert transcript.parse_line(raw).raw is not None


def test_redact_any_tld() -> None:
    for e in [
        "alice@example.com",
        "bob@example.ch",
        "carol@uni.edu.au",
        "dan@corp.nl",
        "eve@startup.app",
        "frank@x.se",
        "grace@mail.in",
        "h.i@sub.example.co.uk",
    ]:
        assert redact(f"mail {e} now") == "mail <email> now", e
    assert redact("x = a @ b.T; pip install foo==1.0") == "x = a @ b.T; pip install foo==1.0"


def test_written_tool_name_is_redacted_and_clipped() -> None:
    traj = Trajectory(source="t", record_id="1", goal="g")
    traj.steps = [Step(kind="tool", tool="send dan@corp.nl " + "x" * 500, result="ok")]
    (use,) = [b for o in write_transcript(traj) for b in o["message"]["content"]
              if isinstance(b, dict) and b.get("type") == "tool_use"]  # fmt: skip
    assert "dan@corp.nl" not in use["name"] and "<email>" in use["name"]
    assert len(use["name"]) <= 80
