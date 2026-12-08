"""Terminal safety and CLI edge cases: escape sequences, pipes, arguments, backoff."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agent_drift_monitor import cli
from agent_drift_monitor.dashboard import fit, plural, render_status, sanitize, wrap
from agent_drift_monitor.engine import MAX_BACKOFF, Engine, Judgement
from conftest import T0

ROOT = Path(__file__).resolve().parents[1]
NASTY = "\x1b]0;pwned\x07\x1b[2J"


def _hostile_agent(writer_factory) -> None:
    """A transcript whose goal, command and tool result all carry escape sequences."""
    w = writer_factory("/home/dev/projects/esc")
    now = time.time()
    w.user("Refactor the parser \x1b[31mnow\x1b[0m", now)
    w.tool("Bash", {"command": f"printf '{NASTY}'"}, "\x1b[2Jcleared\x1b]8;;http://x\x07link", now)
    w.tool("Read", {"file_path": "a.py"}, "ok", now)


def test_sanitize_makes_escapes_visible() -> None:
    assert sanitize("a\x1b[2Jb\x07c\x00d\te\nf") == "a␛[2Jb␛cd\te\nf"
    assert sanitize("plain") == "plain"
    assert "\x9b" not in sanitize("x\x9b31m")


def test_status_and_agents_print_no_escape_bytes(cfg, writer_factory, capsys) -> None:
    _hostile_agent(writer_factory)
    eng = Engine(cfg, judge=_NeverCalled())
    eng.monitor.poll()
    eng.write_status()
    assert cli.main(["status", "-v"]) == 0
    assert cli.main(["agents", "-v"]) == 0
    assert cli.main(["agents"]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out
    assert "␛" in out  # shown, not silently dropped


def test_model_text_is_sanitized_too(cfg, writer_factory) -> None:
    _hostile_agent(writer_factory)
    eng = Engine(cfg, judge=_NeverCalled())
    eng.monitor.poll()
    snap = eng.snapshot()
    snap["agents"][0]["last_eval"] = {
        "verdict": "drifting",
        "reasoning": "why \x1b[2J",
        "nudge": "nudge \x1b]8;;http://x\x07",
    }
    for verbose in (False, True):
        assert "\x1b" not in render_status(snap, verbose=verbose)


class _NeverCalled:
    name = "never"

    def judge(self, prompt: str):  # pragma: no cover - must not run
        raise AssertionError("no judge call expected")


@pytest.mark.parametrize("argv", [["agents"], ["status", "-v"], ["check", "--dry-run"]])
def test_closed_pipe_exits_quietly(argv, tmp_path: Path, writer_factory) -> None:
    for i in range(30):
        w = writer_factory(f"/home/dev/projects/p{i}")
        w.user("Make the build green " * 20, time.time())
        w.tool("Bash", {"command": "make"}, "error", time.time(), is_error=True)
        w.tool("Read", {"file_path": "Makefile"}, "all: build", time.time())
    if argv[0] == "status":
        eng = Engine(cli.Config.load(None), judge=_NeverCalled())
        eng.monitor.poll()
        eng.write_status()
    # The reader closes its end at once, so the first write hits a closed pipe.
    proc = subprocess.run(
        f"{sys.executable} -m agent_drift_monitor {' '.join(argv)} | (exec 0<&-; sleep 1); "
        "exit ${PIPESTATUS[0]}",
        shell=True,
        executable="/bin/bash",
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    assert "BrokenPipe" not in proc.stderr and "Exception ignored" not in proc.stderr


@pytest.mark.parametrize("bad", ["0", "-3", "x"])
def test_limit_must_be_positive(bad: str, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["check", "-n", bad, "--dry-run"])
    assert exc.value.code == 2
    assert "-n/--limit" in capsys.readouterr().err


def test_config_accepted_after_the_command(tmp_path: Path, capsys) -> None:
    assert cli.main(["doctor", "--config", str(tmp_path / "nope.toml")]) == 2
    assert "not found" in capsys.readouterr().err
    good = tmp_path / "ok.toml"
    good.write_text('intervene = "record"\n')
    cli.main(["doctor", "--config", str(good)])
    assert "intervene:  record" in capsys.readouterr().out


def test_long_goal_wraps_and_is_capped(writer_factory, capsys) -> None:
    w = writer_factory("/home/dev/projects/long")
    w.user("Refactor the parser. " + "x " * 3000, time.time())
    assert cli.main(["agents", "-v"]) == 0
    lines = capsys.readouterr().out.splitlines()
    goal = [x for x in lines if x.startswith("    goal:") or x.startswith("           ")]
    assert 1 < len(goal) <= 6 and goal[-1].endswith("…")
    assert max(len(x) for x in lines) <= 100


def test_doctor_counts_match_agents(cfg, writer_factory, capsys) -> None:
    w = writer_factory("/home/dev/projects/ok")
    w.user("goal", time.time())
    (cfg.projects_dir / "junk").mkdir()
    (cfg.projects_dir / "junk" / "empty.jsonl").write_text("")
    (cfg.projects_dir / "junk" / "garbage.jsonl").write_text("not json\n")
    cli.main(["doctor"])
    out = capsys.readouterr().out
    assert "1 readable (0 sub-agent), 2 unreadable" in out
    cli.main(["agents"])
    out = capsys.readouterr().out
    assert out.startswith("1 agent (") and "0 sub-agents" in out
    assert "2 unreadable transcripts hidden" in out


def test_plural_and_fit() -> None:
    assert plural(1, "call") == "1 call" and plural(3, "call") == "3 calls"
    assert plural(2, "sub-agent") == "2 sub-agents"
    label = "github-portfolio-builds › p3:appearance:agent-drift:abe29b43"
    assert fit(label, 50) == "github-portf… › p3:appearance:agent-drift:abe29b43"
    assert fit(label, 30) == "p3:appearance:agent-drift"  # then the session id
    cut = fit("a-very-long-role-name-for-a-workflow-agent", 20)
    assert len(cut) == 20 and "…" in cut  # then the middle
    assert fit("short", 30) == "short"


def test_wrap_caps_lines() -> None:
    lines = wrap("goal", "word " * 500, 60, max_lines=3)
    assert len(lines) == 3 and lines[-1].endswith("…")


def test_failing_judge_backs_off(cfg) -> None:
    cfg.eval_interval = 4
    eng = Engine(cfg, judge=_NeverCalled())
    fail = [Judgement(_Stub(), error="Connection refused")]
    waits = [eng._next_backoff(fail) for _ in range(12)]
    assert waits[0] == 8 and waits[1] == 16 and waits[-1] == MAX_BACKOFF
    assert eng._next_backoff([Judgement(_Stub(), error="timeout")] * 2) == MAX_BACKOFF
    mixed = [Judgement(_Stub(), error="a"), Judgement(_Stub(), error="b")]
    assert eng._next_backoff(mixed) == 0


class _Stub:
    label = "x:1"


def test_status_header_is_short(cfg) -> None:
    snap = {
        "generated_at": T0,
        "judge": "openai (qwen3.5:9b)",
        "judge_stats": {"calls": 1},
        "agents": [],
    }
    out = render_status(snap, now=T0)
    assert "0 agents" in out and "1 call" in out and "1 calls" not in out
    json.dumps(snap)  # the snapshot stays plain JSON
