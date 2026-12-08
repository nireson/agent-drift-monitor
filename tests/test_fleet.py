"""Behaviour on a real many-agent machine: workflow sub-agents, long goals, quiet fleets."""

from __future__ import annotations

import json
import re
import signal
import threading
import time
from pathlib import Path

import pytest

from agent_drift_monitor import cli
from agent_drift_monitor.config import Config
from agent_drift_monitor.dashboard import Style, render_judgements
from agent_drift_monitor.demo import run_demo
from agent_drift_monitor.engine import Engine, Judgement
from agent_drift_monitor.judges.openai_compat import OpenAICompatJudge
from agent_drift_monitor.models import Agent, Evaluation, Status, Verdict
from agent_drift_monitor.monitor import Monitor
from agent_drift_monitor.notify import Notifier
from agent_drift_monitor.transcript import GOAL_CHARS, clip_goal, parse_line, prompt_parts
from conftest import T0, FakeClock

REQUEST = (
    "[Workflow harness — user request] The harness relays, verbatim and indented "
    "below, the user request that triggered this run:\n"
    "  Please keep improving the tools.\n"
)
TASK = (
    "[Workflow harness — computed task] The task text below was computed at runtime. "
    "The computed task text follows:\n"
    "  Fix the flaky retry test in tests/test_retry.py.\n"
    "  Do not change the public API.\n"
)


def workflow_agent(cfg: Config, writer_factory, sid: str = "agent-a1b2c3d4e5"):
    parent = writer_factory("/home/dev/projects/app", session_id="5e55-parent")
    w = writer_factory("/home/dev/projects/app", session_id=sid, sidechain=True)
    w.user(REQUEST, T0)
    w.user(TASK, T0)
    dest = parent.path.parent / "5e55-parent" / "subagents" / "workflows" / "wf_1" / w.path.name
    dest.parent.mkdir(parents=True)
    w.tool("Read", {"file_path": "tests/test_retry.py"}, "def test_retry(): ...", T0 + 5)
    w.path.rename(dest)
    return w, dest


def append(dest: Path, *objs: dict) -> None:
    with open(dest, "a", encoding="utf-8") as f:
        for o in objs:
            f.write(json.dumps(o) + "\n")


def tool_lines(name: str, result: str, ts: str, is_error: bool = False) -> list[dict]:
    return [
        {
            "type": "assistant",
            "timestamp": ts,
            "message": {"content": [{"type": "tool_use", "id": "t1", "name": name, "input": {}}]},
        },
        {
            "type": "user",
            "timestamp": ts,
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": result,
                        "is_error": is_error,
                    }
                ]
            },
        },
    ]


TS = "2026-01-15T08:00:10Z"  # T0 + 10s


# -- goals -------------------------------------------------------------------


def test_workflow_goal_is_the_computed_task_not_the_preamble(cfg, writer_factory) -> None:
    _, dest = workflow_agent(cfg, writer_factory)
    mon = Monitor(cfg, clock=FakeClock(T0 + 10))
    mon.poll()
    agent = mon.agents[dest.stem]
    assert agent.goal.startswith("Fix the flaky retry test")
    assert "Do not change the public API" in agent.goal
    assert "harness" not in agent.goal.lower()
    assert agent.parent_id == "5e55-parent"


def test_request_wrapper_alone_is_unwrapped() -> None:
    text, kind = prompt_parts({"type": "user", "message": {"content": REQUEST}})
    assert (text, kind) == ("Please keep improving the tools.", "request")


def test_long_goal_keeps_head_and_tail() -> None:
    long = "Context. " * 600 + "THE ACTUAL ASK: rename the module."
    goal = clip_goal(long)
    assert len(goal) <= GOAL_CHARS
    assert goal.startswith("Context.") and goal.endswith("rename the module.")
    assert " … " in goal


def test_system_reminder_blocks_do_not_hide_the_prompt() -> None:
    obj = {
        "type": "user",
        "message": {
            "content": [
                {"type": "text", "text": "<system-reminder>be nice</system-reminder>"},
                {"type": "text", "text": "Write the migration."},
            ]
        },
    }
    assert prompt_parts(obj) == ("Write the migration.", "plain")


def test_empty_thinking_is_dropped() -> None:
    line = json.dumps(
        {
            "type": "assistant",
            "timestamp": TS,
            "message": {"content": [{"type": "thinking", "thinking": ""}]},
        }
    )
    assert parse_line(line).events == []


# -- finished sub-agents --------------------------------------------------------


def test_structured_output_handback_means_finished(cfg, writer_factory) -> None:
    cfg.stall_seconds = 60
    _, dest = workflow_agent(cfg, writer_factory)
    append(dest, *tool_lines("StructuredOutput", "Structured output provided successfully", TS))
    clock = FakeClock(T0 + 3600)
    eng = Engine(cfg, judge=_Never(), notifier=Notifier(cfg, sender=lambda *_: None), clock=clock)
    eng.monitor.poll()
    assert eng.monitor.agents[dest.stem].status is Status.FINISHED
    assert eng.judge_pass() == []  # finished agents cost nothing


def test_failed_structured_output_is_not_finished(cfg, writer_factory) -> None:
    cfg.stall_seconds = 60
    _, dest = workflow_agent(cfg, writer_factory)
    append(dest, *tool_lines("StructuredOutput", "schema validation failed", TS, is_error=True))
    mon = Monitor(cfg, clock=FakeClock(T0 + 600))
    mon.poll()
    assert mon.agents[dest.stem].status is Status.STALLED


def test_meta_json_supplies_role_and_finished(cfg, writer_factory) -> None:
    _, dest = workflow_agent(cfg, writer_factory)
    meta = dest.with_name(dest.stem + ".meta.json")
    meta.write_text(json.dumps({"agentType": "workflow-subagent", "description": "retry fixer"}))
    clock = FakeClock(T0 + 10)
    mon = Monitor(cfg, clock=clock)
    mon.poll()
    agent = mon.agents[dest.stem]
    assert agent.label == "app › retry fixer:a1b2c3d4"
    assert agent.status is Status.ACTIVE
    # finished is written later, without a transcript change
    meta.write_text(json.dumps({"description": "retry fixer", "finished": True}))
    import os

    os.utime(meta, (time.time() + 5, time.time() + 5))
    mon.poll()
    assert agent.status is Status.FINISHED


def test_long_quiet_agents_are_not_judged(cfg, writer_factory) -> None:
    cfg.stall_seconds = 60
    cfg.judge_max_idle = 1800
    w = writer_factory()
    w.user("goal", T0)
    w.tool("Bash", {"command": "make"}, "...", T0)
    clock = FakeClock(T0 + 3600)
    judge = _Never()
    eng = Engine(cfg, judge=judge, notifier=Notifier(cfg, sender=lambda *_: None), clock=clock)
    eng.monitor.poll()
    assert eng.monitor.agents[w.session_id].status is Status.STALLED
    assert eng.judge_pass() == []


class _Never:
    name = "never"

    def judge(self, prompt: str) -> Evaluation | None:  # pragma: no cover - must not run
        raise AssertionError("judge should not be called")


# -- background judge pass -------------------------------------------------------


class _Gated:
    name = "gated"

    def __init__(self) -> None:
        self.gate = threading.Event()

    def judge(self, prompt: str) -> Evaluation | None:
        self.gate.wait(5)
        return Evaluation(Verdict.ON_TASK, 0.9, "fine")


def test_status_keeps_updating_while_judge_runs(cfg, writer_factory, monkeypatch) -> None:
    monkeypatch.setattr(signal, "signal", lambda *a: None)
    cfg.poll_interval = 0.01
    cfg.eval_interval = 999
    w = writer_factory()
    w.user("goal", time.time())
    w.tool("Read", {"file_path": "a"}, "x", time.time())
    w.tool("Read", {"file_path": "b"}, "x", time.time())
    judge = _Gated()
    seen: list[list[Judgement]] = []
    eng = Engine(cfg, judge=judge, notifier=Notifier(cfg, sender=lambda *_: None))
    eng.on_judgements = seen.append
    t = threading.Thread(target=eng.run, daemon=True)
    t.start()
    deadline = time.time() + 5
    snap: dict = {}
    while time.time() < deadline:
        if cfg.status_file.exists():
            snap = json.loads(cfg.status_file.read_text())
            if snap.get("judging"):
                break
        time.sleep(0.01)
    assert snap.get("judging") == 1  # snapshot written while the call is in flight
    judge.gate.set()
    while time.time() < deadline and not seen:
        time.sleep(0.01)
    eng._stop = True
    t.join(2)
    assert seen and seen[0][0].evaluation.verdict is Verdict.ON_TASK


# -- rendering -----------------------------------------------------------------


def _agent(label_cwd: str = "/x/app") -> Agent:
    return Agent(session_id="s1", transcript=Path("s1.jsonl"), cwd=label_cwd)


def test_identical_judge_errors_are_collapsed() -> None:
    results = [
        Judgement(Agent(session_id=f"s{i}", transcript=Path("x"), cwd=f"/p{i}"), error="HTTP 404")
        for i in range(3)
    ]
    lines = render_judgements(results, Style(False), 100)
    assert sum("judge failed" in x for x in lines) == 1
    assert "3 agents" in lines[0]


def test_recovery_wording_depends_on_delivery() -> None:
    ev = Evaluation(Verdict.ON_TASK, 0.9, "back at it")
    recorded = render_judgements([Judgement(_agent(), ev, recovered=True)], Style(False), 100)
    typed = render_judgements(
        [Judgement(_agent(), ev, recovered=True, nudge_delivered=True)], Style(False), 100
    )
    assert "after flag" in recorded[0] and "after nudge" in typed[0]


@pytest.mark.parametrize("cols", [80, 100])
def test_demo_fits_the_terminal(tmp_path, monkeypatch, cols) -> None:
    monkeypatch.setenv("COLUMNS", str(cols))
    lines: list[str] = []
    run_demo(delay=0, root=tmp_path, out=lines.append)
    text = "\n".join(lines)
    # The kept-state command is meant to be copied whole, so it may run long.
    too_wide = [
        x
        for x in text.split("\n")
        if len(re.sub(r"\x1b\[[0-9;]*m", "", x)) > cols and "DRIFT_MONITOR_STATE=" not in x
    ]
    assert too_wide == []
    assert "╭" in text and "first flag at t+90s" in text
    assert "drift-monitor interventions" in lines[-1]


# -- CLI -------------------------------------------------------------------------


def test_install_service_writes_absolute_config(tmp_path, monkeypatch, capsys) -> None:
    conf = tmp_path / "watch.toml"
    conf.write_text('judge = "ollama"\n')
    monkeypatch.chdir(tmp_path)
    assert cli.main(["--config", "watch.toml", "install-service", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert str(conf.resolve()) in out
    assert "watch.toml" not in out.replace(str(conf.resolve()), "")


def test_install_service_carries_env_config(tmp_path, monkeypatch, capsys) -> None:
    conf = tmp_path / "env.toml"
    conf.write_text('judge = "ollama"\n')
    monkeypatch.setenv("DRIFT_MONITOR_CONFIG", str(conf))
    assert cli.main(["install-service", "--dry-run"]) == 0
    assert f"{conf.resolve()}" in capsys.readouterr().out


def test_demo_rejects_negative_delay(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["demo", "--delay", "-1"])
    assert exc.value.code == 2


def test_demo_stops_on_missing_local_model(monkeypatch, capsys) -> None:
    monkeypatch.setattr(OpenAICompatJudge, "preflight", lambda self: "model x is not served")
    assert cli.main(["demo", "--judge", "ollama", "--model", "x", "--fast"]) == 2
    assert "not served" in capsys.readouterr().err


def test_preflight_names_the_pull_command(monkeypatch) -> None:
    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"data": [{"id": "llama3:8b"}]}'

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Resp())
    problem = OpenAICompatJudge(model="qwen3.5:9b").preflight()
    assert problem and "ollama pull qwen3.5:9b" in problem
    assert OpenAICompatJudge(model="llama3:8b").preflight() is None


def _busy_agent(writer_factory) -> None:
    w = writer_factory("/home/dev/projects/busy")
    now = time.time()
    w.user("Make the build green", now)
    w.tool("Bash", {"command": "make"}, "error", now, is_error=True)
    w.tool("Read", {"file_path": "Makefile"}, "all: build", now)


def test_check_dry_run_calls_nothing(cfg, writer_factory, capsys, monkeypatch) -> None:
    _busy_agent(writer_factory)
    assert cli.main(["check", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "checking 1" in out and "tokens" in out and "Nothing was sent" in out


def test_check_reports_failures_without_side_effects(cfg, writer_factory, tmp_path, capsys):
    _busy_agent(writer_factory)
    conf = tmp_path / "c.toml"
    conf.write_text('judge_command = "/nonexistent/claude"\n')
    assert cli.main(["--config", str(conf), "check"]) == 1
    assert "judge failed" in capsys.readouterr().out
    assert not (tmp_path / "state" / "interventions.jsonl").exists()


def test_demo_footer_says_state_is_discarded(monkeypatch) -> None:
    monkeypatch.setenv("COLUMNS", "100")
    lines: list[str] = []
    run_demo(delay=0, out=lines.append)
    text = " ".join(lines)
    assert "discarded" in text and "--keep-state DIR" in text
    assert "t+180s · nothing changed, no judge calls" in text


def test_on_task_fold_keeps_ids_when_labels_collide() -> None:
    from agent_drift_monitor.dashboard import Style, render_judgements
    from agent_drift_monitor.engine import Judgement
    from agent_drift_monitor.models import Agent, Evaluation, Verdict

    def j(sid: str, cwd: str) -> Judgement:
        a = Agent(sid, Path("x"), cwd=cwd, goal_prompt="g")
        return Judgement(a, Evaluation(Verdict.ON_TASK, 0.9, "fine"))

    lines = render_judgements(
        [j("aaaaaaaa1", "/w/app"), j("bbbbbbbb2", "/w/app"), j("cccccccc3", "/w/web")],
        Style(False),
        width=100,
    )
    fold = " ".join(lines)
    assert "app:aaaaaaaa" in fold and "app:bbbbbbbb" in fold
    assert "web" in fold and "web:cccccccc" not in fold
