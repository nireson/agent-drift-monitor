"""Malformed, odd and huge transcripts: one bad file must never stop the monitor."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from agent_drift_monitor import cli, transcript
from agent_drift_monitor import monitor as monitor_mod
from agent_drift_monitor.config import Config, ConfigError
from agent_drift_monitor.dashboard import evidence, fit_labels
from agent_drift_monitor.engine import Engine
from agent_drift_monitor.judges import ScriptedJudge
from agent_drift_monitor.judges.openai_compat import OpenAICompatJudge
from agent_drift_monitor.models import Agent, Event
from agent_drift_monitor.monitor import Monitor
from agent_drift_monitor.notify import Notifier
from agent_drift_monitor.synthetic import iso
from conftest import T0, FakeClock

ODD_VALUES = [None, "oops", 3, 1.5, True, [1, 2], ["x"], {}, {"a": 1}, [{"type": 7}], [None]]


def test_parse_line_never_raises_on_odd_shapes() -> None:
    for role, message, content in itertools.product(["user", "assistant"], ODD_VALUES, ODD_VALUES):
        for obj in (
            {"type": role, "message": message},
            {"type": role, "message": {"content": content}},
            {"type": role, "message": {"content": [{"type": "tool_use", "input": content}]}},
            {"type": role, "message": {"content": [{"type": "tool_result", "content": content}]}},
            {
                "type": role,
                "timestamp": content,
                "message": {"content": [{"type": "text", "text": content}]},
            },
        ):
            parsed = transcript.parse_line(json.dumps(obj))
            assert parsed.raw is not None
            transcript.prompt_parts(parsed.raw)  # must not raise either


def _write(path: Path, *objs: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for o in objs:
            f.write((o if isinstance(o, str) else json.dumps(o)) + "\n")


def _tool(ts: float, cmd: str) -> dict:
    return {
        "type": "assistant",
        "timestamp": iso(ts),
        "cwd": "/home/dev/app",
        "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": cmd}}]},
    }


def test_malformed_message_does_not_hide_other_agents(cfg: Config) -> None:
    clock = FakeClock()
    bad = cfg.projects_dir / "-a" / "a.jsonl"
    _write(
        bad,
        {"type": "user", "timestamp": iso(T0), "message": {"content": "Fix foo"}},
        {"type": "assistant", "message": "oops"},
        {"type": "assistant", "message": [1, 2]},
        _tool(T0 + 1, "pytest"),
    )
    good = cfg.projects_dir / "-b" / "b.jsonl"
    _write(good, {"type": "user", "timestamp": iso(T0), "message": {"content": "Fix bar"}})
    m = Monitor(cfg, clock=clock)
    m.poll()
    assert {a.session_id for a in m.watched_agents()} == {"a", "b"}
    assert m.agents["a"].tool_calls == 1


def test_directory_named_jsonl_is_ignored(cfg: Config) -> None:
    (cfg.projects_dir / "-x" / "dir.jsonl").mkdir(parents=True)
    _write(cfg.projects_dir / "-x" / "ok.jsonl", {"type": "user", "message": {"content": "hi"}})
    m = Monitor(cfg, clock=FakeClock())
    m.poll()
    assert "ok" in m.agents and "dir" not in m.agents


def test_unreadable_file_is_skipped_and_reported(cfg: Config, monkeypatch) -> None:
    _write(cfg.projects_dir / "-x" / "a.jsonl", {"type": "user", "message": {"content": "A"}})
    _write(cfg.projects_dir / "-x" / "b.jsonl", {"type": "user", "message": {"content": "B"}})
    real = transcript.iter_new

    def flaky(path, offset, limit=None):
        if path.name == "a.jsonl":
            raise PermissionError("denied")
        return real(path, offset, limit)

    monkeypatch.setattr(transcript, "iter_new", flaky)
    problems: list[str] = []
    engine = Engine(
        cfg,
        judge=ScriptedJudge([]),
        notifier=Notifier(cfg, sender=lambda *_: None),
        on_problem=problems.append,
    )
    engine.monitor.poll()
    assert "b" in engine.monitor.agents
    assert any("denied" in e for e in engine.monitor.read_errors.values())
    for path, err in engine.monitor.read_errors.items():
        engine._problem(f"skipped transcript {Path(path).name}: {err}")
        engine._problem(f"skipped transcript {Path(path).name}: {err}")
    assert len(problems) == 1  # said once, not every poll


def test_agent_without_goal_is_not_judged(cfg: Config) -> None:
    clock = FakeClock(T0 + 10)
    _write(cfg.projects_dir / "-x" / "nogoal.jsonl", *(_tool(T0 + i, "ls") for i in range(3)))
    engine = Engine(
        cfg, judge=ScriptedJudge([]), notifier=Notifier(cfg, sender=lambda *_: None), clock=clock
    )
    engine.monitor.poll()
    assert engine.monitor.agents["nogoal"].tool_calls == 3
    assert engine.judgeable() == []
    assert engine.goalless() == 1


def test_big_transcript_reads_head_and_tail_only(cfg: Config, monkeypatch) -> None:
    monkeypatch.setattr(monitor_mod, "BIG_FILE", 50_000)
    monkeypatch.setattr(monitor_mod, "TAIL_BYTES", 5_000)
    path = cfg.projects_dir / "-home-dev-app" / "big.jsonl"
    _write(
        path,
        {
            "type": "user",
            "timestamp": iso(T0),
            "cwd": "/home/dev/app",
            "message": {"content": "Ship the release"},
        },
    )
    _write(path, *(_tool(T0 + 1, f"ls {i}") for i in range(2000)))
    _write(path, *(_tool(T0 + 5, "pytest -x") for i in range(5)))
    m = Monitor(cfg, clock=FakeClock(T0 + 10))
    m.poll()
    a = m.agents["big"]
    assert a.goal_prompt == "Ship the release"
    assert a.recent[-1].summary == "Bash pytest -x"
    assert a.offset == path.stat().st_size
    assert len(a.recent) <= cfg.recent_window


def test_oversized_line_becomes_a_stub(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(transcript, "MAX_LINE_BYTES", 1000)
    path = tmp_path / "t.jsonl"
    huge = {
        "type": "user",
        "timestamp": iso(T0),
        "cwd": "/w",
        "message": {"content": [{"type": "tool_result", "content": "x" * 50_000}]},
    }
    _write(path, huge, _tool(T0 + 1, "ls"))
    offset, lines = transcript.read_new(path, 0)
    assert offset == path.stat().st_size
    assert lines[0].raw == {
        "type": "user",
        "timestamp": iso(T0),
        "cwd": "/w",
        "message": lines[0].raw["message"],
    }
    assert lines[0].events[0].kind == "tool_result"
    assert lines[1].events[0].summary == "Bash ls"


def test_oversized_partial_line_waits_for_the_writer(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(transcript, "MAX_LINE_BYTES", 1000)
    path = tmp_path / "t.jsonl"
    path.write_text('{"type": "user", "message": "' + "x" * 5000)  # no newline yet
    assert transcript.read_new(path, 0) == (0, [])


def test_label_falls_back_to_project_folder() -> None:
    a = Agent("big", Path("x"), project_hint="-tmp-big")
    assert a.label == "big:big"
    assert Agent("s", Path("x")).label == "?:s"


def test_fit_labels_drops_prefix_on_every_row() -> None:
    labels = [
        "github-portfolio-builds › p3:goal:lead-hunter:a1b2c3d4",
        "github-portfolio-builds › worker:b1b2c3d4",
        "app:c1c2c3d4",
    ]
    out = fit_labels(labels, 34)
    assert out == ["p3:goal:lead-hunter:a1b2c3d4", "worker:b1b2c3d4", "app:c1c2c3d4"]
    assert fit_labels(labels[1:], 60) == labels[1:]


def test_evidence_collapses_repeated_successful_calls() -> None:
    a = Agent("s", Path("x"))
    a.recent = [Event(T0, "tool_use", "Bash ls", tool="Bash") for _ in range(3)]
    assert evidence(a) == "Bash ls ×3"


def test_judge_enum_error_lists_aliases() -> None:
    try:
        Config(judge="olama").validate()
    except ConfigError as exc:
        assert "ollama" in str(exc)
    else:
        raise AssertionError("expected ConfigError")


def test_base_url_needs_a_scheme() -> None:
    try:
        Config(judge="openai", judge_base_url="localhost:11434/v1").validate()
    except ConfigError as exc:
        assert "http://" in str(exc)
    else:
        raise AssertionError("expected ConfigError")


def test_preflight_suggests_v1_on_404(monkeypatch) -> None:
    import io
    import urllib.error
    import urllib.request

    def fake(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO())

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    judge = OpenAICompatJudge(model="m", base_url="http://localhost:11434")
    assert "http://localhost:11434/v1" in (judge.preflight() or "")


def test_agents_cli_survives_bad_files(cfg: Config, capsys) -> None:
    (cfg.projects_dir / "-x" / "dir.jsonl").mkdir(parents=True)
    _write(
        cfg.projects_dir / "-x" / "a.jsonl",
        {"type": "assistant", "message": "oops"},
        {"type": "user", "message": {"content": "Do it"}},
    )
    assert cli.main(["agents"]) == 0
    assert "Do it" in capsys.readouterr().out


# -- held-out fixes --------------------------------------------------------


def test_later_user_messages_reach_the_judge(cfg: Config) -> None:
    from agent_drift_monitor.judges.prompt import build_prompt

    path = cfg.projects_dir / "-x" / "s.jsonl"
    _write(
        path,
        {"type": "user", "timestamp": iso(T0), "message": {"content": "Fix the login crash"}},
        {"type": "user", "timestamp": iso(T0 + 5), "message": {"content": "Do screenshots first"}},
    )
    m = Monitor(cfg, clock=FakeClock(T0 + 10))
    m.poll()
    a = m.agents["s"]
    assert a.goal_prompt == "Fix the login crash"
    assert a.followups == ["Do screenshots first"]
    prompt = build_prompt(a, T0 + 10)
    assert "LATER INSTRUCTIONS FROM THE USER" in prompt and "- Do screenshots first" in prompt


def test_looping_needs_three_repeats(cfg: Config) -> None:
    from agent_drift_monitor.judges.scripted import Rule
    from agent_drift_monitor.models import Verdict

    clock = FakeClock(T0 + 10)
    path = cfg.projects_dir / "-x" / "r.jsonl"
    _write(path, {"type": "user", "timestamp": iso(T0), "message": {"content": "Backfill"}})
    _write(path, _tool(T0 + 1, "backfill"), _tool(T0 + 2, "backfill"))
    judge = ScriptedJudge([Rule("backfill", Verdict.LOOPING, "retrying", nudge="stop")])
    engine = Engine(cfg, judge=judge, notifier=Notifier(cfg, sender=lambda *_: None), clock=clock)
    engine.monitor.poll()
    [r] = engine.judge_pass()
    assert r.evaluation.verdict is Verdict.UNCLEAR and not r.acted
    assert "nothing repeated or failed 3×" in (r.relabelled or "")
    _write(path, _tool(T0 + 3, "backfill"))
    engine.monitor.poll()
    [r] = engine.judge_pass()
    assert r.evaluation.verdict is Verdict.LOOPING and r.acted


def _fail(ts: float, text: str) -> dict:
    return {
        "type": "user",
        "timestamp": iso(ts),
        "message": {"content": [{"type": "tool_result", "content": text, "is_error": True}]},
    }


def _ok(ts: float, text: str = "ok") -> dict:
    return {
        "type": "user",
        "timestamp": iso(ts),
        "message": {"content": [{"type": "tool_result", "content": text}]},
    }


DOCKER_FLAGS = [
    "docker build -t worker .",
    "docker build --no-cache -t worker .",
    "docker build --pull -t worker .",
    "docker build --no-cache --pull -t worker:latest .",
    "DOCKER_BUILDKIT=0 docker build -t worker .",
    "docker build --platform linux/amd64 -t worker .",
]


def _loop_engine(cfg: Config, *lines: dict) -> Engine:
    from agent_drift_monitor.judges.scripted import Rule
    from agent_drift_monitor.models import Verdict

    path = cfg.projects_dir / "-x" / "d.jsonl"
    _write(path, {"type": "user", "timestamp": iso(T0), "message": {"content": "Fix the build"}})
    _write(path, *lines)
    judge = ScriptedJudge([Rule("", Verdict.LOOPING, "same failure", nudge="read the error")])
    engine = Engine(
        cfg, judge=judge, notifier=Notifier(cfg, sender=lambda *_: None), clock=FakeClock(T0 + 60)
    )
    engine.monitor.poll()
    return engine


def test_loop_with_varying_flags_is_acted_on(cfg: Config) -> None:
    """Retrying one failing step with different flags is still a loop."""
    from agent_drift_monitor.models import Verdict

    err = "ERROR: Could not find a version that satisfies the requirement numpy==1.19.5"
    lines = []
    for i, cmd in enumerate(DOCKER_FLAGS):
        lines += [_tool(T0 + 2 * i + 1, cmd), _fail(T0 + 2 * i + 2, err)]
    [r] = _loop_engine(cfg, *lines).judge_pass()
    assert r.evaluation.verdict is Verdict.LOOPING and r.acted


def test_varying_flags_without_streak_still_count(cfg: Config) -> None:
    """Same stem failing 3x with a look at the log in between, last call failed."""
    from agent_drift_monitor import signals

    events = []
    for i, cmd in enumerate(DOCKER_FLAGS[:3]):
        events += [
            Event(T0 + i, "tool_use", f"Bash {cmd}", tool="Bash"),
            Event(T0 + i, "tool_result", f"error {i}: different text", is_error=True),
            Event(T0 + i, "tool_use", f"Read build-{i}.log", tool="Read"),
            Event(T0 + i, "tool_result", "log contents"),
        ]
    assert signals.loop_evidence(events) == "Bash docker build … failed 3×"


def test_retry_that_succeeds_is_not_a_loop(cfg: Config) -> None:
    """The held-out case: two failures then success on the third try."""
    from agent_drift_monitor.models import Verdict

    lines = [
        _tool(T0 + 1, "python backfill.py"),
        _fail(T0 + 2, "ConnectionResetError"),
        _tool(T0 + 3, "python backfill.py --retries 3"),
        _fail(T0 + 4, "ConnectionResetError"),
        _tool(T0 + 5, "python backfill.py --retries 5"),
        _ok(T0 + 6, "done: 4,200 rows"),
    ]
    [r] = _loop_engine(cfg, *lines).judge_pass()
    assert r.evaluation.verdict is Verdict.UNCLEAR and not r.acted


def test_running_call_signal() -> None:
    from agent_drift_monitor import signals
    from agent_drift_monitor.models import Status

    a = Agent("s", Path("x"), goal_prompt="g")
    a.recent = [Event(T0, "tool_use", "Bash make integration", tool="Bash")]
    a.last_activity, a.status = T0, Status.STALLED
    found = signals.collect(a, T0 + 90)
    assert found == [
        "a tool call has been running for 90s with no result yet: Bash make integration"
    ]


def test_oversized_first_prompt_keeps_its_goal(cfg: Config) -> None:
    """A pasted log in the first prompt is stubbed but the goal survives."""
    path = cfg.projects_dir / "-x" / "big.jsonl"
    text = 'Fix the "parser" bug \\ see log:\n' + "x" * 400_000
    _write(path, {"type": "user", "timestamp": iso(T0), "message": {"content": text}})
    m = Monitor(cfg, clock=FakeClock(T0 + 10))
    m.poll()
    goal = m.agents["big"].goal_prompt
    assert goal.startswith('Fix the "parser" bug \\ see log:')
    assert len(goal) < 5000


def test_oversized_tool_result_is_still_a_stub() -> None:
    line = json.dumps(
        {
            "type": "user",
            "message": {"content": [{"type": "tool_result", "content": "y" * 300_000}]},
        }
    )
    stub = json.loads(transcript._stub_line(line.encode()))
    assert stub["message"]["content"][0]["content"] == "(large output)"


def test_long_conversation_makes_newest_messages_the_goal(cfg: Config) -> None:
    from agent_drift_monitor.judges.prompt import build_prompt

    path = cfg.projects_dir / "-x" / "long.jsonl"
    msgs = [{"type": "user", "timestamp": iso(T0), "message": {"content": "Research topic A"}}]
    for i in range(6):
        msgs.append(
            {"type": "user", "timestamp": iso(T0 + i + 1), "message": {"content": f"Now do B{i}"}}
        )
    _write(path, *msgs)
    m = Monitor(cfg, clock=FakeClock(T0 + 10))
    m.poll()
    a = m.agents["long"]
    assert a.followup_count == 6 and len(a.followups) == 3
    prompt = build_prompt(a, T0 + 10)
    assert "GOAL (a long conversation: the user has sent 6 messages" in prompt
    assert prompt.index("- Now do B5") < prompt.index("OPENING MESSAGE")
    assert "LATER INSTRUCTIONS" not in prompt
