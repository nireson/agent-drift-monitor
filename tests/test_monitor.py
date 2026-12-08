from __future__ import annotations

import shutil

from agent_drift_monitor.config import Config
from agent_drift_monitor.judges.prompt import SELF_EVAL_MARKER
from agent_drift_monitor.models import Status
from agent_drift_monitor.monitor import Monitor
from conftest import FIXTURES, T0, FakeClock


def test_discovers_fixture_session(cfg: Config) -> None:
    project = cfg.projects_dir / "-home-dev-projects-billing-api"
    project.mkdir()
    shutil.copy(FIXTURES / "drifting_session.jsonl", project / "0f1e2d3c.jsonl")
    mon = Monitor(cfg, clock=FakeClock(T0 + 40))
    changes = mon.poll()
    agent = mon.agents["0f1e2d3c"]
    assert len(changes["0f1e2d3c"]) == 10
    assert agent.cwd == "/home/dev/projects/billing-api"
    assert agent.git_branch == "fix/tax-rounding"
    assert agent.goal.startswith("Fix the failing test")
    assert agent.label == "billing-api:0f1e2d3c"
    assert agent.status is Status.ACTIVE
    assert not agent.is_subagent


def test_tails_incrementally(cfg: Config, clock: FakeClock, writer_factory) -> None:
    w = writer_factory()
    w.user("Build the thing", T0)
    mon = Monitor(cfg, clock=clock)
    assert len(mon.poll()[w.session_id]) == 1
    assert mon.poll() == {}  # nothing new
    w.tool("Bash", {"command": "make"}, "ok", T0 + 5)
    assert [e.kind for e in mon.poll()[w.session_id]] == ["tool_use", "tool_result"]
    assert mon.agents[w.session_id].last_activity == T0 + 6


def test_truncated_transcript_is_reread(cfg: Config, clock: FakeClock, writer_factory) -> None:
    w = writer_factory()
    w.user("first goal", T0)
    w.say("working on it", T0 + 1)
    mon = Monitor(cfg, clock=clock)
    mon.poll()
    w.path.write_text("")
    w.user("x", T0 + 2)
    assert mon.poll()[w.session_id][0].summary == "x"


def test_status_transitions(cfg: Config, writer_factory) -> None:
    cfg.stall_seconds = 60
    clock = FakeClock(T0)
    working = writer_factory("/home/dev/a")
    working.user("goal", T0)
    working.tool("Bash", {"command": "sleep"}, "...", T0)
    talking = writer_factory("/home/dev/b")
    talking.user("goal", T0)
    talking.say("Done, anything else?", T0)
    mon = Monitor(cfg, clock=clock)
    mon.poll()
    assert mon.agents[working.session_id].status is Status.ACTIVE
    clock.now = T0 + 120
    mon.poll()
    assert mon.agents[working.session_id].status is Status.STALLED
    assert mon.agents[talking.session_id].status is Status.IDLE


def test_forgets_silent_agents(cfg: Config, writer_factory) -> None:
    cfg.forget_seconds = 100
    clock = FakeClock(T0)
    w = writer_factory()
    w.user("goal", T0)
    mon = Monitor(cfg, clock=clock)
    mon.poll()
    clock.now = T0 + 101
    mon.poll()
    assert w.session_id not in mon.agents


def test_subagent_and_judge_sessions(cfg: Config, clock: FakeClock, writer_factory) -> None:
    sub = writer_factory("/home/dev/a", sidechain=True)
    sub.user("Research the API", T0)
    judge = writer_factory("/home/dev/b")
    judge.user(f"{SELF_EVAL_MARKER}\nGOAL: whatever", T0)
    mon = Monitor(cfg, clock=clock)
    mon.poll()
    assert mon.agents[sub.session_id].is_subagent
    watched = {a.session_id for a in mon.watched_agents()}
    assert watched == {sub.session_id}


def test_scope_filters(cfg: Config, clock: FakeClock, writer_factory) -> None:
    for name in ("alpha", "beta", "gamma"):
        writer_factory(f"/home/dev/{name}").user("goal", T0)
    mon = Monitor(cfg, clock=clock)
    mon.poll()
    cfg.ignore = ["/beta"]
    assert {a.cwd for a in mon.watched_agents()} == {"/home/dev/alpha", "/home/dev/gamma"}
    cfg.watch_only = ["alpha"]
    assert [a.cwd for a in mon.watched_agents()] == ["/home/dev/alpha"]


def test_missing_projects_dir(tmp_path) -> None:
    cfg = Config(claude_home=tmp_path / "nope", state_dir=tmp_path / "state")
    assert Monitor(cfg).poll() == {}


def test_finds_nested_subagent_and_workflow_transcripts(
    cfg: Config, clock: FakeClock, writer_factory
) -> None:
    """Current Claude Code layout: <project>/<session>/subagents/[workflows/wf_*/]agent-*.jsonl."""
    parent = writer_factory("/home/dev/projects/app", session_id="aaaa1111-0000")
    parent.user("Ship the release notes", T0)
    session_dir = parent.path.parent / parent.session_id

    sub = writer_factory("/home/dev/projects/app", session_id="agent-b2c3d4e5f6")
    sub.user("Summarise the changelog", T0)
    nested = session_dir / "subagents" / f"{sub.session_id}.jsonl"
    nested.parent.mkdir(parents=True)
    sub.path.rename(nested)

    wf = writer_factory("/home/dev/projects/app", session_id="agent-c9d8e7f6a5")
    wf.user("Check links in the docs", T0)
    deep = session_dir / "subagents" / "workflows" / "wf_01" / f"{wf.session_id}.jsonl"
    deep.parent.mkdir(parents=True)
    wf.path.rename(deep)

    (cfg.projects_dir / "journal.jsonl").write_text('{"not": "a transcript"}\n')

    mon = Monitor(cfg, clock=clock)
    mon.poll()
    by_id = {a.session_id: a for a in mon.watched_agents()}
    assert set(by_id) == {"aaaa1111-0000", "agent-b2c3d4e5f6", "agent-c9d8e7f6a5"}
    assert not by_id["aaaa1111-0000"].is_subagent
    assert by_id["agent-b2c3d4e5f6"].is_subagent
    assert by_id["agent-c9d8e7f6a5"].is_subagent
    assert by_id["agent-b2c3d4e5f6"].label == "app:b2c3d4e5"
    assert by_id["agent-c9d8e7f6a5"].goal == "Check links in the docs"


def test_unreadable_transcripts_are_hidden(cfg: Config, clock: FakeClock, writer_factory) -> None:
    good = writer_factory()
    good.user("Do the work", T0)
    project = good.path.parent
    (project / "empty.jsonl").write_text("")
    (project / "garbage.jsonl").write_bytes(b"\x00\xffnot json\n")
    mon = Monitor(cfg, clock=clock)
    mon.poll()
    assert [a.session_id for a in mon.watched_agents()] == [good.session_id]
    assert mon.unreadable() == 2
