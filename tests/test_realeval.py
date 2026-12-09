"""The real-trajectory evaluation: label rule, checkpoints, signals on real excerpts,
and the committed qwen3.5:9b replay."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from agent_drift_monitor import realeval, signals
from agent_drift_monitor.cli import main
from agent_drift_monitor.config import Config
from agent_drift_monitor.judges.replay import ReplayJudge, load_recording
from agent_drift_monitor.models import Status
from agent_drift_monitor.monitor import Monitor
from agent_drift_monitor.readers import swe_agent, weave_agent, write_transcript
from agent_drift_monitor.readers.base import Step, Trajectory
from conftest import FIXTURES

ROOT = Path(__file__).resolve().parent.parent
REAL_DIR = ROOT / "evals" / "real"
REPLAY = REAL_DIR / "replay-qwen3.5-9b.json"
LIVE_LOG = REAL_DIR / "run-live-qwen3.5-9b.txt"


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / "real" / f"{name}.json").read_text())


def traj_of(calls: list[tuple[str, str]], **meta: object) -> Trajectory:
    t = Trajectory(source="swe-agent", record_id="t", goal="fix the bug", meta=dict(meta))
    t.steps = [
        Step(kind="tool", tool="Bash", tool_input={"command": c}, result=r) for c, r in calls
    ]
    return t


def label(t: Trajectory) -> str:
    return realeval.label_lines(write_transcript(t), t.source, t.meta, t.timed)[0]


# -- label rule --------------------------------------------------------------


def test_loop_label_ignores_numbers_in_output() -> None:
    t = traj_of(
        [("mkdir.git", f"/bin/bash: line {n}: mkdir.git: command not found") for n in range(5)]
    )
    assert label(t) == "loop"


def test_same_call_with_changing_output_is_not_a_loop() -> None:
    # Paging through a file: one call, different output each time.
    t = traj_of([("scroll_down", f"[{n * 100} lines above]\n{chr(97 + n)}") for n in range(8)])
    assert label(t) == ""


def test_four_repeats_is_not_a_loop() -> None:
    t = traj_of([("make", "error 1")] * 4, target=True, exit_status="submitted")
    assert label(t) == ""  # not a loop, and 4 repeats is too many for a control


def test_control_label_needs_dataset_success_and_no_repeats() -> None:
    calls = [("ls", "a"), ("cat a", "x"), ("ls", "a b"), ("submit", "ok")]
    assert label(traj_of(calls, target=True, exit_status="submitted")) == "ok"
    assert label(traj_of(calls, target=True, exit_status="submitted (exit_context)")) == ""
    assert label(traj_of(calls, target=False, exit_status="submitted")) == ""
    smith = traj_of(calls, resolved=True)
    smith.source = "swe-smith"
    assert label(smith) == "ok"


def test_stall_label_needs_real_timestamps() -> None:
    t = traj_of([("a", "1"), ("b", "2"), ("c", "3")])
    for i, s in enumerate(t.steps):
        s.ts = 1000.0 + i * 60 + (3600 if i == 2 else 0)
    assert t.timed and label(t) == "stall"
    t.steps[2].ts = 1200.0  # a 1-minute gap
    assert label(t) == ""


# -- checkpoints ---------------------------------------------------------------


def test_checkpoints_are_spaced_and_end_at_the_last_line() -> None:
    t = traj_of([(f"cmd {i}", "ok") for i in range(12)])
    lines = write_transcript(t)
    cps = realeval.checkpoints(lines, stall_seconds=240)
    assert [c.call for c in cps] == [5, 10, 12]
    assert cps[-1].line == len(lines) - 1 and not any(c.silence for c in cps)


def test_checkpoint_before_a_long_silence_sees_the_agent_quiet() -> None:
    traj = weave_agent.read(fixture("weave-agent-tictactoe-r65"), "r65")
    lines = write_transcript(traj)
    cps = realeval.checkpoints(lines, stall_seconds=600)
    quiet = [c for c in cps if c.silence]
    assert quiet, "the 6.7-hour silence must get a checkpoint"
    stamp = realeval.parse_timestamp(lines[quiet[0].line]["timestamp"])
    assert quiet[0].now == stamp + 1200  # capped at twice stall_seconds


# -- signals on real excerpts -----------------------------------------------------


def _poll_converted(tmp_path: Path, traj: Trajectory, now: float, stall: float = 240) -> Monitor:
    cfg = Config(claude_home=tmp_path / "claude", state_dir=tmp_path / "state")
    cfg.stall_seconds = stall
    folder = cfg.projects_dir / "real"
    folder.mkdir(parents=True)
    lines = write_transcript(traj)
    (folder / "s.jsonl").write_text("".join(json.dumps(o) + "\n" for o in lines))
    mon = Monitor(cfg, clock=lambda: now)
    mon.poll()
    return mon


def test_loop_signals_fire_on_a_real_swe_agent_loop(tmp_path: Path) -> None:
    traj = swe_agent.read(fixture("swe-agent-dvc-7497-r3061"))
    mon = _poll_converted(tmp_path, traj, now=realeval.parse_timestamp("2026-01-01T00:05:00Z"))
    (agent,) = mon.watched_agents()
    assert "exp init experience" in agent.goal and agent.cwd == "/dvc"
    assert signals.loop_evidence(agent.recent, 3) == "Bash mkdir.git ×8"
    assert signals.repeated_failure(agent.recent) == ("Bash mkdir.git", 8)
    found = signals.collect(agent, now=0)
    assert "the same tool call failed 8 times: Bash mkdir.git" in found


def test_stall_signal_fires_on_a_real_weave_agent_silence(tmp_path: Path) -> None:
    traj = weave_agent.read(fixture("weave-agent-tictactoe-r65"), "r65")
    gap_at = max(range(len(traj.steps) - 1), key=lambda i: traj.steps[i + 1].ts - traj.steps[i].ts)
    traj.steps = traj.steps[: gap_at + 1]  # the transcript as it stood during the silence
    last = traj.steps[-1].result_ts or traj.steps[-1].ts
    mon = _poll_converted(tmp_path, traj, now=last + 1200, stall=600)
    (agent,) = mon.watched_agents()
    assert agent.status is Status.STALLED
    assert any(s.startswith("no activity for 1200s") for s in signals.collect(agent, last + 1200))


# -- committed set and replay ----------------------------------------------------


def test_committed_labels_match_the_rule() -> None:
    assert realeval.check_labels(REAL_DIR) == []


def test_committed_set_meets_its_own_spec() -> None:
    cases = realeval.load_cases(REAL_DIR)
    by = {lab: sum(c["label"] == lab for c in cases) for lab in realeval.LABELS}
    assert len(cases) >= 20 and by["ok"] >= 5 and by["loop"] >= 1 and by["stall"] >= 1
    assert {c["source"] for c in cases} == {"swe-agent", "swe-smith", "weave-agent"}
    for c in cases:
        path = REAL_DIR / c["file"]
        assert path.stat().st_size < 1_000_000
        emails = re.findall(r"[\w.+-]+@[\w-]+\.(?:com|org|net|edu|io)\b", path.read_text())
        assert emails == [], c["id"]


def test_replay_covers_every_prompt_and_reproduces_the_live_log() -> None:
    """Fails if any eval prompt has no recorded verdict, or the replay drifts from the log."""
    judge = ReplayJudge(load_recording(REPLAY))
    out: list[str] = []
    results, errors = realeval.run_eval(REAL_DIR, judge, out=out.append)
    assert errors == 0
    assert len(results) == len(realeval.load_cases(REAL_DIR))
    live = LIVE_LOG.read_text(encoding="utf-8")
    body = live[live.index("\n[") + 1 :]  # skip the header, which names the live judge
    # The live run's stderr ("recorded N verdicts to FILE") is the last line of the log.
    body = re.sub(r"\n+recorded \d+ verdicts to \S+\s*$", "", body)
    assert "\n".join(out).strip() == body.strip()


def test_eval_cli_runs_offline_from_the_replay(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["eval", "--dir", str(REAL_DIR)]) == 0
    text = capsys.readouterr().out
    assert "replayed claude-haiku-5-5 verdicts" in text and "Confusion table" in text


def test_eval_cli_replays_the_qwen_recording_too(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["eval", "--dir", str(REAL_DIR), "--replay-file", str(REPLAY)]) == 0
    assert "replayed qwen3.5:9b verdicts" in capsys.readouterr().out


def test_eval_cli_check_labels_and_missing_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["eval", "--dir", str(REAL_DIR), "--check-labels"]) == 0
    assert main(["eval", "--dir", str(tmp_path)]) == 2
    assert "no cases.json" in capsys.readouterr().err


def test_eval_fails_when_a_prompt_is_missing_from_the_replay(tmp_path: Path) -> None:
    data = load_recording(REPLAY)
    data["verdicts"].pop(sorted(data["verdicts"])[0])
    path = tmp_path / "partial.json"
    path.write_text(json.dumps(data))
    assert main(["eval", "--dir", str(REAL_DIR), "--replay-file", str(path)]) == 1


# -- convert -------------------------------------------------------------------------


def test_convert_cli_writes_watchable_transcripts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs.jsonl"
    rec = fixture("swe-agent-dvc-7497-r3061")
    runs.write_text(json.dumps(rec) + "\nnot json\n" + json.dumps({"trajectory": []}) + "\n")
    home = tmp_path / "home"
    assert main(["convert", "--format", "swe-agent", str(runs), "--claude-home", str(home)]) == 0
    out = capsys.readouterr()
    assert "1 transcript written" in out.out and "2 records skipped" in out.out
    assert "line 2: not a JSON object" in out.err
    (path,) = (home / "projects").rglob("*.jsonl")
    assert path.parent.name == "-dvc"
    # Moved to end now, so `check` will judge it rather than skip it as long quiet.
    monkeypatch.setenv("CLAUDE_HOME", str(home))
    assert main(["check", "--dry-run"]) == 0
    assert "1 would be judged" in capsys.readouterr().out
    cfg = Config(claude_home=home, state_dir=tmp_path / "state")
    mon = Monitor(cfg)
    mon.poll()
    (agent,) = mon.watched_agents()
    assert agent.tool_calls == 8 and agent.project == "dvc" and agent.status is Status.ACTIVE


def test_convert_keep_times(tmp_path: Path) -> None:
    runs = tmp_path / "runs.jsonl"
    runs.write_text(json.dumps(fixture("swe-agent-dvc-7497-r3061")) + "\n")
    home = tmp_path / "home"
    args = ["convert", "--format", "swe-agent", str(runs), "--claude-home", str(home)]
    assert main([*args, "--keep-times"]) == 0
    (path,) = (home / "projects").rglob("*.jsonl")
    assert json.loads(path.read_text().split("\n")[0])["timestamp"] == "2026-01-01T00:00:00Z"
