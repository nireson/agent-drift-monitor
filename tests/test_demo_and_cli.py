from __future__ import annotations

import time
from pathlib import Path

import pytest

from agent_drift_monitor import cli
from agent_drift_monitor.demo import run_demo
from agent_drift_monitor.intervention import read_interventions
from agent_drift_monitor.models import Verdict


def test_demo_flags_each_problem_agent(tmp_path: Path) -> None:
    lines: list[str] = []
    engine = run_demo(delay=0, root=tmp_path, out=lines.append)
    verdicts = {
        a.label.split(":")[0]: a.last_eval.verdict
        for a in engine.monitor.agents.values()
        if a.last_eval
    }
    assert verdicts == {
        "billing-api": Verdict.DONE,  # drifted, then recovered
        "docs-site": Verdict.LOOPING,
        "crm-tools": Verdict.DONE,
        "weekly-report": Verdict.STUCK,
        "auth-service": Verdict.DONE,  # explored widely, never flagged
    }
    nudged = [r["label"].split(":")[0] for r in read_interventions(engine.cfg.interventions_file)]
    assert nudged == ["billing-api", "docs-site", "weekly-report", "docs-site"]
    output = "\n".join(lines)
    assert "drifting" in output and "still drifting (nudged)" in output
    assert "nothing new to judge" not in output and "t+  0s" not in output
    assert "back on task after flag" in output  # recorded nudges caused nothing
    assert "nudge #2, cooldown elapsed" in output
    assert "×3, failed each time" in output
    assert "3 flagged" in output and "first flag at t+90s" in output


def test_cli_demo_scripted_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["demo", "--fast", "--judge", "scripted"]) == 0
    out = capsys.readouterr().out
    assert "judge: scripted" in out and "4 nudges" in out and "judge calls" in out


@pytest.mark.parametrize("scenario", ["main", "holdout"])
def test_cli_demo_replay_covers_every_prompt(scenario: str, capsys) -> None:
    """The bundled recording must answer every prompt the demo makes.

    If this fails, the scenario or the prompt changed: re-record with
    ``drift-monitor demo --judge ollama --scenario X --record FILE``.
    """
    assert cli.main(["demo", "--fast", "--scenario", scenario]) == 0
    out = capsys.readouterr().out
    assert "replayed from a recorded run" in out
    assert "judge failed" not in out and "failed)" not in out
    assert "vs intended verdicts" in out


def test_cli_demo_reports_judge_failures(tmp_path: Path, capsys) -> None:
    conf = tmp_path / "x.toml"
    conf.write_text('judge_command = "/nonexistent/claude"\n')
    assert cli.main(["--config", str(conf), "demo", "--judge", "claude-cli", "--fast"]) == 1
    out = capsys.readouterr().out
    assert "judge failed" in out and "could not run" in out
    assert out.count("judge failed") == 1  # five identical failures, one block
    assert "Every judge call failed" in out


def test_cli_missing_explicit_config(tmp_path: Path, capsys) -> None:
    assert cli.main(["--config", str(tmp_path / "nope.toml"), "doctor"]) == 2
    assert "not found" in capsys.readouterr().err


def test_cli_status_without_snapshot(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["status"]) == 1
    assert "No status snapshot" in capsys.readouterr().out


def test_cli_agents_and_interventions(writer_factory, capsys: pytest.CaptureFixture[str]) -> None:
    w = writer_factory("/home/dev/projects/site")
    w.user("Ship the landing page", time.time())  # the CLI reads the real clock
    assert cli.main(["agents"]) == 0
    out = capsys.readouterr().out
    assert "site:" in out and "Ship the landing page" in out
    assert cli.main(["interventions"]) == 0
    assert "No interventions" in capsys.readouterr().out


def test_cli_install_service_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["install-service", "--dry-run"]) == 0
    assert "watch" in capsys.readouterr().out


def test_cli_bad_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text('judge = "nope"')
    assert cli.main(["--config", str(bad), "agents"]) == 2
    assert "config error" in capsys.readouterr().err
