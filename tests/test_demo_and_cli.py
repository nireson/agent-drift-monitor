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
    }
    nudged = [r["label"].split(":")[0] for r in read_interventions(engine.cfg.interventions_file)]
    assert nudged == ["billing-api", "docs-site", "weekly-report", "docs-site"]
    output = "\n".join(lines)
    assert "drifting" in output and "nudge held back" in output


def test_cli_demo_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["demo", "--fast"]) == 0
    out = capsys.readouterr().out
    assert "judge=scripted" in out and "interventions (4 shown" in out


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
