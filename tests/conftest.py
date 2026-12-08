"""Shared fixtures. Every test runs against a throwaway CLAUDE_HOME and state dir."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_drift_monitor.config import Config
from agent_drift_monitor.synthetic import TranscriptWriter

T0 = 1_768_464_000.0

FIXTURES = Path(__file__).parent / "fixtures"


class FakeClock:
    def __init__(self, now: float = T0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDE_HOME", str(tmp_path / "claude"))
    monkeypatch.setenv("DRIFT_MONITOR_STATE", str(tmp_path / "state"))
    # No explicit config: the implicit default location is allowed to be missing.
    monkeypatch.delenv("DRIFT_MONITOR_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    c = Config(claude_home=tmp_path / "claude", state_dir=tmp_path / "state")
    c.projects_dir.mkdir(parents=True)
    c.notify = False
    return c


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def writer_factory(cfg: Config):
    def make(cwd: str = "/home/dev/projects/app", **kw) -> TranscriptWriter:
        return TranscriptWriter(cfg.projects_dir, cwd, **kw)

    return make
