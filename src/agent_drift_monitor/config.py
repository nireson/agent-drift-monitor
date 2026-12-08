"""Configuration.

Precedence: a TOML file (``$XDG_CONFIG_HOME/agent-drift-monitor/config.toml`` by
default, or ``--config`` / ``DRIFT_MONITOR_CONFIG``), then the defaults below.
Every key is optional.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

APP = "agent-drift-monitor"

JUDGE_BACKENDS = ("claude-cli", "anthropic")
INTERVENE_MODES = ("record", "tmux")


def _xdg(var: str, fallback: str) -> Path:
    return Path(os.environ.get(var) or Path.home() / fallback)


def default_config_path() -> Path:
    env = os.environ.get("DRIFT_MONITOR_CONFIG")
    return Path(env) if env else _xdg("XDG_CONFIG_HOME", ".config") / APP / "config.toml"


def default_state_dir() -> Path:
    env = os.environ.get("DRIFT_MONITOR_STATE")
    return Path(env) if env else _xdg("XDG_STATE_HOME", ".local/state") / APP


def default_claude_home() -> Path:
    env = os.environ.get("CLAUDE_HOME")
    return Path(env) if env else Path.home() / ".claude"


class ConfigError(ValueError):
    pass


@dataclass
class Config:
    # where Claude Code keeps per-project transcripts, and where we keep state
    claude_home: Path = field(default_factory=default_claude_home)
    state_dir: Path = field(default_factory=default_state_dir)

    # cadence (seconds)
    poll_interval: float = 5.0  # cheap transcript scan
    eval_interval: float = 90.0  # judge pass (LLM calls)
    stall_seconds: float = 240.0  # quiet this long mid-task => stalled
    forget_seconds: float = 6 * 3600  # drop agents silent this long

    recent_window: int = 40  # events kept per agent

    # the judge
    judge: str = "claude-cli"  # claude-cli | anthropic
    judge_model: str = "claude-haiku-5-5"
    judge_command: str = "claude"  # binary for the claude-cli backend
    judge_timeout: float = 60.0
    judge_concurrency: int = 4
    min_confidence: float = 0.6  # ignore actionable verdicts below this

    # scope: substring matches against the agent's working directory
    watch_only: list[str] = field(default_factory=list)
    ignore: list[str] = field(default_factory=list)

    # alerts
    notify: bool = True  # desktop notifications (macOS or Linux notify-send)
    alert_cooldown: float = 600.0

    # intervention
    intervene: str = "record"  # record | tmux
    intervene_submit: bool = False  # tmux: press Enter after typing the nudge
    intervene_cooldown: float = 600.0

    @property
    def projects_dir(self) -> Path:
        return self.claude_home / "projects"

    @property
    def status_file(self) -> Path:
        return self.state_dir / "status.json"

    @property
    def interventions_file(self) -> Path:
        return self.state_dir / "interventions.jsonl"

    @property
    def log_file(self) -> Path:
        return self.state_dir / "drift-monitor.log"

    def should_watch(self, cwd: str) -> bool:
        if any(pat in cwd for pat in self.ignore):
            return False
        if self.watch_only:
            return any(pat in cwd for pat in self.watch_only)
        return True

    def validate(self) -> None:
        if self.judge not in JUDGE_BACKENDS:
            raise ConfigError(f"judge must be one of {JUDGE_BACKENDS}, got {self.judge!r}")
        if self.intervene not in INTERVENE_MODES:
            raise ConfigError(f"intervene must be one of {INTERVENE_MODES}, got {self.intervene!r}")
        if self.judge_concurrency < 1:
            raise ConfigError("judge_concurrency must be >= 1")

    def update(self, data: dict[str, Any]) -> None:
        known = {f.name for f in fields(self)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ConfigError(f"unknown config key(s): {', '.join(unknown)}")
        for key, value in data.items():
            if key in ("claude_home", "state_dir"):
                value = Path(value).expanduser()
            setattr(self, key, value)

    @classmethod
    def load(cls, path: Path | None = None) -> Config:
        cfg = cls()
        path = path or default_config_path()
        if path.exists():
            cfg.update(tomllib.loads(path.read_text()))
        cfg.validate()
        return cfg
