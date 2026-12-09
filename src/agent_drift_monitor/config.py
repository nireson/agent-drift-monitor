"""Configuration.

Precedence: a TOML file (``$XDG_CONFIG_HOME/agent-drift-monitor/config.toml`` by
default, or ``--config`` / ``DRIFT_MONITOR_CONFIG``), then the defaults below.
Every key is optional.
"""

from __future__ import annotations

import os
import tomllib
import typing
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

APP = "agent-drift-monitor"

JUDGE_BACKENDS = ("claude-cli", "anthropic", "openai")
#: Friendly aliases accepted for ``judge``.
JUDGE_ALIASES = {"ollama": "openai", "openai-compat": "openai"}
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
    judge: str = "claude-cli"  # claude-cli | anthropic | openai (alias: ollama)
    judge_model: str = "claude-haiku-5-5"
    judge_command: str = "claude"  # binary for the claude-cli backend
    judge_base_url: str = "http://localhost:11434/v1"  # openai backend (Ollama by default)
    judge_api_key_env: str = ""  # env var with a key (openai: bearer; anthropic: overrides SDK)
    judge_reasoning_effort: str = "none"  # openai backend: "" to omit the parameter
    judge_timeout: float = 180.0  # local models on a busy machine can take minutes
    judge_concurrency: int = 4
    min_confidence: float = 0.6  # ignore actionable verdicts below this
    min_tool_calls: int = 2  # don't judge an agent until it has made this many tool calls
    confirm_passes: int = 1  # actionable verdicts in a row needed before alerting/nudging
    judge_max_idle: float = 1800.0  # don't judge agents quiet longer than this (seconds)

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
        self.judge = JUDGE_ALIASES.get(self.judge, self.judge)
        if self.judge not in JUDGE_BACKENDS:
            names = ", ".join(JUDGE_BACKENDS + tuple(JUDGE_ALIASES))
            raise ConfigError(f"judge must be one of {names}; got {self.judge!r}")
        if not self.judge_base_url.startswith(("http://", "https://")):
            raise ConfigError(
                f"judge_base_url must start with http:// or https://, got {self.judge_base_url!r}"
            )
        if self.intervene not in INTERVENE_MODES:
            raise ConfigError(f"intervene must be one of {INTERVENE_MODES}, got {self.intervene!r}")
        if self.judge_concurrency < 1:
            raise ConfigError("judge_concurrency must be >= 1")
        if self.confirm_passes < 1:
            raise ConfigError("confirm_passes must be >= 1")
        if self.min_tool_calls < 0:
            raise ConfigError("min_tool_calls must be >= 0")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ConfigError(f"min_confidence must be between 0 and 1, got {self.min_confidence}")
        for name in (
            "poll_interval",
            "eval_interval",
            "stall_seconds",
            "forget_seconds",
            "judge_timeout",
            "judge_max_idle",
        ):
            if getattr(self, name) <= 0:
                raise ConfigError(f"{name} must be > 0, got {getattr(self, name)}")

    def update(self, data: dict[str, Any]) -> None:
        hints = typing.get_type_hints(type(self))
        known = {f.name for f in fields(self)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ConfigError(f"unknown config key(s): {', '.join(unknown)}")
        for key, value in data.items():
            setattr(self, key, _coerce(key, value, hints[key]))

    @classmethod
    def load(cls, path: Path | None = None) -> Config:
        """Load ``path``, or the default location.

        A missing file is only fine for the implicit default
        (``~/.config/...``). A path the user named, with ``--config`` or
        ``DRIFT_MONITOR_CONFIG``, must exist: silently running on defaults
        could send judge calls somewhere the user did not intend.
        """
        cfg = cls()
        explicit = path is not None or bool(os.environ.get("DRIFT_MONITOR_CONFIG"))
        path = path or default_config_path()
        if path.exists():
            cfg.update(tomllib.loads(path.read_text()))
        elif explicit:
            raise ConfigError(f"{path} not found")
        cfg.validate()
        return cfg


def _coerce(key: str, value: Any, hint: Any) -> Any:
    """Check a TOML value against the field's type. Ints are accepted for floats."""
    if hint is Path:
        if not isinstance(value, str):
            raise ConfigError(f"{key} must be a path string, got {value!r}")
        return Path(value).expanduser()
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{key} must be true or false, got {value!r}")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"{key} must be a number, got {value!r}")
        return float(value)
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{key} must be an integer, got {value!r}")
        return value
    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"{key} must be a string, got {value!r}")
        return value
    if typing.get_origin(hint) is list:
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ConfigError(f"{key} must be a list of strings, got {value!r}")
        return list(value)
    return value  # pragma: no cover - every field type is handled above
