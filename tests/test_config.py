from __future__ import annotations

from pathlib import Path

import pytest

from agent_drift_monitor.config import Config, ConfigError


def test_defaults_come_from_environment(tmp_path: Path) -> None:
    cfg = Config.load()
    assert cfg.claude_home == tmp_path / "claude"
    assert cfg.state_dir == tmp_path / "state"
    assert cfg.judge == "claude-cli"
    assert cfg.judge_model == "claude-haiku-5-5"
    assert cfg.projects_dir == tmp_path / "claude" / "projects"


def test_load_toml(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        'judge = "anthropic"\nstall_seconds = 30\nignore = ["/scratch"]\n'
        'state_dir = "~/somewhere"\n'
    )
    cfg = Config.load(path)
    assert cfg.judge == "anthropic"
    assert cfg.stall_seconds == 30
    assert cfg.ignore == ["/scratch"]
    assert cfg.state_dir == Path("~/somewhere").expanduser()


@pytest.mark.parametrize(
    "body", ['judge = "gpt"', 'intervene = "email"', "judge_concurrency = 0", "typo_key = 1"]
)
def test_invalid_config_is_rejected(tmp_path: Path, body: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(body)
    with pytest.raises(ConfigError):
        Config.load(path)


def test_example_config_is_valid() -> None:
    example = Path(__file__).parents[1] / "config.example.toml"
    assert example.exists()
    Config.load(example)


def test_should_watch() -> None:
    cfg = Config(ignore=["/tmp"], watch_only=[])
    assert cfg.should_watch("/home/dev/app")
    assert not cfg.should_watch("/tmp/x")
    cfg.watch_only = ["/work/"]
    assert not cfg.should_watch("/home/dev/app")
    assert cfg.should_watch("/work/app")
