from __future__ import annotations

import plistlib
from pathlib import Path

import pytest

from agent_drift_monitor import service
from agent_drift_monitor.config import Config


def test_launchd_plist(cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    fake = tools / "claude"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:/opt/personal/bin:/usr/bin")
    svc = service.render(cfg, Path("/etc/drift.toml"), platform="darwin")
    assert svc.path.name == f"{service.LABEL}.plist"
    plist = plistlib.loads(svc.content)
    assert plist["ProgramArguments"][-3:] == ["--config", "/etc/drift.toml", "watch"]
    env = plist["EnvironmentVariables"]
    assert env["PATH"].split(":")[0] == str(tools)
    assert "/opt/personal/bin" not in env["PATH"]  # only dirs that hold needed tools
    assert env["CLAUDE_HOME"] == str(cfg.claude_home)
    assert env["DRIFT_MONITOR_STATE"] == str(cfg.state_dir)
    assert plist["KeepAlive"] is True


def test_systemd_unit(cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    svc = service.render(cfg, None, platform="linux")
    assert svc.path == tmp_path / "xdg" / "systemd" / "user" / service.UNIT
    unit = svc.content.decode()
    assert "ExecStart=" in unit and unit.split("ExecStart=")[1].split("\n")[0].endswith(" watch")
    assert "WantedBy=default.target" in unit
    assert f"DRIFT_MONITOR_STATE={cfg.state_dir}" in unit


def test_unsupported_platform(cfg: Config) -> None:
    with pytest.raises(service.ServiceError):
        service.render(cfg, None, platform="win32")
