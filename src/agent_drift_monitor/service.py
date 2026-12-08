"""Run ``drift-monitor watch`` as a per-user background service.

* macOS: a launchd LaunchAgent in ``~/Library/LaunchAgents``.
* Linux: a systemd user unit in ``~/.config/systemd/user``.

Both are optional. Service managers start processes with a minimal PATH, which
is the usual reason a background job cannot find ``claude`` or ``tmux``. The
service gets a small PATH: the system directories plus only the directories
that hold the tools it needs, as found from the shell that runs
``install-service``. The resolved ``claude_home`` and ``state_dir`` are written
in too, so the service and ``drift-monitor status`` agree on where state lives.
"""

from __future__ import annotations

import os
import plistlib
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Config

LABEL = "io.github.agent-drift-monitor"
UNIT = "agent-drift-monitor.service"


class ServiceError(RuntimeError):
    pass


def program_arguments(config_file: Path | None) -> list[str]:
    exe = shutil.which("drift-monitor")
    argv = [exe] if exe else [sys.executable, "-m", "agent_drift_monitor"]
    if config_file:
        argv += ["--config", str(config_file)]
    return [*argv, "watch"]


SYSTEM_PATH = ("/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin")


def service_path(cfg: Config) -> str:
    """System dirs plus the dirs of the tools the service runs, nothing else."""
    dirs: list[str] = []
    for tool in (cfg.judge_command, "tmux", "drift-monitor"):
        if found := shutil.which(tool):
            parent = str(Path(found).parent)
            if parent not in dirs and parent not in SYSTEM_PATH:
                dirs.append(parent)
    return ":".join([*dirs, *SYSTEM_PATH])


def service_env(cfg: Config) -> dict[str, str]:
    return {
        "PATH": service_path(cfg),
        "CLAUDE_HOME": str(cfg.claude_home),
        "DRIFT_MONITOR_STATE": str(cfg.state_dir),
    }


@dataclass
class ServiceFile:
    path: Path
    content: bytes


def launchd_plist(cfg: Config, config_file: Path | None) -> dict[str, Any]:
    return {
        "Label": LABEL,
        "ProgramArguments": program_arguments(config_file),
        "EnvironmentVariables": service_env(cfg),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ProcessType": "Background",
        "StandardOutPath": str(cfg.state_dir / "service.out.log"),
        "StandardErrorPath": str(cfg.state_dir / "service.err.log"),
    }


def systemd_unit(cfg: Config, config_file: Path | None) -> str:
    env = "".join(f"Environment={shlex.quote(f'{k}={v}')}\n" for k, v in service_env(cfg).items())
    return (
        "[Unit]\n"
        "Description=agent-drift-monitor: supervise Claude Code sessions\n\n"
        "[Service]\n"
        f"ExecStart={shlex.join(program_arguments(config_file))}\n"
        f"{env}"
        "Restart=on-failure\n"
        "RestartSec=10\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def render(cfg: Config, config_file: Path | None, platform: str = sys.platform) -> ServiceFile:
    if platform == "darwin":
        path = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
        return ServiceFile(path, plistlib.dumps(launchd_plist(cfg, config_file)))
    if platform.startswith("linux"):
        config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        return ServiceFile(
            config_home / "systemd" / "user" / UNIT, systemd_unit(cfg, config_file).encode()
        )
    raise ServiceError(f"no service backend for platform {platform!r}")


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True)


def install(cfg: Config, config_file: Path | None) -> Path:
    svc = render(cfg, config_file)
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    svc.path.parent.mkdir(parents=True, exist_ok=True)
    svc.path.write_bytes(svc.content)
    if sys.platform == "darwin":
        _run(["launchctl", "unload", str(svc.path)])
        proc = _run(["launchctl", "load", str(svc.path)])
    else:
        _run(["systemctl", "--user", "daemon-reload"])
        proc = _run(["systemctl", "--user", "enable", "--now", UNIT])
    if proc.returncode != 0:
        raise ServiceError(proc.stderr.strip() or "service manager refused to load the service")
    return svc.path


def uninstall(cfg: Config) -> bool:
    svc = render(cfg, None)
    if not svc.path.exists():
        return False
    if sys.platform == "darwin":
        _run(["launchctl", "unload", str(svc.path)])
    else:
        _run(["systemctl", "--user", "disable", "--now", UNIT])
    svc.path.unlink()
    if sys.platform != "darwin":
        _run(["systemctl", "--user", "daemon-reload"])
    return True


def status() -> str:
    if sys.platform == "darwin":
        proc = _run(["launchctl", "list"])
        for line in proc.stdout.splitlines():
            if LABEL in line:
                pid = line.split("\t")[0]
                return f"loaded (pid {pid})" if pid not in ("-", "") else "loaded, not running"
        return "not installed"
    if shutil.which("systemctl"):
        proc = _run(["systemctl", "--user", "is-active", UNIT])
        return proc.stdout.strip() or "unknown"
    return "unsupported on this platform"
