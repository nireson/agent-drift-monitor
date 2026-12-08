"""drift-monitor: supervise every Claude Code session on this machine."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from . import __version__
from .config import JUDGE_BACKENDS, Config, ConfigError, default_config_path
from .dashboard import fmt_age, render_interventions, render_status, use_color
from .intervention import read_interventions
from .monitor import Monitor

Command = Callable[[Config, argparse.Namespace], int]


def _setup_logging(cfg: Config, verbose: bool) -> None:
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.FileHandler(cfg.log_file)]
    if verbose:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers
    )


def cmd_watch(cfg: Config, args: argparse.Namespace) -> int:
    from .engine import Engine

    _setup_logging(cfg, args.verbose)
    print(f"watching  {cfg.projects_dir}")
    print(f"judge     {cfg.judge} ({cfg.judge_model}), every {int(cfg.eval_interval)}s")
    print(f"status    {cfg.status_file}")
    print(f"log       {cfg.log_file}")
    print("Ctrl-C to stop.\n")
    Engine(cfg).run()
    return 0


def cmd_status(cfg: Config, args: argparse.Namespace) -> int:
    if not cfg.status_file.exists():
        print("No status snapshot yet. Start the supervisor with: drift-monitor watch")
        return 1
    snap = json.loads(cfg.status_file.read_text())
    print(render_status(snap, verbose=args.verbose, color=use_color()))
    return 0


def cmd_agents(cfg: Config, args: argparse.Namespace) -> int:
    monitor = Monitor(cfg)
    monitor.poll()
    agents = monitor.watched_agents()
    if not agents:
        print(f"No agent transcripts found under {cfg.projects_dir}")
        return 0
    for a in agents:
        kind = "sub-agent" if a.is_subagent else "session"
        print(f"{a.label:<28} {a.status.value:<8} idle {fmt_age(a.idle_seconds()):<6} {kind}")
        print(f"    goal: {a.goal[:100]}")
    return 0


def cmd_interventions(cfg: Config, args: argparse.Namespace) -> int:
    rows = read_interventions(cfg.interventions_file, limit=args.limit)
    print(render_interventions(rows, verbose=args.verbose))
    return 0


def cmd_demo(cfg: Config, args: argparse.Namespace) -> int:
    from .demo import run_demo
    from .judges import AnthropicJudge, ClaudeCliJudge, Judge

    model = args.model or cfg.judge_model
    judge: Judge | None = None
    if args.judge == "claude-cli":
        judge = ClaudeCliJudge(model=model, command=cfg.judge_command, timeout=cfg.judge_timeout)
    elif args.judge == "anthropic":
        judge = AnthropicJudge(model=model, timeout=cfg.judge_timeout)
    run_demo(
        judge=judge,
        delay=0.0 if args.fast else args.delay,
        notify=args.notify,
        judge_model=model,
    )
    return 0


def cmd_doctor(cfg: Config, args: argparse.Namespace) -> int:
    from . import service

    ok = True

    def check(label: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and good
        print(f"  {'ok ' if good else 'FAIL'} {label}{'  ' + detail if detail else ''}")

    print(f"drift-monitor {__version__} doctor\n")
    pdir = cfg.projects_dir
    count = len(list(pdir.glob("*/*.jsonl"))) if pdir.is_dir() else 0
    check("projects dir exists", pdir.is_dir(), str(pdir))
    check("transcripts found", count > 0, f"{count} transcript(s)")
    if cfg.judge == "claude-cli":
        try:
            v = subprocess.run(
                [cfg.judge_command, "--version"], capture_output=True, text=True, timeout=10
            )
            check("claude CLI for the judge", v.returncode == 0, v.stdout.strip()[:60])
        except (OSError, subprocess.TimeoutExpired) as exc:
            check("claude CLI for the judge", False, str(exc))
    else:
        try:
            import anthropic  # noqa: F401

            check("anthropic SDK installed", True)
        except ImportError:
            check("anthropic SDK installed", False, "pip install 'agent-drift-monitor[api]'")
    if cfg.intervene == "tmux":
        check("tmux (intervene = tmux)", shutil.which("tmux") is not None)
    try:
        svc = service.status()
    except OSError as exc:
        svc = f"unknown ({exc})"
    print(f"\n  judge:      {cfg.judge} / {cfg.judge_model}")
    print(
        f"  cadence:    poll {cfg.poll_interval:g}s, judge {cfg.eval_interval:g}s, "
        f"stalled after {cfg.stall_seconds:g}s"
    )
    print(f"  intervene:  {cfg.intervene}")
    print(f"  service:    {svc}")
    return 0 if ok else 1


def cmd_install_service(cfg: Config, args: argparse.Namespace) -> int:
    from . import service

    config_file = args.config or default_config_path()
    if args.dry_run:
        svc = service.render(cfg, config_file if config_file.exists() else None)
        print(f"# would write {svc.path}\n")
        print(svc.content.decode())
        return 0
    try:
        path = service.install(cfg, config_file if config_file.exists() else None)
    except service.ServiceError as exc:
        print(f"install failed: {exc}")
        return 1
    print(f"installed and started: {path}")
    print(f"status: {service.status()}")
    return 0


def cmd_uninstall_service(cfg: Config, args: argparse.Namespace) -> int:
    from . import service

    try:
        removed = service.uninstall(cfg)
    except service.ServiceError as exc:
        print(f"uninstall failed: {exc}")
        return 1
    print("service removed" if removed else "service was not installed")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="drift-monitor", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--config", type=Path, help="path to config.toml")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, fn: Command, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.add_argument("-v", "--verbose", action="store_true")
        sp.set_defaults(func=fn)
        return sp

    add("watch", cmd_watch, "run the supervisor in the foreground")
    add("status", cmd_status, "show the dashboard from a running supervisor")
    add("agents", cmd_agents, "list the agent sessions visible right now")
    add("interventions", cmd_interventions, "review recorded nudges").add_argument(
        "-n", "--limit", type=int, default=20
    )
    demo = add("demo", cmd_demo, "replay synthetic drifting agents through the pipeline")
    demo.add_argument(
        "--judge",
        choices=("scripted", *JUDGE_BACKENDS),
        default="scripted",
        help="scripted = offline canned verdicts (default); others call a real model",
    )
    demo.add_argument("--model", help="judge model (default: judge_model from config)")
    demo.add_argument("--delay", type=float, default=0.6, help="seconds between ticks")
    demo.add_argument("--fast", action="store_true", help="no pauses between ticks")
    demo.add_argument("--notify", action="store_true", help="show desktop notifications")
    add("doctor", cmd_doctor, "check the environment")
    add(
        "install-service", cmd_install_service, "run watch in the background (launchd/systemd)"
    ).add_argument(
        "--dry-run", action="store_true", help="print the service file instead of installing"
    )
    add("uninstall-service", cmd_uninstall_service, "remove the background service")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = Config.load(args.config)
    except (ConfigError, OSError, ValueError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    return int(args.func(cfg, args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
