"""drift-monitor: supervise every Claude Code session on this machine."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from . import __version__
from .config import JUDGE_ALIASES, JUDGE_BACKENDS, Config, ConfigError, default_config_path
from .dashboard import (
    Style,
    fit,
    fit_labels,
    fmt_age,
    plural,
    render_interventions,
    render_judgements,
    render_status,
    sanitize,
    shorten,
    term_width,
    use_color,
    wrap,
)
from .intervention import read_interventions
from .monitor import Monitor, find_transcripts
from .readers import READERS as _READERS

#: Used by ``demo --judge ollama`` when no model is given.
DEFAULT_LOCAL_MODEL = "qwen3.5:9b"
#: The recorded qwen3.5:9b verdicts that ``eval`` replays, inside its --dir.
REAL_REPLAY = "replay-claude-haiku-5-5.json"
READER_NAMES = tuple(_READERS)

if TYPE_CHECKING:
    from .judges import Judge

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
    from .engine import Engine, Judgement
    from .judges import JudgeError, make_judge

    _setup_logging(cfg, args.verbose)
    try:
        judge = make_judge(cfg)
    except JudgeError as exc:
        print(f"judge error: {exc}", file=sys.stderr)
        return 2
    style = Style(use_color())
    # Under launchd/systemd stdout is a file; flush every line so the log is live.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    last_failure = ""

    def show(results: list[Judgement]) -> None:
        nonlocal last_failure
        if not results:
            return
        stamp = style.dim(f"── {time.strftime('%H:%M:%S')} ".ljust(term_width(), "─"))
        errors = {r.error for r in results}
        if len(errors) == 1 and None not in errors:
            # Every call failed the same way. Say it once, then just the retry.
            failure = errors.pop() or ""
            if failure == last_failure:
                print(
                    f"{stamp}\n   {style.dim(f'(same error, retrying in {engine.backoff:.0f}s)')}"
                )
                return
            last_failure = failure
        else:
            last_failure = ""
        print(stamp)
        for line in render_judgements(results, style):
            print(line, flush=True)

    print(f"watching  {cfg.projects_dir}")
    print(f"judge     {cfg.judge} ({cfg.judge_model}), every {int(cfg.eval_interval)}s")
    print(f"status    {cfg.status_file}")
    print(f"log       {cfg.log_file}")
    if problem := _preflight(judge):
        print(style.red(f"warning   {problem}"))
    print("Verdicts print here as they arrive. Ctrl-C to stop.\n")

    def problem(msg: str) -> None:
        print(style.red(f"   ! {msg}"), flush=True)

    engine = Engine(cfg, judge=judge, on_judgements=show, on_problem=problem)
    engine.run()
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
    counts: dict[str, int] = {}
    for a in agents:
        counts[a.status.value] = counts.get(a.status.value, 0) + 1
    subs = sum(a.is_subagent for a in agents)
    summary = ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
    print(f"{plural(len(agents), 'agent')} ({summary}); {plural(subs, 'sub-agent')}")
    if hidden := monitor.unreadable():
        print(f"{plural(hidden, 'unreadable transcript')} hidden")
    _print_read_errors(monitor)
    print()
    width = term_width()
    # label, status (8), "59m ago" (8), kind (9): fit the label into what is left
    label_w = min(max(len(a.label) for a in agents), max(20, width - 34))
    labels = fit_labels([a.label for a in agents], label_w)
    for a, label in zip(agents, labels, strict=True):
        kind = "sub-agent" if a.is_subagent else "session"
        when = f"{fmt_age(a.idle_seconds())} ago"
        print(f"   {label:<{label_w}}  {a.status.value:<8} {when:<8} {kind}")
        goal = a.goal if a.goal_prompt else "(no goal found: listed, not judged)"
        if args.verbose:
            for line in wrap("goal", goal, width, max_lines=6):
                print(line)
            if a.followups:
                for line in wrap("latest", a.followups[-1], width, max_lines=3):
                    print(line)
            if a.parent_id:
                print(f"       {'parent':<7}{sanitize(a.parent_id[:8])}")
        else:
            print(f"       {'goal':<7}{shorten(goal, width - 14)}")
    return 0


def _print_read_errors(monitor: Monitor, limit: int = 3) -> None:
    """Say which transcripts could not be read, instead of crashing on them."""
    errors = monitor.read_errors
    if not errors:
        return
    print(f"{plural(len(errors), 'transcript')} skipped (read error):", file=sys.stderr)
    for path, err in list(errors.items())[:limit]:
        print(f"   {shorten(Path(path).name, 40)}: {shorten(err, 60)}", file=sys.stderr)


def cmd_interventions(cfg: Config, args: argparse.Namespace) -> int:
    rows = read_interventions(cfg.interventions_file, limit=args.limit)
    print(render_interventions(rows, verbose=args.verbose, color=use_color()))
    return 0


def cmd_demo(cfg: Config, args: argparse.Namespace) -> int:
    from .demo import run_demo
    from .judges import JudgeError, make_judge
    from .judges.replay import RecordingJudge, ReplayJudge, load_recording

    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    judge: Judge | None = None
    model = args.model
    if args.judge == "replay":
        try:
            judge = ReplayJudge(load_recording(args.replay_file))
        except (OSError, ValueError, JudgeError) as exc:
            print(f"judge error: cannot load the recording: {exc}", file=sys.stderr)
            return 2
    elif args.judge != "scripted":
        cfg.judge = args.judge
        try:
            cfg.validate()
            if cfg.judge == "openai" and not model and cfg.judge_model.startswith("claude"):
                model = DEFAULT_LOCAL_MODEL
            judge = make_judge(cfg, model=model)
        except (ConfigError, JudgeError) as exc:
            print(f"judge error: {exc}", file=sys.stderr)
            return 2
        if problem := _preflight(judge):
            print(f"judge error: {problem}", file=sys.stderr)
            return 2
    if args.record:
        if judge is None or args.judge == "replay":
            print("--record needs a live judge (e.g. --judge ollama)", file=sys.stderr)
            return 2
        judge = RecordingJudge(judge)
    engine = run_demo(
        judge=judge,
        delay=0.0 if args.fast else args.delay,
        notify=args.notify,
        judge_model=model,
        scenario_name=args.scenario,
        root=args.keep_state.resolve() if args.keep_state else None,
    )
    if isinstance(judge, RecordingJudge):
        n = judge.save(args.record)
        print(f"\nrecorded {plural(n, 'verdict')} to {args.record}", file=sys.stderr)
    st = engine.stats
    return 1 if st.calls and st.errors == st.calls else 0


def _eval_judge(cfg: Config, args: argparse.Namespace, directory: Path) -> tuple[Judge, str] | None:
    """The judge for ``eval`` and ``report``: the committed replay, or a live model.

    Prints the problem and returns None if it cannot be set up.
    """
    from .judges import JudgeError, make_judge
    from .judges.replay import RecordingJudge, ReplayJudge, load_recording

    judge: Judge
    if args.judge == "replay":
        path = args.replay_file or directory / REAL_REPLAY
        try:
            judge = ReplayJudge(load_recording(path))
        except (OSError, ValueError, JudgeError) as exc:
            print(f"judge error: cannot load the recording: {exc}", file=sys.stderr)
            return None
        note = f"replayed {judge.model} verdicts recorded {judge.recorded_on} ({path})"
    else:
        cfg.judge = args.judge
        model = args.model
        try:
            cfg.validate()
            if cfg.judge == "openai" and not model and cfg.judge_model.startswith("claude"):
                model = DEFAULT_LOCAL_MODEL
            judge = make_judge(cfg, model=model)
        except (ConfigError, JudgeError) as exc:
            print(f"judge error: {exc}", file=sys.stderr)
            return None
        if problem := _preflight(judge):
            print(f"judge error: {problem}", file=sys.stderr)
            return None
        note = f"live judge {getattr(judge, 'model', judge.name)}"
        if getattr(args, "record", None):
            judge = RecordingJudge(judge)
    return judge, note


def cmd_eval(cfg: Config, args: argparse.Namespace) -> int:
    """Score the monitor on real public trajectories (evals/real) against fixed labels."""
    from .judges.replay import RecordingJudge
    from .realeval import CASES_FILE, check_labels, run_eval

    directory: Path = args.dir
    if not (directory / CASES_FILE).is_file():
        print(
            f"no {CASES_FILE} in {directory}: run this from a checkout of the repo, or pass --dir",
            file=sys.stderr,
        )
        return 2
    if bad := check_labels(directory):
        print("labels do not match the label rule:\n  " + "\n  ".join(bad), file=sys.stderr)
        return 2
    if args.check_labels:
        print("every committed label matches the label rule")
        return 0
    chosen = _eval_judge(cfg, args, directory)
    if chosen is None:
        return 2
    judge, note = chosen
    print(f"drift-monitor eval: real public trajectories in {directory}")
    print(f"judge: {note}")
    print("labels: set by a fixed rule before judging (realeval.label_lines); sources: SOURCES.md")
    if args.note:
        print(f"note: {args.note}")
    print("verdict reasons and nudges below are model output\n")
    _, errors = run_eval(directory, judge)
    if isinstance(judge, RecordingJudge):
        n = judge.save(args.record)
        print(f"\nrecorded {plural(n, 'verdict')} to {args.record}", file=sys.stderr)
    if errors:
        print(f"\n{plural(errors, 'judge call')} failed", file=sys.stderr)
        return 1
    return 0


def cmd_report(cfg: Config, args: argparse.Namespace) -> int:
    """Replay one trajectory and show where the monitor flagged it (terminal or HTML)."""
    from .report import build_report, find_case, render_html, render_text

    try:
        case, directory = find_case(args.trace, args.dir)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"report error: {exc}", file=sys.stderr)
        return 2
    chosen = _eval_judge(cfg, args, args.dir)
    if chosen is None:
        return 2
    judge, note = chosen
    try:
        rep = build_report(case, directory, judge, note)
    except (OSError, ValueError, KeyError) as exc:
        print(f"report error: {exc}", file=sys.stderr)
        return 2
    if any(p.error for p in rep.result.points):
        err = next(p.error for p in rep.result.points if p.error)
        print(f"report error: the judge failed on this run: {err}", file=sys.stderr)
        return 1
    if args.html:
        try:
            args.html.write_text(render_html(rep), encoding="utf-8")
        except OSError as exc:
            print(f"report error: cannot write {args.html}: {exc.strerror or exc}", file=sys.stderr)
            return 2
        print(f"wrote {args.html}")
        return 0
    for line in render_text(rep, Style(use_color()), term_width()):
        print(line)
    return 0


def cmd_convert(cfg: Config, args: argparse.Namespace) -> int:
    """Turn another agent's logs into Claude Code transcripts the monitor can read."""
    from .readers import READERS, iter_records, to_jsonl, write_transcript
    from .readers.base import session_id_for, shift_to
    from .synthetic import encode_cwd

    reader = READERS[args.format]
    projects = args.claude_home / "projects"
    now = time.time()
    written = bad = 0
    for n, record in iter_records(args.input):
        if record is None:
            print(f"line {n}: not a JSON object, skipped", file=sys.stderr)
            bad += 1
            continue
        traj = reader(record, f"{args.input.stem}-{n}" if args.format == "weave-agent" else None)
        if not traj.goal or not traj.steps:
            print(f"line {n}: no goal or no steps found, skipped", file=sys.stderr)
            bad += 1
            continue
        folder = projects / encode_cwd(traj.cwd)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{session_id_for(traj.source, traj.record_id)}.jsonl"
        lines = write_transcript(traj)
        if not args.keep_times:
            lines = shift_to(lines, now)
        path.write_text(to_jsonl(lines), encoding="utf-8")
        written += 1
        extra = f", {traj.skipped} entries skipped" if traj.skipped else ""
        print(f"{traj.record_id}: {len(traj.tool_steps)} tool calls -> {path}{extra}")
    print(f"\n{plural(written, 'transcript')} written under {projects}, {bad} records skipped")
    if not args.keep_times:
        print("Each run was moved in time to end now (gaps kept), so `check` will judge it.")
    if written:
        print(f"Judge them once with: CLAUDE_HOME={args.claude_home} drift-monitor check")
    return 0 if written else 1


def _preflight(judge: object) -> str | None:
    """A judge's own setup check, when it has one (the OpenAI-compatible judge does)."""
    check = getattr(judge, "preflight", None)
    return check() if callable(check) else None


def cmd_check(cfg: Config, args: argparse.Namespace) -> int:
    """One judge pass over the most recently active agents, with no side effects."""
    from .cost import haiku_dollars
    from .engine import Engine
    from .intervention import Intervener
    from .judges import JudgeError, ScriptedJudge, make_judge
    from .notify import Notifier

    class _Quiet(Intervener):
        def intervene(self, agent, ev):  # type: ignore[no-untyped-def]
            return None  # check never records or sends a nudge

    if args.dry_run:
        judge = ScriptedJudge([])  # never called
    else:
        try:
            judge = make_judge(cfg)
        except JudgeError as exc:
            print(f"judge error: {exc}", file=sys.stderr)
            return 2
        if problem := _preflight(judge):
            print(f"judge error: {problem}", file=sys.stderr)
            return 2
    engine = Engine(
        cfg, judge=judge, notifier=Notifier(cfg, sender=lambda *_: None), intervener=_Quiet(cfg)
    )
    engine.monitor.poll()
    watched = engine.monitor.watched_agents()
    ready = engine.judgeable()
    chosen = ready[: args.limit]
    style = Style(use_color())
    print(
        f"{plural(len(watched), 'agent')} visible · {len(ready)} would be judged "
        f"(active or stalled, quiet < {fmt_age(cfg.judge_max_idle)}) · checking {len(chosen)}"
    )
    if no_goal := engine.goalless():
        print(style.dim(f"{plural(no_goal, 'agent')} not judged: no goal found in the transcript"))
    _print_read_errors(engine.monitor)
    if not chosen:
        print("Nothing to judge right now.")
        return 0
    if args.dry_run:
        from .judges.prompt import SYSTEM_PROMPT, build_prompt

        now = time.time()
        total = 0
        label_w = min(max(len(a.label) for a in chosen), max(20, term_width() - 29))
        labels = fit_labels([a.label for a in chosen], label_w)
        for a, label in zip(chosen, labels, strict=True):
            tokens = (len(SYSTEM_PROMPT) + len(build_prompt(a, now))) // 4
            total += tokens
            print(f"   {label:<{label_w}}  {a.status.value:<8} ~{tokens:,} tokens")
        dollars = haiku_dollars(total, 80 * len(chosen))
        print(f"\n{plural(len(chosen), 'call')}, ~{total:,} input tokens (about 4 chars/token)")
        print(f"~${dollars:.4f} at Haiku 5.5 prices, $0 on a local model")
        print(style.dim("Nothing was sent."))
        return 0
    print(style.dim(f"judge {engine.judge_label} · nothing is recorded or sent\n"))
    started = time.monotonic()
    results = engine.judge_pass(chosen)
    for line in render_judgements(results, style, suggest=True, verbose=args.verbose):
        print(line)
    if args.verbose:
        # What each verdict was based on: the newest events in its window.
        for r in results:
            print(style.dim(f"\n   recent events  {fit(r.agent.label, 60)}"))
            for e in r.agent.recent[-5:]:
                print(style.dim(f"     · [{e.kind}] {shorten(e.summary, term_width() - 16)}"))
    st = engine.stats
    print(
        style.dim(
            f"\n{plural(st.calls, 'call')} in {time.monotonic() - started:.0f}s "
            f"({st.errors} failed) · ~{st.est_tokens_in:,} input tokens"
        )
    )
    return 1 if st.errors == st.calls else 0


def cmd_doctor(cfg: Config, args: argparse.Namespace) -> int:
    from . import service

    ok = True

    def check(label: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and good
        print(f"  {'ok  ' if good else 'FAIL'} {label:<34} {detail}".rstrip())

    print(f"drift-monitor {__version__} doctor\n")
    pdir = cfg.projects_dir
    found = find_transcripts(pdir)
    monitor = Monitor(cfg)
    monitor.poll()
    _print_read_errors(monitor)
    readable = sum(a.readable for a in monitor.agents.values())
    subs = sum(a.readable and a.is_subagent for a in monitor.agents.values())
    skipped = monitor.unreadable()
    older = len(found) - len(monitor.agents)
    detail = f"{readable} readable ({subs} sub-agent)"
    if skipped:
        detail += f", {skipped} unreadable"
    if older > 0:
        detail += f", {older} older than forget_seconds"
    check("projects dir exists", pdir.is_dir(), str(pdir))
    check("transcripts found", bool(found), detail)
    if cfg.judge == "openai":
        import urllib.request

        url = cfg.judge_base_url.rstrip("/") + "/models"
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                ids = [m.get("id") for m in json.loads(resp.read()).get("data", [])]
            check(
                f"model {cfg.judge_model} at {cfg.judge_base_url}",
                cfg.judge_model in ids,
                "available" if cfg.judge_model in ids else f"not in {len(ids)} served models",
            )
        except (OSError, ValueError) as exc:
            check(f"judge endpoint {cfg.judge_base_url}", False, str(exc))
    elif cfg.judge == "claude-cli":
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

    # The service starts in / with a bare environment, so the config path must
    # be absolute and is passed with --config (DRIFT_MONITOR_CONFIG included).
    config_file = (args.config or default_config_path()).expanduser().resolve()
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


def _seconds(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {raw!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def _positive(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {raw!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


VERBOSE_HELP = {
    "watch": "also log to stderr",
    "status": "full goal, reasons, nudges and recent events",
    "agents": "full goal (wrapped) and parent session",
    "interventions": "full nudge, reason and delivery detail",
    "demo": "also print the engine's log lines",
    "check": "also show the recent events each verdict was based on",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="drift-monitor",
        description=__doc__,
        epilog="New here? Try: drift-monitor demo",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--config", type=Path, help="path to config.toml")
    sub = p.add_subparsers(dest="command", required=True, metavar="<command>")

    def add(name: str, fn: Command, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.add_argument(
            "-v", "--verbose", action="store_true", help=VERBOSE_HELP.get(name, "more detail")
        )
        # Accept --config after the command too (`drift-monitor doctor --config x.toml`).
        sp.add_argument(
            "--config", type=Path, default=argparse.SUPPRESS, help="path to config.toml"
        )
        sp.set_defaults(func=fn)
        return sp

    add("watch", cmd_watch, "run the supervisor in the foreground")
    add("status", cmd_status, "show the dashboard from a running supervisor")
    add("agents", cmd_agents, "list the agent sessions visible right now")
    add("interventions", cmd_interventions, "review recorded nudges").add_argument(
        "-n", "--limit", type=_positive, default=20, help="how many to show (default 20)"
    )
    demo = add("demo", cmd_demo, "replay synthetic drifting agents through the pipeline")
    demo.add_argument(
        "--judge",
        choices=("replay", "scripted", *JUDGE_BACKENDS, *JUDGE_ALIASES),
        default="replay",
        metavar="{replay,scripted,ollama,claude-cli,anthropic}",
        help="replay = a recorded qwen3.5:9b run, offline (default); scripted = canned "
        "verdicts; ollama = a local model live (any OpenAI-compatible server: also "
        "accepts openai, openai-compat); claude-cli = Claude Code login; anthropic = Messages "
        "API (credentials: ANTHROPIC_API_KEY, or run 'ant auth login')",
    )
    demo.add_argument(
        "--scenario",
        choices=("main", "holdout"),
        default="main",
        help="main = five agents, three in trouble (default); holdout = four agents doing "
        "their job in ways that look like trouble, kept out of prompt tuning",
    )
    demo.add_argument(
        "--record",
        type=Path,
        metavar="FILE",
        help="save a live judge's verdicts to FILE for --judge replay --replay-file FILE",
    )
    demo.add_argument(
        "--replay-file",
        type=Path,
        metavar="FILE",
        help="with --judge replay: use FILE (made by --record) instead of the bundled run",
    )
    demo.add_argument(
        "--keep-state",
        type=Path,
        metavar="DIR",
        help="write the demo's transcripts, status and nudges under DIR and keep them, "
        "so `drift-monitor interventions` can read them afterwards",
    )
    demo.add_argument(
        "--model",
        help=f"judge model (default: judge_model from config; {DEFAULT_LOCAL_MODEL} for ollama)",
    )
    demo.add_argument("--delay", type=_seconds, default=0.6, help="seconds between ticks")
    demo.add_argument("--fast", action="store_true", help="no pauses between ticks")
    demo.add_argument("--notify", action="store_true", help="show desktop notifications")
    ev = add("eval", cmd_eval, "score the monitor on real public agent trajectories")
    ev.add_argument(
        "--dir",
        type=Path,
        default=Path("evals/real"),
        help="folder with cases.json and transcripts/ (default evals/real)",
    )
    ev.add_argument(
        "--judge",
        choices=("replay", *JUDGE_BACKENDS, *JUDGE_ALIASES),
        default="replay",
        metavar="{replay,ollama,claude-cli,anthropic}",
        help="replay = the recorded run, offline (default: Claude, see --replay-file for the "
        "qwen3.5:9b one); ollama = live local model; anthropic = live Claude "
        "(set ANTHROPIC_API_KEY or run 'ant auth login')",
    )
    ev.add_argument("--model", help=f"judge model for a live run (ollama: {DEFAULT_LOCAL_MODEL})")
    ev.add_argument("--record", type=Path, metavar="FILE", help="save a live run's verdicts")
    ev.add_argument("--replay-file", type=Path, metavar="FILE", help="replay FILE instead")
    ev.add_argument(
        "--check-labels", action="store_true", help="only recompute labels from the transcripts"
    )
    ev.add_argument("--note", help="a line for the log header (e.g. which run this is)")
    rp = add("report", cmd_report, "replay one trajectory and show where it was flagged")
    rp.add_argument("trace", help="a case id from evals/real/cases.json, or a transcript .jsonl")
    rp.add_argument("--html", type=Path, metavar="FILE", help="write a static HTML report to FILE")
    rp.add_argument("--dir", type=Path, default=Path("evals/real"), help="default evals/real")
    rp.add_argument(
        "--judge",
        choices=("replay", *JUDGE_BACKENDS, *JUDGE_ALIASES),
        default="replay",
        metavar="{replay,ollama,claude-cli,anthropic}",
        help="replay = the recorded run, offline (default: Claude, see --replay-file for the "
        "qwen3.5:9b one); ollama = live local model; anthropic = live Claude "
        "(set ANTHROPIC_API_KEY or run 'ant auth login')",
    )
    rp.add_argument("--model", help=f"judge model for a live run (ollama: {DEFAULT_LOCAL_MODEL})")
    rp.add_argument("--replay-file", type=Path, metavar="FILE", help="replay FILE instead")
    conv = add("convert", cmd_convert, "convert another agent's logs to Claude Code transcripts")
    conv.add_argument("--format", required=True, choices=sorted(READER_NAMES))
    conv.add_argument("input", type=Path, help="JSONL file, one agent run per line")
    conv.add_argument(
        "--claude-home",
        type=Path,
        default=Path("converted"),
        help="write DIR/projects/<cwd>/<session>.jsonl (default ./converted)",
    )
    conv.add_argument(
        "--keep-times",
        action="store_true",
        help="keep the log's own (or synthetic) times instead of moving each run to end now",
    )
    check = add("check", cmd_check, "judge the newest agents once; sends nothing")
    check.add_argument(
        "-n", "--limit", type=_positive, default=5, help="how many agents to judge (default 5)"
    )
    check.add_argument(
        "--dry-run", action="store_true", help="show prompt sizes and cost; call no model"
    )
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
    try:
        rc = int(args.func(cfg, args))
        sys.stdout.flush()  # surface a closed pipe here, not at interpreter exit
        return rc
    except BrokenPipeError:  # e.g. `drift-monitor agents | head -1`
        # Point stdout at /dev/null so the flush at exit doesn't raise again
        # (the recipe from the Python signal docs).
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
