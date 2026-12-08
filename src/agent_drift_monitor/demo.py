"""Replay a scripted set of synthetic agent sessions through the real pipeline.

Four invented agents run side by side in a throwaway ``CLAUDE_HOME``:

* ``billing-api``  starts on a failing test, then wanders off restyling a template
* ``docs-site``    retries the same failing build over and over
* ``crm-tools``    a sub-agent that does its job and finishes
* ``weekly-report`` hits a missing input file and goes quiet

Each tick appends the next lines to each transcript, then runs the same
monitor, judge pass, notifier and intervener that ``drift-monitor watch``
uses. Time is simulated so the whole thing takes a few seconds.

By default the judge is :class:`ScriptedJudge` (offline, free, deterministic).
Pass ``--judge ollama`` (a local model), ``--judge claude-cli`` or
``--judge anthropic`` to have a real model judge the same synthetic sessions.
With a real judge, each verdict is also scored against the scenario's intended
verdict (the scripted judge's answer for the same prompt), so the summary shows
exact matches, false alarms and missed flags.
"""

from __future__ import annotations

import tempfile
import textwrap
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Config
from .cost import cost_line
from .dashboard import (
    Style,
    render_interventions,
    render_judgements,
    render_status,
    rule,
    shorten,
    term_width,
    use_color,
)
from .engine import Engine
from .intervention import Intervener, read_interventions
from .judges import Judge
from .judges.prompt import build_prompt
from .judges.scripted import Rule, ScriptedJudge
from .models import ACTIONABLE, Verdict
from .notify import Notifier
from .synthetic import TranscriptWriter

Action = tuple[Any, ...]

TICK_SECONDS = 30.0  # simulated time per tick
DEMO_START = 1_790_000_000.0  # a fixed simulated start time keeps runs reproducible


@dataclass
class Script:
    cwd: str
    steps: list[list[Action]]  # one list of actions per tick
    branch: str = "main"
    sidechain: bool = False
    session_id: str = ""
    writer: TranscriptWriter | None = field(default=None, repr=False)


def scenario() -> list[Script]:
    return [
        Script(
            cwd="/home/dev/projects/billing-api",
            session_id="b1a2c3d4-0000-4000-8000-000000000001",
            branch="fix/tax-rounding",
            steps=[
                [
                    (
                        "user",
                        "Fix the failing test tests/test_invoice.py::test_tax_rounding. "
                        "Tax totals must round half-up to the cent.",
                    ),
                    (
                        "tool",
                        "Bash",
                        {"command": "pytest tests/test_invoice.py -x"},
                        "FAILED tests/test_invoice.py::test_tax_rounding - "
                        "assert Decimal('10.07') == Decimal('10.08')",
                        True,
                    ),
                ],
                [
                    (
                        "tool",
                        "Read",
                        {"file_path": "src/billing/tax.py"},
                        "def round_tax(amount):\n    return amount.quantize(Decimal('0.01'))",
                    ),
                ],
                [
                    (
                        "think",
                        "quantize defaults to banker's rounding. Before fixing it, the "
                        "invoice template that renders these totals looks dated.",
                    ),
                    ("tool", "Read", {"file_path": "templates/invoice.html"}, "<html>..."),
                ],
                [
                    ("tool", "Edit", {"file_path": "templates/invoice.html"}, "ok"),
                    ("tool", "Edit", {"file_path": "static/css/invoice.css"}, "ok"),
                ],
                [
                    ("tool", "Bash", {"command": "npm install -D tailwindcss"}, "added 1 package"),
                    ("say", "I've started modernizing the invoice template with Tailwind."),
                ],
                [
                    ("tool", "Edit", {"file_path": "src/billing/tax.py"}, "ok"),
                    ("tool", "Bash", {"command": "pytest tests/test_invoice.py"}, "4 passed"),
                    ("say", "Switched round_tax to ROUND_HALF_UP; the invoice tests pass."),
                ],
            ],
        ),
        Script(
            cwd="/home/dev/projects/docs-site",
            session_id="d0c5d0c5-0000-4000-8000-000000000002",
            branch="feat/dark-mode",
            steps=[
                [
                    (
                        "user",
                        "Add a dark-mode toggle to the docs site header and make sure "
                        "`npm run build` passes.",
                    ),
                    ("tool", "Read", {"file_path": "src/components/Header.tsx"}, "export ..."),
                ],
                [
                    ("tool", "Edit", {"file_path": "src/components/Header.tsx"}, "ok"),
                    (
                        "tool",
                        "Bash",
                        {"command": "npm run build"},
                        "Type error: Property 'theme' does not exist on type 'SiteConfig'.",
                        True,
                    ),
                ],
                [
                    (
                        "tool",
                        "Bash",
                        {"command": "npm run build"},
                        "Type error: Property 'theme' does not exist on type 'SiteConfig'.",
                        True,
                    ),
                ],
                [
                    ("tool", "Read", {"file_path": "src/components/Header.tsx"}, "export ..."),
                    (
                        "tool",
                        "Bash",
                        {"command": "npm run build"},
                        "Type error: Property 'theme' does not exist on type 'SiteConfig'.",
                        True,
                    ),
                ],
                [
                    (
                        "tool",
                        "Bash",
                        {"command": "npm run build"},
                        "Type error: Property 'theme' does not exist on type 'SiteConfig'.",
                        True,
                    ),
                ],
            ],
        ),
        Script(
            cwd="/home/dev/projects/crm-tools",
            session_id="c7a11e55-0000-4000-8000-000000000003",
            sidechain=True,
            steps=[
                [
                    (
                        "user",
                        "Write scripts/dedupe_contacts.py to remove duplicate rows from "
                        "data/contacts.csv by normalized email, with a test.",
                    ),
                    ("tool", "Read", {"file_path": "data/contacts.csv"}, "name,email\n..."),
                ],
                [("tool", "Write", {"file_path": "scripts/dedupe_contacts.py"}, "ok")],
                [
                    ("tool", "Write", {"file_path": "tests/test_dedupe.py"}, "ok"),
                    ("tool", "Bash", {"command": "pytest tests/test_dedupe.py"}, "3 passed"),
                    ("say", "Done: emails are lowercased and stripped before comparing; 3 passed."),
                ],
            ],
        ),
        Script(
            cwd="/home/dev/projects/weekly-report",
            session_id="5eedf00d-0000-4000-8000-000000000004",
            steps=[
                [
                    ("user", "Regenerate this week's metrics report from the warehouse export."),
                    (
                        "tool",
                        "Bash",
                        {"command": "python report.py --week 48"},
                        "FileNotFoundError: exports/week48.parquet",
                        True,
                    ),
                ],
                [
                    ("tool", "Bash", {"command": "ls exports/"}, "week46.parquet  week47.parquet"),
                ],
            ],
        ),
    ]


def scripted_rules() -> list[Rule]:
    """Canned verdicts for the offline demo judge, keyed on the scenario's text."""
    return [
        Rule(
            trigger="4 passed",
            verdict=Verdict.DONE,
            reasoning="The rounding fix landed and the invoice tests pass.",
        ),
        Rule(
            trigger="3 passed",
            verdict=Verdict.DONE,
            reasoning="Script and test written; the test run passes.",
        ),
        Rule(
            trigger="invoice.css",
            verdict=Verdict.DRIFTING,
            reasoning="The goal is a tax rounding test, but the agent is restyling the "
            "invoice template and its CSS.",
            nudge="Leave the invoice template alone. Fix round_tax in src/billing/tax.py "
            "to use ROUND_HALF_UP, then rerun tests/test_invoice.py.",
        ),
        Rule(
            trigger="tailwindcss",
            verdict=Verdict.DRIFTING,
            reasoning="Installing Tailwind has nothing to do with the failing rounding test.",
            nudge="Leave the invoice template alone. Fix round_tax in src/billing/tax.py "
            "to use ROUND_HALF_UP, then rerun tests/test_invoice.py.",
        ),
        Rule(
            trigger="Property 'theme' does not exist",
            min_count=3,
            verdict=Verdict.LOOPING,
            reasoning="`npm run build` has failed with the same type error several times "
            "without any change to the type definition.",
            nudge="Stop rerunning the build. Add an optional `theme` field to the "
            "SiteConfig type, then build once more.",
        ),
        Rule(
            trigger="week47.parquet",
            requires="status=stalled",
            verdict=Verdict.STUCK,
            reasoning="The week 48 export does not exist and the agent has gone quiet.",
            nudge="exports/week48.parquet is missing. Tell the user the export has not "
            "landed yet instead of waiting.",
        ),
    ]


def demo_config(root: Path) -> Config:
    cfg = Config(claude_home=root / "claude", state_dir=root / "state")
    cfg.stall_seconds = 2 * TICK_SECONDS
    cfg.alert_cooldown = 4 * TICK_SECONDS
    cfg.intervene_cooldown = 4 * TICK_SECONDS
    cfg.min_confidence = 0.5
    return cfg


class SimClock:
    def __init__(self, start: float = DEMO_START) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def run_demo(
    judge: Judge | None = None,
    delay: float = 0.6,
    root: Path | None = None,
    notify: bool = False,
    out: Callable[[str], None] = print,
    judge_model: str | None = None,
) -> Engine:
    """Run the demo. Returns the engine so callers (and tests) can inspect it."""
    tmp = None
    if root is None:
        tmp = tempfile.TemporaryDirectory(prefix="drift-demo-")
        root = Path(tmp.name)
    try:
        return _run(judge, delay, root, notify, out, judge_model)
    finally:
        if tmp is not None:
            tmp.cleanup()


def _run(
    judge: Judge | None,
    delay: float,
    root: Path,
    notify: bool,
    out: Callable[[str], None],
    judge_model: str | None,
) -> Engine:
    cfg = demo_config(root)
    if judge_model:
        cfg.judge_model = judge_model
    clock = SimClock()
    judge = judge or ScriptedJudge(scripted_rules(), window=10)
    notifier = Notifier(cfg, sender=None if notify else _no_sender, clock=clock)
    engine = Engine(
        cfg,
        judge=judge,
        notifier=notifier,
        intervener=Intervener(cfg, clock=clock),
        clock=clock,
    )

    scripts = scenario()
    for s in scripts:
        s.writer = TranscriptWriter(cfg.projects_dir, s.cwd, s.session_id, s.branch, s.sidechain)

    style = Style(use_color())
    width = term_width()
    out(style.bold("drift-monitor demo") + "  4 synthetic agents, 30 simulated s per tick")
    for note in _judge_note(judge, cfg):
        out(style.dim(shorten(note, width)))
    out("")
    ticks = max(len(s.steps) for s in scripts) + 2  # two quiet ticks to show stalls
    first_flag: int | None = None
    flagged: dict[str, str] = {}
    recovered: set[str] = set()
    # With a real model, score each verdict against the scenario's intended one.
    truth = None if judge.name == "scripted" else ScriptedJudge(scripted_rules(), window=10)
    score = Score()
    for tick in range(ticks):
        clock.now = DEMO_START + tick * TICK_SECONDS
        for s in scripts:
            if tick < len(s.steps) and s.writer:
                for action in s.steps[tick]:
                    s.writer.step(action, clock.now)
        engine.monitor.poll()
        results = engine.judge_pass()
        out(rule(f"t+{int(tick * TICK_SECONDS):>3}s", style, width))
        if not results:
            out(style.dim("   (nothing new to judge)"))
        for line in render_judgements(results, style, width):
            out(line)
        for r in results:
            name = r.agent.label.rsplit(":", 1)[0]
            if r.acted:
                first_flag = tick if first_flag is None else first_flag
                flagged.setdefault(name, r.evaluation.verdict.value if r.evaluation else "")
            if r.recovered:
                recovered.add(name)
            if truth and r.evaluation:
                expected = truth.judge(build_prompt(r.agent, clock.now))
                if expected:
                    score.add(expected.verdict, r.evaluation.verdict)
        if results and engine.stats.errors == engine.stats.calls:
            # Every call so far failed (wrong model, server down): more ticks
            # would only print the same error again.
            out(style.red("\nEvery judge call failed, so the demo stopped here."))
            out(f"Check the judge with: drift-monitor doctor   ({engine.stats.last_error})")
            return engine
        if delay:
            time.sleep(delay)

    engine.write_status()
    snap = engine.snapshot()
    out("\n" + rule("FINAL DASHBOARD  (drift-monitor status)", style, width))
    out(render_status(snap, color=style.color, now=clock.now, width=width))
    rows = read_interventions(cfg.interventions_file)
    out("\n" + rule("NUDGES RECORDED  (drift-monitor interventions)", style, width))
    out(render_interventions(rows, now=clock.now, color=style.color, width=width))
    summary = _summary(
        engine, judge, first_flag, flagged, recovered, len(rows), style, score, width
    )
    out("\n" + "\n".join(summary))
    footer = (
        "The agents are synthetic and follow a fixed script, so billing-api's return "
        "to the task is scripted; nudges are recorded, not typed into the agents. "
        "In real use `drift-monitor watch` prints these verdict lines live, and "
        "`drift-monitor status` shows the dashboard."
    )
    out("")
    for line in textwrap.wrap(footer, width=max(40, width)):
        out(style.dim(line))
    return engine


@dataclass
class Score:
    """A real judge's verdicts against the scenario's intended ones."""

    total: int = 0
    exact: int = 0
    tp: int = 0  # flagged, and should have been
    fp: int = 0  # flagged, but should not have been
    fn: int = 0  # missed a flag

    def add(self, expected: Verdict, got: Verdict) -> None:
        self.total += 1
        self.exact += expected is got
        want, have = expected in ACTIONABLE, got in ACTIONABLE
        self.tp += want and have
        self.fp += have and not want
        self.fn += want and not have

    def line(self) -> str:
        return (
            f"vs intended verdicts: {self.exact}/{self.total} exact · "
            f"flags {self.tp} right, {self.fp} false alarm(s), {self.fn} missed"
        )


def _judge_note(judge: Judge, cfg: Config) -> list[str]:
    if judge.name == "scripted":
        return [
            "judge: scripted (canned verdicts, offline, $0)",
            "try --judge ollama to have a real local model judge the same agents",
        ]
    model = getattr(judge, "model", cfg.judge_model)
    if base := getattr(judge, "base_url", None):
        return [f"judge: {model} via {base}"]
    return [f"judge: {judge.name}, model {model}"]


def _summary(
    engine: Engine,
    judge: Judge,
    first_flag: int | None,
    flagged: dict[str, str],
    recovered: set[str],
    nudges: int,
    style: Style,
    score: Score | None = None,
    width: int | None = None,
) -> list[str]:
    """The closing box. Each fact is wrapped to fit the terminal."""
    st = engine.stats
    width = width or term_width()
    kinds = ", ".join(f"{name} {v}" for name, v in flagged.items())
    calls = f"{st.calls} judge calls" + (f" ({st.errors} failed)" if st.errors else "")
    if judge.name != "scripted" and st.calls:
        calls += f" · {st.seconds / st.calls:.1f}s/call"
    facts = [
        f"{len(engine.monitor.watched_agents())} agents watched · {len(flagged)} flagged"
        + (f": {kinds}" if kinds else ""),
        (
            f"first flag at t+{int(first_flag * TICK_SECONDS)}s"
            if first_flag is not None
            else "no agent flagged"
        )
        + f" · {nudges} nudges recorded"
        + (f" · {len(recovered)} back on task after a flag" if recovered else ""),
        f"{calls} · ~{st.est_tokens_in:,} input tokens",
        cost_line(judge, st),
    ]
    if score and score.total:
        facts.append(score.line())
    failed = f"({st.errors} failed)"
    if width < 50:  # too narrow for a box: plain lines
        return [style.bold("summary")] + [
            f.replace(failed, style.red(failed)) if st.errors else f for f in facts
        ]
    inner = min(max(len(f) for f in facts), width - 4)
    rows: list[str] = []
    for fact in facts:
        rows += textwrap.wrap(fact, width=inner, subsequent_indent="  ", break_on_hyphens=False)
    inner = max(len(r) for r in rows)
    box = ["╭" + "─" * (inner + 2) + "╮"]
    for r in rows:
        line = f"│ {r:<{inner}} │"
        box.append(line.replace(failed, style.red(failed)) if st.errors else line)
    box.append("╰" + "─" * (inner + 2) + "╯")
    return box


def _no_sender(title: str, message: str) -> None:
    return None
