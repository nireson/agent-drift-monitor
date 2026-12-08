"""The supervisor loop.

Two cadences on one thread:

* a fast poll (``poll_interval``) that keeps the agent registry current, and
* a slower judge pass (``eval_interval``) that re-judges each active or stalled
  agent whose activity changed since it was last judged.

Judge calls within a pass fan out over a thread pool, so supervising many
agents costs roughly one call's wall time. Prompts are built on the main
thread first; workers only ever see immutable strings.

After every cycle a status snapshot is written to disk, which is how the
``status`` command (a separate process) renders the dashboard.
"""

from __future__ import annotations

import json
import logging
import signal
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from . import signals
from .config import Config
from .intervention import Intervener, Intervention, make_intervener
from .judges import Judge, JudgeError, make_judge
from .judges.prompt import SYSTEM_PROMPT, build_prompt, signature
from .models import Agent, Evaluation, Status, Verdict
from .monitor import Monitor
from .notify import Notifier

log = logging.getLogger("agent_drift_monitor")

#: Only spend judge calls on agents that are working or went quiet mid-task.
JUDGEABLE = frozenset({Status.ACTIVE, Status.STALLED})


@dataclass
class Judgement:
    """What happened to one agent in a judge pass.

    Exactly one of ``evaluation`` and ``error`` is set.
    """

    agent: Agent
    evaluation: Evaluation | None = None
    error: str | None = None
    alerted: bool = False
    intervention: Intervention | None = None
    held_for_confirmation: bool = False  # actionable, but waiting for confirm_passes
    below_threshold: bool = False  # actionable, but under min_confidence
    recovered: bool = False  # was flagged earlier, now back on task or done
    relabelled: str | None = None  # why the engine overrode the judge's label
    previous: Verdict | None = None  # the agent's verdict before this pass

    @property
    def acted(self) -> bool:
        return self.alerted or self.intervention is not None


@dataclass
class JudgeStats:
    """Running totals, so the cost and health of the judge are visible."""

    calls: int = 0
    errors: int = 0
    seconds: float = 0.0
    prompt_chars: int = 0  # successful calls only: failed calls are not billed
    tokens_in: int = 0  # reported by the backend, when it reports usage
    tokens_out: int = 0
    reported_calls: int = 0  # calls whose usage the backend reported
    last_error: str = ""

    @property
    def est_tokens_in(self) -> int:
        """Reported input tokens, or about 4 characters per token when not reported."""
        ok = self.calls - self.errors
        if self.reported_calls == ok and ok:
            return self.tokens_in
        return (len(SYSTEM_PROMPT) * ok + self.prompt_chars) // 4

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "errors": self.errors,
            "seconds": round(self.seconds, 2),
            "tokens_in": self.est_tokens_in,
            "tokens_out": self.tokens_out,
            "tokens_reported": self.reported_calls == self.calls - self.errors > 0,
            "last_error": self.last_error,
        }


class Engine:
    def __init__(
        self,
        config: Config,
        judge: Judge | None = None,
        notifier: Notifier | None = None,
        intervener: Intervener | None = None,
        clock: Callable[[], float] = time.time,
        on_judgements: Callable[[list[Judgement]], None] | None = None,
    ) -> None:
        self.cfg = config
        self.clock = clock
        self.monitor = Monitor(config, clock=clock)
        self.judge = judge or make_judge(config)
        self.notifier = notifier or Notifier(config, clock=clock)
        self.intervener = intervener or make_intervener(config, clock=clock)
        self.on_judgements = on_judgements
        self.stats = JudgeStats()
        self._stats_lock = threading.Lock()
        self._stop = False

    # -- loop ------------------------------------------------------------

    def stop(self, *_: object) -> None:
        self._stop = True

    def run(self) -> None:
        signal.signal(signal.SIGINT, self.stop)
        signal.signal(signal.SIGTERM, self.stop)
        self.cfg.state_dir.mkdir(parents=True, exist_ok=True)
        log.info("watching %s with judge=%s", self.cfg.projects_dir, self.judge.name)
        next_eval = 0.0
        while not self._stop:
            started = self.clock()
            try:
                self.monitor.poll()
                self.write_status()
                if started >= next_eval:
                    results = self.judge_pass()
                    next_eval = started + self.cfg.eval_interval
                    self.write_status()
                    if self.on_judgements:
                        self.on_judgements(results)
            except Exception:  # keep the daemon alive through transient errors
                log.exception("cycle failed")
            time.sleep(max(0.0, self.cfg.poll_interval - (self.clock() - started)))
        log.info("stopped")

    # -- judging ---------------------------------------------------------

    def _ready(self, agent: Agent) -> bool:
        if agent.status not in JUDGEABLE:
            return False
        # A brand-new agent that has barely started is almost always fine, and
        # small judges like to call it drift. A stalled one is judged anyway.
        return agent.status is Status.STALLED or agent.tool_calls >= self.cfg.min_tool_calls

    def _call(self, prompt: str) -> tuple[Evaluation | None, str | None, float]:
        """Run one judge call on a worker thread. Returns (evaluation, error, seconds)."""
        started = time.monotonic()
        try:
            ev = self.judge.judge(prompt)
            err = None if ev is not None else "reply was not a usable verdict"
        except JudgeError as exc:
            ev, err = None, str(exc)
        except Exception as exc:
            log.exception("judge raised")
            ev, err = None, f"{type(exc).__name__}: {exc}"
        return ev, err, time.monotonic() - started

    def judge_pass(self) -> list[Judgement]:
        """Judge every changed, judgeable agent once. Returns what happened.

        Failed judge calls come back as :class:`Judgement` objects with
        ``error`` set, so callers can show them instead of a quiet fleet.
        """
        now = self.clock()
        pending: list[tuple[Agent, str, str]] = []
        for agent in self.monitor.watched_agents():
            if not self._ready(agent):
                continue
            sig = signature(agent)
            if sig != agent.eval_signature:
                pending.append((agent, sig, build_prompt(agent, now)))
        if not pending:
            return []

        results: list[Judgement] = []
        workers = min(self.cfg.judge_concurrency, len(pending))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self._call, prompt): (a, s, prompt) for a, s, prompt in pending}
            for future in as_completed(futures):
                agent, sig, prompt = futures[future]
                ev, err, seconds = future.result()
                self._count(prompt, ev, err, seconds)
                if ev is None:
                    log.warning("judge failed for %s: %s", agent.label, err)
                    # leave the signature alone so we retry next pass
                    results.append(Judgement(agent, error=err))
                    continue
                agent.eval_signature = sig
                results.append(self._act(agent, ev))
        # as_completed order is nondeterministic; keep output stable
        results.sort(key=lambda j: j.agent.label)
        return results

    def _count(self, prompt: str, ev: Evaluation | None, err: str | None, seconds: float) -> None:
        with self._stats_lock:
            st = self.stats
            st.calls += 1
            st.seconds += seconds
            if not err:
                st.prompt_chars += len(prompt)
            if err:
                st.errors += 1
                st.last_error = err
            if ev is not None and ev.tokens_in is not None:
                st.reported_calls += 1
                st.tokens_in += ev.tokens_in
                st.tokens_out += ev.tokens_out or 0

    def _act(self, agent: Agent, ev: Evaluation) -> Judgement:
        result = Judgement(agent, ev, previous=agent.last_eval.verdict if agent.last_eval else None)
        rep = signals.repeated_failure(agent.recent)
        if ev.verdict is Verdict.STUCK and rep and rep[1] >= 3:
            # The counter is better at counting than a small model: the same
            # call failing again and again is a loop, whatever the label says.
            result.relabelled = f"same call failed {rep[1]} times"
            ev.verdict = Verdict.LOOPING
        agent.last_eval = ev
        log.info(
            "judged %s -> %s (%.2f) %s", agent.label, ev.verdict.value, ev.confidence, ev.reasoning
        )
        if not ev.actionable or ev.confidence < self.cfg.min_confidence:
            result.below_threshold = ev.actionable
            agent.actionable_streak = 0
            if agent.flagged and ev.verdict in (Verdict.ON_TASK, Verdict.DONE):
                agent.flagged = False
                result.recovered = True
            return result
        agent.actionable_streak += 1
        if agent.actionable_streak < self.cfg.confirm_passes:
            # Not confirmed yet. Forget the signature so the next pass asks
            # again even if nothing changed: a stuck agent adds no new events.
            result.held_for_confirmation = True
            agent.eval_signature = ""
            return result
        result.alerted = self.notifier.consider(agent, ev)
        result.intervention = self.intervener.intervene(agent, ev)
        agent.flagged = True
        if result.intervention:
            log.warning(
                "nudge %s [%s]: %s (%s)",
                agent.label,
                ev.verdict.value,
                result.intervention.nudge,
                result.intervention.detail,
            )
        return result

    # -- status ----------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        now = self.clock()
        agents = self.monitor.watched_agents()
        counts: dict[str, int] = {}
        for a in agents:
            counts[a.status.value] = counts.get(a.status.value, 0) + 1
        return {
            "generated_at": now,
            "watching": str(self.cfg.projects_dir),
            "judge": self.judge_label,
            "judge_stats": self.stats.to_dict(),
            "unreadable_transcripts": self.monitor.unreadable(),
            "counts": counts,
            "agents": [a.to_dict(now) for a in agents],
        }

    @property
    def judge_label(self) -> str:
        model = getattr(self.judge, "model", None)
        return f"{self.judge.name} ({model})" if model else self.judge.name

    def write_status(self) -> None:
        self.cfg.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.cfg.status_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.snapshot(), indent=2))
        tmp.replace(self.cfg.status_file)
