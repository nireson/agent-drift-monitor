"""The supervisor loop.

Two cadences:

* a fast poll (``poll_interval``) that keeps the agent registry current, and
* a slower judge pass (``eval_interval``) that re-judges each active or stalled
  agent whose activity changed since it was last judged.

In ``watch`` the judge pass runs in the background, so polling and the status
snapshot keep going while a slow local model thinks. Judge calls within a pass
fan out over a thread pool, so supervising many agents costs roughly one call's
wall time. Prompts are built on the main thread first, workers only ever see
immutable strings, and verdicts are applied back on the main thread.

After every cycle a status snapshot is written to disk, which is how the
``status`` command (a separate process) renders the dashboard.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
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

#: (agent, activity signature, prompt) for one pending judge call.
_Pending = tuple[Agent, str, str]
#: A pending call plus (evaluation, error, seconds).
_Raw = tuple[Agent, str, str, Evaluation | None, str | None, float]

#: Longest wait between judge passes while every call keeps failing.
MAX_BACKOFF = 600.0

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
    nudge_delivered: bool = False  # with recovered: a nudge was actually typed in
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


#: A "looping" verdict needs counter evidence this strong (see signals.loop_evidence).
MIN_LOOP_REPEATS = 3


class Engine:
    def __init__(
        self,
        config: Config,
        judge: Judge | None = None,
        notifier: Notifier | None = None,
        intervener: Intervener | None = None,
        clock: Callable[[], float] = time.time,
        on_judgements: Callable[[list[Judgement]], None] | None = None,
        on_problem: Callable[[str], None] | None = None,
    ) -> None:
        self.cfg = config
        self.clock = clock
        self.monitor = Monitor(config, clock=clock)
        self.judge = judge or make_judge(config)
        self.notifier = notifier or Notifier(config, clock=clock)
        self.intervener = intervener or make_intervener(config, clock=clock)
        self.on_judgements = on_judgements
        self.on_problem = on_problem
        self._reported: set[str] = set()  # problems already shown, so each prints once
        self.stats = JudgeStats()
        self._stats_lock = threading.Lock()
        self._stop = False
        self.judging = 0  # judge calls in flight (background pass)
        self.judging_since = 0.0
        self.backoff = 0.0  # extra wait after passes where every call failed

    # -- loop ------------------------------------------------------------

    def stop(self, *_: object) -> None:
        if self._stop:
            # Second Ctrl-C while a slow judge call is in flight: quit now.
            os._exit(130)
        self._stop = True

    def run(self) -> None:
        signal.signal(signal.SIGINT, self.stop)
        signal.signal(signal.SIGTERM, self.stop)
        self.cfg.state_dir.mkdir(parents=True, exist_ok=True)
        log.info("watching %s with judge=%s", self.cfg.projects_dir, self.judge.name)
        next_eval = 0.0
        inflight: Future[list[_Raw]] | None = None
        # One background slot: a pass must finish before the next one starts.
        runner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="judge-pass")
        while not self._stop:
            started = self.clock()
            try:
                self.monitor.poll()
                for path, err in self.monitor.read_errors.items():
                    self._problem(f"skipped transcript {Path(path).name}: {err}")
                if inflight is not None and inflight.done():
                    results = self._apply(inflight.result())
                    inflight, self.judging = None, 0
                    if (wait := self._next_backoff(results)) > self.cfg.eval_interval:
                        next_eval = self.clock() + wait
                    if self.on_judgements:
                        self.on_judgements(results)
                if inflight is None and started >= next_eval:
                    next_eval = started + self.cfg.eval_interval
                    if pending := self._prepare():
                        self.judging, self.judging_since = len(pending), started
                        inflight = runner.submit(self._run_calls, pending)
                self.write_status()
            except Exception as exc:  # keep the daemon alive through transient errors
                log.exception("cycle failed")
                inflight, self.judging = None, 0
                self._problem(f"poll error: {type(exc).__name__}: {exc} (see {self.cfg.log_file})")
            time.sleep(max(0.0, self.cfg.poll_interval - (self.clock() - started)))
        runner.shutdown(wait=False, cancel_futures=True)
        log.info("stopped")

    def _problem(self, msg: str) -> None:
        """Tell the person watching, once per distinct message. The log gets every one."""
        if self.on_problem and msg not in self._reported:
            self._reported.add(msg)
            self.on_problem(msg)

    def _next_backoff(self, results: list[Judgement]) -> float:
        """Back off while the judge is down: every call failing with one cause.

        Doubles from ``eval_interval`` up to :data:`MAX_BACKOFF`, and resets on
        the first pass with a success or a different error. Returns the wait.
        """
        errors = {r.error for r in results}
        if results and len(errors) == 1 and None not in errors:
            self.backoff = min(MAX_BACKOFF, max(self.cfg.eval_interval, self.backoff) * 2)
        else:
            self.backoff = 0.0
        return self.backoff

    # -- judging ---------------------------------------------------------

    def _ready(self, agent: Agent, now: float) -> bool:
        if agent.status not in JUDGEABLE:
            return False
        if not agent.goal_prompt:
            # No prompt was found, so there is nothing to measure drift against.
            # Small judges call any such agent "drifting": a guaranteed false alarm.
            return False
        if agent.idle_seconds(now) > self.cfg.judge_max_idle:
            # Long-quiet sessions are listed, not judged. Otherwise the first
            # pass after startup spends a call on every old session.
            return False
        # A brand-new agent that has barely started is almost always fine, and
        # small judges like to call it drift. A stalled one is judged anyway.
        return agent.status is Status.STALLED or agent.tool_calls >= self.cfg.min_tool_calls

    def goalless(self, now: float | None = None) -> int:
        """Agents that would be judged except that no goal was found."""
        now = now if now is not None else self.clock()
        limit = self.cfg.judge_max_idle
        return sum(
            1
            for a in self.monitor.watched_agents()
            if not a.goal_prompt and a.status in JUDGEABLE and a.idle_seconds(now) <= limit
        )

    def judgeable(self, now: float | None = None) -> list[Agent]:
        """Watched agents a judge pass would consider, most recent first."""
        now = now if now is not None else self.clock()
        return [a for a in self.monitor.watched_agents() if self._ready(a, now)]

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

    def _prepare(self, agents: list[Agent] | None = None) -> list[_Pending]:
        """Prompts for every agent whose activity changed since it was last judged."""
        now = self.clock()
        pending: list[_Pending] = []
        for agent in agents if agents is not None else self.judgeable(now):
            sig = signature(agent)
            if sig != agent.eval_signature:
                pending.append((agent, sig, build_prompt(agent, now)))
        return pending

    def _run_calls(self, pending: list[_Pending]) -> list[_Raw]:
        """Make the judge calls (thread pool). Touches no agent state."""
        out: list[_Raw] = []
        workers = min(self.cfg.judge_concurrency, len(pending))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self._call, item[2]): item for item in pending}
            for future in as_completed(futures):
                ev, err, seconds = future.result()
                out.append((*futures[future], ev, err, seconds))
        return out

    def _apply(self, raw: list[_Raw]) -> list[Judgement]:
        """Fold judge replies back into agent state (main thread)."""
        results: list[Judgement] = []
        # as_completed order is nondeterministic. Act in label order so alerts,
        # nudges and the interventions log come out the same on every run.
        for agent, sig, prompt, ev, err, seconds in sorted(raw, key=lambda r: r[0].label):
            self._count(prompt, ev, err, seconds)
            if ev is None:
                log.warning("judge failed for %s: %s", agent.label, err)
                # leave the signature alone so we retry next pass
                results.append(Judgement(agent, error=err))
                continue
            agent.eval_signature = sig
            results.append(self._act(agent, ev))
        return results

    def judge_pass(self, agents: list[Agent] | None = None) -> list[Judgement]:
        """Judge every changed, judgeable agent once, synchronously. Returns what happened.

        Failed judge calls come back as :class:`Judgement` objects with
        ``error`` set, so callers can show them instead of a quiet fleet.
        """
        pending = self._prepare(agents)
        return self._apply(self._run_calls(pending)) if pending else []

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
        elif ev.verdict is Verdict.LOOPING:
            if signals.loop_evidence(agent.recent, MIN_LOOP_REPEATS) is None:
                # Two tries of a flaky network call is a retry, not a loop. A
                # loop claim has to be backed by the counter, like stuck above:
                # a call repeated, an error streak, or one step failing again
                # and again with different flags.
                top = signals.most_repeated_call(agent.recent)
                n = top[1] if top else 0
                result.relabelled = (
                    f"judge said looping; nothing repeated or failed {MIN_LOOP_REPEATS}×"
                    f" (most: {n}×)"
                )
                ev.verdict = Verdict.UNCLEAR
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
                result.nudge_delivered = agent.nudge_delivered
                agent.nudge_delivered = False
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
        if result.intervention and result.intervention.delivered:
            agent.nudge_delivered = True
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
            "judging": self.judging,
            "judging_since": self.judging_since if self.judging else None,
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
