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
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from .config import Config
from .intervention import Intervener, Intervention, make_intervener
from .judges import Judge, make_judge
from .judges.prompt import build_prompt, signature
from .models import Agent, Evaluation, Status
from .monitor import Monitor
from .notify import Notifier

log = logging.getLogger("agent_drift_monitor")

#: Only spend judge calls on agents that are working or went quiet mid-task.
JUDGEABLE = frozenset({Status.ACTIVE, Status.STALLED})


@dataclass
class Judgement:
    """What happened to one agent in a judge pass."""

    agent: Agent
    evaluation: Evaluation
    alerted: bool = False
    intervention: Intervention | None = None


class Engine:
    def __init__(
        self,
        config: Config,
        judge: Judge | None = None,
        notifier: Notifier | None = None,
        intervener: Intervener | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.cfg = config
        self.clock = clock
        self.monitor = Monitor(config, clock=clock)
        self.judge = judge or make_judge(config)
        self.notifier = notifier or Notifier(config, clock=clock)
        self.intervener = intervener or make_intervener(config, clock=clock)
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
                    self.judge_pass()
                    next_eval = started + self.cfg.eval_interval
                    self.write_status()
            except Exception:  # keep the daemon alive through transient errors
                log.exception("cycle failed")
            time.sleep(max(0.0, self.cfg.poll_interval - (self.clock() - started)))
        log.info("stopped")

    # -- judging ---------------------------------------------------------

    def judge_pass(self) -> list[Judgement]:
        """Judge every changed, judgeable agent once. Returns what happened."""
        now = self.clock()
        pending: list[tuple[Agent, str, str]] = []
        for agent in self.monitor.watched_agents():
            if agent.status not in JUDGEABLE:
                continue
            sig = signature(agent)
            if sig != agent.eval_signature:
                pending.append((agent, sig, build_prompt(agent, now)))
        if not pending:
            return []

        results: list[Judgement] = []
        workers = min(self.cfg.judge_concurrency, len(pending))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.judge.judge, prompt): (a, s) for a, s, prompt in pending}
            for future in as_completed(futures):
                agent, sig = futures[future]
                try:
                    ev = future.result()
                except Exception:
                    log.exception("judge raised for %s", agent.label)
                    continue
                if ev is None:
                    continue  # leave the signature alone so we retry next pass
                agent.eval_signature = sig
                agent.last_eval = ev
                results.append(self._act(agent, ev))
        # as_completed order is nondeterministic; keep output stable
        results.sort(key=lambda j: j.agent.label)
        return results

    def _act(self, agent: Agent, ev: Evaluation) -> Judgement:
        log.info(
            "judged %s -> %s (%.2f) %s", agent.label, ev.verdict.value, ev.confidence, ev.reasoning
        )
        result = Judgement(agent, ev)
        if not ev.actionable or ev.confidence < self.cfg.min_confidence:
            return result
        result.alerted = self.notifier.consider(agent, ev)
        result.intervention = self.intervener.intervene(agent, ev)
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
            "judge": f"{self.judge.name} ({self.cfg.judge_model})",
            "counts": counts,
            "agents": [a.to_dict(now) for a in agents],
        }

    def write_status(self) -> None:
        self.cfg.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.cfg.status_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.snapshot(), indent=2))
        tmp.replace(self.cfg.status_file)
