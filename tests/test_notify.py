from __future__ import annotations

from pathlib import Path

from agent_drift_monitor.config import Config
from agent_drift_monitor.models import Agent, Evaluation, Verdict
from agent_drift_monitor.notify import Notifier
from conftest import T0, FakeClock


def test_alerts_rate_limited_per_agent_and_verdict(cfg: Config) -> None:
    sent: list[tuple[str, str]] = []
    clock = FakeClock(T0)
    cfg.alert_cooldown = 60
    n = Notifier(cfg, sender=lambda t, m: sent.append((t, m)), clock=clock)
    a = Agent("abcdef123", Path("x"), cwd="/home/dev/app")
    looping = Evaluation(Verdict.LOOPING, 0.9, "same error", nudge="stop")
    assert n.consider(a, looping)
    assert not n.consider(a, looping)
    assert n.consider(a, Evaluation(Verdict.STUCK, 0.9, "blocked"))  # new verdict alerts
    clock.now += 61
    assert n.consider(a, Evaluation(Verdict.STUCK, 0.9, "blocked"))
    assert sent[0] == ("app:abcdef12: looping", "stop")
    assert sent[1][1] == "blocked"  # falls back to reasoning without a nudge


def test_non_actionable_verdicts_are_ignored(cfg: Config) -> None:
    sent: list = []
    n = Notifier(cfg, sender=lambda t, m: sent.append(t))
    a = Agent("s", Path("x"))
    assert not n.consider(a, Evaluation(Verdict.ON_TASK, 1.0, "fine"))
    assert sent == []
