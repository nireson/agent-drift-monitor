from __future__ import annotations

from pathlib import Path

from agent_drift_monitor import signals
from agent_drift_monitor.models import Agent, Event, Status
from conftest import T0


def call(summary: str) -> Event:
    return Event(T0, "tool_use", summary, tool=summary.split()[0])


def result(error: bool) -> Event:
    return Event(T0, "tool_result", "boom" if error else "ok", is_error=error)


def test_repeated_failure_counts_same_failing_call() -> None:
    events = [call("Bash make"), result(True), call("Read log"), result(False)]
    events += [call("Bash make"), result(True), call("Bash make"), result(True)]
    assert signals.repeated_failure(events) == ("Bash make", 3)


def test_repeated_failure_stops_at_a_success() -> None:
    events = [call("Bash make"), result(True), call("Bash make"), result(False)]
    events += [call("Bash make"), result(True)]
    assert signals.repeated_failure(events) is None  # only one failure since it last worked


def test_no_failure_when_last_call_succeeded() -> None:
    assert signals.repeated_failure([call("Bash make"), result(False)]) is None
    assert signals.repeated_failure([]) is None


def test_error_streak() -> None:
    events = [result(False), result(True), Event(T0, "text", "hmm"), result(True), result(True)]
    assert signals.error_streak(events) == 3


def test_collect_mentions_stall() -> None:
    agent = Agent("s", Path("x"), status=Status.STALLED, last_activity=T0)
    agent.recent = [call("Bash make"), result(True), call("Bash make"), result(True)]
    found = signals.collect(agent, T0 + 300)
    assert any("failed 2 times" in s for s in found)
    assert any("300s" in s for s in found)
