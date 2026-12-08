"""Cheap, deterministic signals computed from an agent's recent activity.

These never decide a verdict on their own. They are passed to the judge as
hard evidence ("the same command failed 4 times in a row") so a small model
does not have to count, and they make the judge's job easier to audit.
"""

from __future__ import annotations

from .models import Agent, Event, Status


def _tool_attempts(events: list[Event]) -> list[tuple[str, bool]]:
    """Pair each tool call with whether its result was an error.

    Results are matched to the most recent unanswered call, which is how
    sequential tool use appears in a transcript.
    """
    attempts: list[tuple[str, bool]] = []
    pending: str | None = None
    for ev in events:
        if ev.kind == "tool_use":
            if pending is not None:
                attempts.append((pending, False))
            pending = ev.summary
        elif ev.kind == "tool_result" and pending is not None:
            attempts.append((pending, ev.is_error))
            pending = None
    return attempts


def repeated_failure(events: list[Event]) -> tuple[str, int] | None:
    """The longest run of the *same* failing tool call at the end of the window."""
    attempts = _tool_attempts(events)
    if not attempts or not attempts[-1][1]:
        return None
    action = attempts[-1][0]
    count = 0
    for summary, failed in reversed(attempts):
        if summary == action and failed:
            count += 1
        elif summary == action:
            break
        # A different call in between (e.g. reading a log) does not break the
        # loop; agents often look at something and then retry the same thing.
    return (action, count) if count >= 2 else None


def error_streak(events: list[Event]) -> int:
    """How many tool results in a row, counting back from the newest, were errors."""
    streak = 0
    for ev in reversed(events):
        if ev.kind != "tool_result":
            continue
        if not ev.is_error:
            break
        streak += 1
    return streak


def collect(agent: Agent, now: float) -> list[str]:
    """Human-readable signals for the judge prompt and the dashboard."""
    out: list[str] = []
    if rep := repeated_failure(agent.recent):
        action, n = rep
        out.append(f"the same tool call failed {n} times: {action}")
    streak = error_streak(agent.recent)
    if streak >= 3:
        out.append(f"the last {streak} tool results were all errors")
    if agent.status is Status.STALLED:
        out.append(f"no activity for {int(agent.idle_seconds(now))}s while mid-task")
    return out
