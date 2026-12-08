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


def most_repeated_call(events: list[Event]) -> tuple[str, int] | None:
    """The tool call made most often in the window, with its count."""
    counts: dict[str, int] = {}
    for ev in events:
        if ev.kind == "tool_use":
            counts[ev.summary] = counts.get(ev.summary, 0) + 1
    if not counts:
        return None
    summary = max(counts, key=lambda k: counts[k])
    return summary, counts[summary]


def running_call(events: list[Event]) -> str | None:
    """The newest tool call if it has no result yet (a long command still running)."""
    for ev in reversed(events):
        if ev.kind == "tool_result":
            return None
        if ev.kind == "tool_use":
            return ev.summary
    return None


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
        idle = int(agent.idle_seconds(now))
        if call := running_call(agent.recent):
            # Claude Code writes a tool's result only when it returns, so a long
            # test run looks exactly like this. Say so rather than "went quiet".
            out.append(f"a tool call has been running for {idle}s with no result yet: {call}")
        else:
            out.append(f"no activity for {idle}s while mid-task")
    return out
