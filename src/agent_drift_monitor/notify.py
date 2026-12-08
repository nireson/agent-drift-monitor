"""Desktop alerts for actionable verdicts.

Uses ``osascript`` on macOS and ``notify-send`` on Linux when available, and
does nothing otherwise. Rate-limited per agent so an agent that stays in a bad
state does not produce a stream of popups.
"""

from __future__ import annotations

import contextlib
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence

from .config import Config
from .models import Agent, Evaluation, Verdict

Sender = Callable[[str, str], None]


def _run(argv: Sequence[str]) -> None:
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(list(argv), capture_output=True, timeout=5)


def desktop_sender() -> Sender | None:
    """A function that shows a desktop notification, or None if unsupported."""
    if sys.platform == "darwin" and (osascript := shutil.which("osascript")):
        # Pass title and message as argv so their content is never parsed as script.
        script = [
            "-e", "on run argv",
            "-e", "display notification (item 2 of argv) with title (item 1 of argv)",
            "-e", "end run",
        ]  # fmt: skip

        def mac(title: str, message: str) -> None:
            _run([osascript, *script, title, message])

        return mac
    if notify_send := shutil.which("notify-send"):

        def linux(title: str, message: str) -> None:
            _run([notify_send, "--app-name=agent-drift-monitor", title, message])

        return linux
    return None


class Notifier:
    def __init__(
        self,
        config: Config,
        sender: Sender | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.cfg = config
        self.sender = (
            sender if sender is not None else (desktop_sender() if config.notify else None)
        )
        self.clock = clock
        self._last: dict[str, tuple[Verdict, float]] = {}

    def consider(self, agent: Agent, ev: Evaluation) -> bool:
        """Alert if the verdict is actionable and not in cooldown. Returns True if alerted."""
        if not ev.actionable:
            return False
        now = self.clock()
        prev = self._last.get(agent.session_id)
        if prev and prev[0] == ev.verdict and now - prev[1] < self.cfg.alert_cooldown:
            return False
        self._last[agent.session_id] = (ev.verdict, now)
        if self.sender:
            self.sender(f"{agent.label}: {ev.verdict.value}", (ev.nudge or ev.reasoning)[:200])
        return True
