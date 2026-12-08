"""Judge via the ``claude`` CLI in headless mode (``claude -p``).

No API key needed: it reuses whatever login your Claude Code install has.
Each call is a separate subprocess, so calls can run concurrently. The judge
gets no tools and does not persist its session; older CLI versions that ignore
``--no-session-persistence`` are still caught by the self-eval marker.
"""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Callable, Sequence

from ..models import Evaluation
from .prompt import SYSTEM_PROMPT, parse_verdict

log = logging.getLogger(__name__)

#: (argv, timeout) -> (returncode, stdout)
Runner = Callable[[Sequence[str], float], tuple[int, str]]


def _subprocess_runner(argv: Sequence[str], timeout: float) -> tuple[int, str]:
    try:
        proc = subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("claude CLI judge failed to run: %s", exc)
        return 127, ""
    return proc.returncode, proc.stdout


class ClaudeCliJudge:
    name = "claude-cli"

    def __init__(
        self,
        model: str,
        command: str = "claude",
        timeout: float = 60.0,
        runner: Runner = _subprocess_runner,
    ) -> None:
        self.model = model
        self.command = command
        self.timeout = timeout
        self.runner = runner

    def argv(self, prompt: str) -> list[str]:
        return [
            self.command,
            "-p",
            prompt,
            "--model",
            self.model,
            "--system-prompt",
            SYSTEM_PROMPT,
            "--output-format",
            "text",
            "--tools",
            "",  # the judge only reads; give it no tools
            "--no-session-persistence",  # don't leave a transcript to be supervised
        ]

    def judge(self, prompt: str) -> Evaluation | None:
        rc, out = self.runner(self.argv(prompt), self.timeout)
        if rc != 0:
            log.warning("claude CLI judge exited with %s", rc)
            return None
        return parse_verdict(out)
