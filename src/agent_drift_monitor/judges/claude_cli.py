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
from .base import JudgeError
from .prompt import SYSTEM_PROMPT, parse_verdict

log = logging.getLogger(__name__)

#: (argv, timeout) -> (returncode, stdout)
Runner = Callable[[Sequence[str], float], tuple[int, str]]


def _subprocess_runner(argv: Sequence[str], timeout: float) -> tuple[int, str]:
    try:
        proc = subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise JudgeError(f"timed out after {timeout:g}s") from exc
    except OSError as exc:
        raise JudgeError(f"could not run {argv[0]!r}: {exc.strerror or exc}") from exc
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
            raise JudgeError(f"{self.command} exited with status {rc}")
        return parse_verdict(out)
