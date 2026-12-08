"""The judge interface.

A judge takes a fully built prompt string and returns an :class:`Evaluation`.
When it cannot produce one it raises :class:`JudgeError` with a short reason
("timed out after 60s", "HTTP 503"), or returns ``None`` if the reply was not
usable. The engine counts both as judge failures, shows them in the demo,
``watch`` output and ``status.json``, and tries the agent again next pass. A
supervisor that hides its own failures would look exactly like a quiet fleet.

Judges receive a string, not an :class:`Agent`, so they can run in a thread
pool without touching shared state.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import Evaluation


class JudgeError(RuntimeError):
    """The judge could not return a verdict. The message is shown to the user."""


@runtime_checkable
class Judge(Protocol):
    name: str

    def judge(self, prompt: str) -> Evaluation | None: ...
