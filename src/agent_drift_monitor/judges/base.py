"""The judge interface.

A judge takes a fully built prompt string and returns an :class:`Evaluation`,
or ``None`` when it could not produce one (timeout, bad output, network). The
engine treats ``None`` as "try again next pass" and stays quiet.

Judges receive a string, not an :class:`Agent`, so they can run in a thread
pool without touching shared state.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import Evaluation


@runtime_checkable
class Judge(Protocol):
    name: str

    def judge(self, prompt: str) -> Evaluation | None: ...
