"""Replay verdicts a real model gave earlier, keyed by the exact prompt.

The demo's agents and clock are deterministic, so every judge prompt in a demo
run is byte-for-byte the same each time. A run with a real judge can be
recorded (``drift-monitor demo --judge ollama --record FILE``); this judge then
answers the same prompts with that model's own verdicts, offline and free.
The bundled recording is a qwen3.5:9b run through Ollama.

It is a demo device, not a judge for live agents: a prompt it has no recording
for is an error, never a guess.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from importlib import resources
from pathlib import Path
from typing import Any

from ..models import Evaluation, Verdict
from .base import JudgeError
from .prompt import SYSTEM_PROMPT

#: The recording shipped with the package.
BUNDLED = "replay-qwen3.5-9b.json"


def prompt_key(prompt: str) -> str:
    """Hash of the system prompt and this prompt: changing either needs a new recording."""
    return hashlib.sha256((SYSTEM_PROMPT + "\0" + prompt).encode()).hexdigest()[:20]


def load_recording(path: Path | None = None) -> dict[str, Any]:
    if path is None:
        text = resources.files("agent_drift_monitor.data").joinpath(BUNDLED).read_text("utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("verdicts"), dict):
        raise JudgeError(f"not a verdict recording: {path or BUNDLED}")
    return data


class ReplayJudge:
    name = "replay"

    def __init__(self, recording: dict[str, Any]) -> None:
        self.recording = recording
        self.model = str(recording.get("model", "?"))
        self.base_url = str(recording.get("base_url", ""))
        self.recorded_on = str(recording.get("recorded_on", ""))
        self.recorded_seconds = 0.0  # the original calls' latency, summed

    def judge(self, prompt: str) -> Evaluation | None:
        rec = self.recording["verdicts"].get(prompt_key(prompt))
        if rec is None:
            raise JudgeError(
                "no recorded verdict for this prompt (the demo scenario changed?); "
                "re-record with: drift-monitor demo --judge ollama --record FILE"
            )
        self.recorded_seconds += float(rec.get("seconds", 0.0))
        return Evaluation(
            verdict=Verdict(rec["verdict"]),
            confidence=float(rec["confidence"]),
            reasoning=str(rec.get("reasoning", "")),
            nudge=rec.get("nudge"),
            tokens_in=rec.get("tokens_in"),
            tokens_out=rec.get("tokens_out"),
        )


class RecordingJudge:
    """Wraps a real judge and keeps each prompt's verdict for :class:`ReplayJudge`."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name = inner.name
        self.model = getattr(inner, "model", "?")
        self.base_url = getattr(inner, "base_url", "")
        self.verdicts: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def preflight(self) -> str | None:
        check = getattr(self.inner, "preflight", None)
        return check() if callable(check) else None

    def judge(self, prompt: str) -> Evaluation | None:
        started = time.monotonic()
        ev = self.inner.judge(prompt)
        if ev is not None:
            with self._lock:
                self.verdicts[prompt_key(prompt)] = {
                    "verdict": ev.verdict.value,
                    "confidence": ev.confidence,
                    "reasoning": ev.reasoning,
                    "nudge": ev.nudge,
                    "tokens_in": ev.tokens_in,
                    "tokens_out": ev.tokens_out,
                    "seconds": round(time.monotonic() - started, 2),
                }
        return ev

    def save(self, path: Path, merge: bool = True) -> int:
        """Write the recording; with ``merge``, keep verdicts already in ``path``."""
        data: dict[str, Any] = {"verdicts": {}}
        if merge and path.exists():
            data = load_recording(path)
        data.update(
            model=self.model,
            base_url=self.base_url,
            recorded_on=time.strftime("%Y-%m-%d"),
        )
        data["verdicts"].update(self.verdicts)
        path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return len(self.verdicts)
