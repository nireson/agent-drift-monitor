"""An offline, deterministic judge driven by trigger rules.

This is not a real judge. It exists so the demo runs with no login, no API key
and no cost, and so tests can drive the engine end to end. It looks at the
newest lines of the activity section of the prompt and returns the verdict of
the first rule whose trigger text appears there.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Evaluation, Verdict


@dataclass(frozen=True)
class Rule:
    trigger: str
    verdict: Verdict
    reasoning: str
    nudge: str | None = None
    confidence: float = 0.9
    min_count: int = 1
    requires: str | None = None


class ScriptedJudge:
    name = "scripted"

    def __init__(self, rules: list[Rule], window: int = 6) -> None:
        self.rules = rules
        self.window = window

    def judge(self, prompt: str) -> Evaluation | None:
        _, _, activity = prompt.partition("RECENT ACTIVITY")
        tail = "\n".join(activity.strip().splitlines()[-self.window :])
        for rule in self.rules:
            if rule.requires and rule.requires not in prompt:
                continue
            if tail.count(rule.trigger) >= rule.min_count:
                return Evaluation(
                    verdict=rule.verdict,
                    confidence=rule.confidence,
                    reasoning=rule.reasoning,
                    nudge=rule.nudge,
                )
        return Evaluation(
            verdict=Verdict.ON_TASK,
            confidence=0.7,
            reasoning="Recent actions are consistent with the goal.",
        )
