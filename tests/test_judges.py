from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent_drift_monitor.config import Config
from agent_drift_monitor.judges import AnthropicJudge, ClaudeCliJudge, ScriptedJudge, make_judge
from agent_drift_monitor.judges.prompt import (
    SELF_EVAL_MARKER,
    VERDICT_SCHEMA,
    build_prompt,
    parse_verdict,
    signature,
)
from agent_drift_monitor.judges.scripted import Rule
from agent_drift_monitor.models import Agent, Event, Status, Verdict
from conftest import T0

GOOD = json.dumps(
    {"verdict": "looping", "confidence": 0.8, "reasoning": "same error", "nudge": "try X"}
)


def agent() -> Agent:
    a = Agent("abcdef1234", Path("x"), cwd="/home/dev/app", goal_prompt="Fix the build")
    a.status = Status.ACTIVE
    a.last_activity = T0
    a.recent = [
        Event(T0, "tool_use", "Bash make", tool="Bash"),
        Event(T0, "tool_result", "error 2", is_error=True),
    ]
    return a


# -- prompt ---------------------------------------------------------------


def test_prompt_contains_marker_goal_and_activity() -> None:
    p = build_prompt(agent(), T0 + 10)
    assert p.startswith(SELF_EVAL_MARKER)
    assert "GOAL:\nFix the build" in p
    assert "[TOOL_RESULT ERROR] error 2" in p
    assert "idle=10s" in p
    assert "AUTOMATIC SIGNALS:\n- none" in p


def test_signature_tracks_activity_and_status() -> None:
    a = agent()
    s1 = signature(a)
    assert signature(a) == s1
    a.status = Status.STALLED
    s2 = signature(a)
    assert s2 != s1
    a.recent.append(Event(T0, "text", "hi"))
    assert signature(a) != s2


@pytest.mark.parametrize(
    "text",
    [GOOD, f"Here you go:\n```json\n{GOOD}\n```", f"  {GOOD}  "],
)
def test_parse_verdict_tolerates_wrapping(text: str) -> None:
    ev = parse_verdict(text)
    assert ev is not None
    assert ev.verdict is Verdict.LOOPING and ev.nudge == "try X" and ev.confidence == 0.8


def test_parse_verdict_normalises_bad_fields() -> None:
    ev = parse_verdict('{"verdict": "confused", "confidence": "high", "nudge": "null"}')
    assert ev is not None
    assert ev.verdict is Verdict.UNCLEAR and ev.confidence == 0.0 and ev.nudge is None
    clamped = parse_verdict('{"verdict": "on_task", "confidence": 7}')
    assert clamped is not None and clamped.confidence == 1.0


@pytest.mark.parametrize("text", ["", "no json here", "{broken", "[1]"])
def test_parse_verdict_rejects_garbage(text: str) -> None:
    assert parse_verdict(text) is None


def test_schema_lists_every_verdict() -> None:
    assert set(VERDICT_SCHEMA["properties"]["verdict"]["enum"]) == {v.value for v in Verdict}


# -- claude CLI -----------------------------------------------------------


def test_claude_cli_judge_builds_headless_call() -> None:
    seen: list[list[str]] = []

    def runner(argv, timeout):
        seen.append(list(argv))
        return 0, GOOD

    judge = ClaudeCliJudge(model="claude-haiku-5-5", runner=runner)
    ev = judge.judge("PROMPT")
    assert ev is not None and ev.verdict is Verdict.LOOPING
    argv = seen[0]
    assert argv[:3] == ["claude", "-p", "PROMPT"]
    assert argv[argv.index("--model") + 1] == "claude-haiku-5-5"
    assert argv[argv.index("--tools") + 1] == ""
    assert "--no-session-persistence" in argv


def test_claude_cli_judge_failure_returns_none() -> None:
    judge = ClaudeCliJudge(model="m", runner=lambda argv, timeout: (1, GOOD))
    assert judge.judge("p") is None


# -- Anthropic API --------------------------------------------------------


class FakeMessages:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def fake_client(**kw: Any) -> SimpleNamespace:
    return SimpleNamespace(messages=FakeMessages(**kw))


def response(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
    )


def test_anthropic_judge_request_shape() -> None:
    client = fake_client(response=response(GOOD))
    judge = AnthropicJudge(model="claude-haiku-5-5", client=client)
    ev = judge.judge("PROMPT")
    assert ev is not None and ev.verdict is Verdict.LOOPING
    kw = client.messages.kwargs
    assert kw["model"] == "claude-haiku-5-5"
    assert kw["messages"] == [{"role": "user", "content": "PROMPT"}]
    assert kw["output_config"]["effort"] == "low"
    assert kw["output_config"]["format"]["schema"] == VERDICT_SCHEMA


def test_anthropic_judge_errors_and_refusals_return_none() -> None:
    assert AnthropicJudge("m", client=fake_client(error=RuntimeError("down"))).judge("p") is None
    refused = fake_client(response=response("", stop_reason="refusal"))
    assert AnthropicJudge("m", client=refused).judge("p") is None


# -- factory / scripted ---------------------------------------------------


def test_make_judge_picks_backend(cfg: Config) -> None:
    assert isinstance(make_judge(cfg), ClaudeCliJudge)
    cfg.judge = "anthropic"
    pytest.importorskip("anthropic")
    assert isinstance(make_judge(cfg), AnthropicJudge)


def test_scripted_judge_rules() -> None:
    judge = ScriptedJudge(
        [
            Rule("error 2", Verdict.LOOPING, "r", "n", min_count=2),
            Rule("make", Verdict.STUCK, "r", requires="status=stalled"),
        ]
    )
    a = agent()
    assert judge.judge(build_prompt(a, T0)).verdict is Verdict.ON_TASK  # type: ignore[union-attr]
    a.status = Status.STALLED
    assert judge.judge(build_prompt(a, T0)).verdict is Verdict.STUCK  # type: ignore[union-attr]
    a.recent += a.recent
    assert judge.judge(build_prompt(a, T0)).verdict is Verdict.LOOPING  # type: ignore[union-attr]
