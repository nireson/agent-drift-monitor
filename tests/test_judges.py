from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent_drift_monitor.config import Config
from agent_drift_monitor.judges import (
    AnthropicJudge,
    ClaudeCliJudge,
    JudgeError,
    OpenAICompatJudge,
    ScriptedJudge,
    make_judge,
)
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


def test_claude_cli_judge_failure_raises() -> None:
    judge = ClaudeCliJudge(model="m", runner=lambda argv, timeout: (1, GOOD))
    with pytest.raises(JudgeError, match="exited with status 1"):
        judge.judge("p")


def test_claude_cli_missing_binary_and_timeout_raise() -> None:
    missing = ClaudeCliJudge(model="m", command="/nonexistent/claude")
    with pytest.raises(JudgeError, match="could not run"):
        missing.judge("p")
    slow = ClaudeCliJudge(model="m", command="sleep", timeout=0.2)
    slow.argv = lambda prompt: ["sleep", "5"]  # type: ignore[method-assign]
    with pytest.raises(JudgeError, match="timed out"):
        slow.judge("p")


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


def test_anthropic_judge_errors_and_refusals_raise() -> None:
    with pytest.raises(JudgeError, match="API request failed"):
        AnthropicJudge("m", client=fake_client(error=RuntimeError("down"))).judge("p")
    refused = fake_client(response=response("", stop_reason="refusal"))
    with pytest.raises(JudgeError, match="declined"):
        AnthropicJudge("m", client=refused).judge("p")


class _AuthenticationError(Exception):
    """Stands in for anthropic.AuthenticationError (matched by class name)."""


_AuthenticationError.__name__ = "AuthenticationError"


def test_anthropic_judge_missing_credentials_message() -> None:
    no_creds = TypeError(
        "Could not resolve authentication method. Expected one of api_key, auth_token, "
        "or credentials to be set."
    )
    for exc in (no_creds, _AuthenticationError("401 invalid x-api-key")):
        with pytest.raises(JudgeError, match="ANTHROPIC_API_KEY or run 'ant auth login'"):
            AnthropicJudge("m", client=fake_client(error=exc)).judge("p")
    # other TypeErrors are ordinary failures, not credential problems
    with pytest.raises(JudgeError, match="API request failed"):
        AnthropicJudge("m", client=fake_client(error=TypeError("bad arg"))).judge("p")


SECRET_PATH = "/home/someone/.config/anthropic/credentials/work-profile.json"


def _sdk_errors() -> list[Exception]:
    anthropic = pytest.importorskip("anthropic")
    from anthropic.lib.credentials._workload import WorkloadIdentityError

    return [
        anthropic.CredentialsError(f"Credentials file not found at {SECRET_PATH} (profile 'work')"),
        WorkloadIdentityError("user_oauth refresh failed (HTTP 400): refresh token expired"),
    ]


def test_sdk_credential_errors_get_the_friendly_message_and_log_no_path(
    caplog: pytest.LogCaptureFixture,
) -> None:
    for exc in _sdk_errors():
        caplog.clear()
        with caplog.at_level("DEBUG"), pytest.raises(JudgeError, match="ant auth login") as ei:
            AnthropicJudge("m", client=fake_client(error=exc)).judge("p")
        assert SECRET_PATH not in str(ei.value) and "work-profile" not in str(ei.value)
        assert SECRET_PATH not in caplog.text and "work-profile" not in caplog.text


def test_permission_denied_is_a_credential_problem() -> None:
    exc = type("PermissionDeniedError", (Exception,), {})("403 forbidden")
    with pytest.raises(JudgeError, match="ant auth login"):
        AnthropicJudge("m", client=fake_client(error=exc)).judge("p")


def test_client_construction_failure_is_a_friendly_judge_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    anthropic = pytest.importorskip("anthropic")

    def boom(**kw: Any) -> None:
        raise anthropic.CredentialsError(f"Config file not found at {SECRET_PATH} (profile 'work')")

    monkeypatch.setattr(anthropic, "Anthropic", boom)
    with pytest.raises(JudgeError, match="ant auth login") as ei:
        AnthropicJudge("m")
    assert SECRET_PATH not in str(ei.value)
    cfg = Config()
    cfg.judge = "anthropic"
    with pytest.raises(JudgeError, match="ant auth login"):
        make_judge(cfg)


def test_anthropic_client_built_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    anthropic = pytest.importorskip("anthropic")
    seen: list[dict[str, Any]] = []

    def fake(**kw: Any) -> object:
        seen.append(kw)
        return object()

    monkeypatch.setattr(anthropic, "Anthropic", fake)
    AnthropicJudge("m", timeout=5.0)
    assert seen == [{"timeout": 5.0}]  # no api_key: the SDK's own chain decides


def test_anthropic_explicit_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    anthropic = pytest.importorskip("anthropic")
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: seen.append(kw) or object())
    monkeypatch.setenv("MY_CLAUDE_KEY", "sk-test")
    AnthropicJudge("m", api_key_env="MY_CLAUDE_KEY")
    assert seen[0]["api_key"] == "sk-test"
    monkeypatch.delenv("MY_CLAUDE_KEY")
    with pytest.raises(JudgeError, match=r"\$MY_CLAUDE_KEY is not set"):
        AnthropicJudge("m", api_key_env="MY_CLAUDE_KEY")


# -- OpenAI-compatible (Ollama) ---------------------------------------------


def test_openai_compat_request_and_usage() -> None:
    seen: dict[str, Any] = {}

    def transport(url, body, headers, timeout):
        seen.update(url=url, body=json.loads(body), headers=headers, timeout=timeout)
        return {
            "choices": [{"message": {"content": GOOD}}],
            "usage": {"prompt_tokens": 512, "completion_tokens": 40},
        }

    judge = OpenAICompatJudge("qwen3.5:9b", timeout=12, transport=transport)
    ev = judge.judge("PROMPT")
    assert ev is not None and ev.verdict is Verdict.LOOPING
    assert (ev.tokens_in, ev.tokens_out) == (512, 40)
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    body = seen["body"]
    assert body["model"] == "qwen3.5:9b" and body["temperature"] == 0
    assert body["messages"][1] == {"role": "user", "content": "PROMPT"}
    assert body["response_format"]["json_schema"]["schema"] == VERDICT_SCHEMA
    assert body["reasoning_effort"] == "none"
    assert "Authorization" not in seen["headers"]


def test_openai_compat_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def transport(url, body, headers, timeout):
        seen.update(headers)
        return {"choices": [{"message": {"content": GOOD}}]}

    judge = OpenAICompatJudge("m", api_key_env="MY_KEY", reasoning_effort="", transport=transport)
    with pytest.raises(JudgeError, match="MY_KEY"):
        judge.judge("p")
    monkeypatch.setenv("MY_KEY", "sk-test")
    judge.judge("p")
    assert seen["Authorization"] == "Bearer sk-test"
    assert "reasoning_effort" not in judge.request("p")


def test_openai_compat_bad_responses_raise() -> None:
    judge = OpenAICompatJudge("m", transport=lambda *a: {"error": "model not found"})
    with pytest.raises(JudgeError, match="no choices"):
        judge.judge("p")


def test_openai_compat_unreachable_server_raises() -> None:
    judge = OpenAICompatJudge("m", base_url="http://127.0.0.1:9/v1", timeout=2)
    with pytest.raises(JudgeError, match=r"cannot reach|timed out"):
        judge.judge("p")


# -- factory / scripted ---------------------------------------------------


def test_make_judge_picks_backend(cfg: Config) -> None:
    assert isinstance(make_judge(cfg), ClaudeCliJudge)
    cfg.judge = "openai"
    judge = make_judge(cfg, model="qwen3.5:9b")
    assert isinstance(judge, OpenAICompatJudge) and judge.model == "qwen3.5:9b"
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
