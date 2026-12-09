"""Pluggable judges. See :mod:`.base` for the interface."""

from __future__ import annotations

from ..config import Config
from .anthropic_api import AnthropicJudge
from .base import Judge, JudgeError
from .claude_cli import ClaudeCliJudge
from .openai_compat import OpenAICompatJudge
from .scripted import ScriptedJudge

__all__ = [
    "AnthropicJudge",
    "ClaudeCliJudge",
    "Judge",
    "JudgeError",
    "OpenAICompatJudge",
    "ScriptedJudge",
    "make_judge",
]


def make_judge(cfg: Config, model: str | None = None) -> Judge:
    """Build the configured judge. Raises :class:`JudgeError` if it cannot be set up."""
    model = model or cfg.judge_model
    if cfg.judge == "anthropic":
        try:
            return AnthropicJudge(
                model=model, timeout=cfg.judge_timeout, api_key_env=cfg.judge_api_key_env
            )
        except RuntimeError as exc:
            raise JudgeError(str(exc)) from exc
    if cfg.judge == "openai":
        return OpenAICompatJudge(
            model=model,
            base_url=cfg.judge_base_url,
            api_key_env=cfg.judge_api_key_env,
            timeout=cfg.judge_timeout,
            reasoning_effort=cfg.judge_reasoning_effort,
        )
    return ClaudeCliJudge(model=model, command=cfg.judge_command, timeout=cfg.judge_timeout)
