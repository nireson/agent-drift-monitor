"""Pluggable judges. See :mod:`.base` for the interface."""

from __future__ import annotations

from ..config import Config
from .anthropic_api import AnthropicJudge
from .base import Judge
from .claude_cli import ClaudeCliJudge
from .scripted import ScriptedJudge

__all__ = ["AnthropicJudge", "ClaudeCliJudge", "Judge", "ScriptedJudge", "make_judge"]


def make_judge(cfg: Config) -> Judge:
    if cfg.judge == "anthropic":
        return AnthropicJudge(model=cfg.judge_model, timeout=cfg.judge_timeout)
    return ClaudeCliJudge(
        model=cfg.judge_model, command=cfg.judge_command, timeout=cfg.judge_timeout
    )
