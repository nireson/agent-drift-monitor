"""What the judge costs, in tokens and (for Claude) dollars.

Prices are Claude Haiku 5.5 list prices for prompts under 100k tokens, per
million tokens, from the Claude pricing docs as of December 2026. Judge prompts
are around 1k tokens, so the long-context rate never applies. Through the
``claude-cli`` backend the calls count against your Claude Code plan instead;
the dollar figure is what the same calls would cost on the API.
"""

from __future__ import annotations

from typing import Protocol

HAIKU_INPUT_PER_MTOK = 0.10
HAIKU_OUTPUT_PER_MTOK = 0.50
#: Typical reply size when the backend does not report usage.
EST_OUTPUT_TOKENS = 80


class _Stats(Protocol):
    calls: int
    errors: int
    tokens_out: int

    @property
    def est_tokens_in(self) -> int: ...


class _Judge(Protocol):
    name: str


def haiku_dollars(tokens_in: int, tokens_out: int) -> float:
    return (tokens_in * HAIKU_INPUT_PER_MTOK + tokens_out * HAIKU_OUTPUT_PER_MTOK) / 1e6


def cost_line(judge: _Judge, stats: _Stats) -> str:
    out_tokens = stats.tokens_out or (stats.calls - stats.errors) * EST_OUTPUT_TOKENS
    at_haiku = haiku_dollars(stats.est_tokens_in, out_tokens)
    if judge.name in ("scripted", "openai", "replay"):
        what = {"openai": "local judge", "replay": "local judge (replayed)"}.get(
            judge.name, "scripted judge"
        )
        return f"{what}: $0 (on Haiku 5.5: ~${at_haiku:.4f})"
    return f"~${at_haiku:.4f} at Haiku 5.5 API prices"
