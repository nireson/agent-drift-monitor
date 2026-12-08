"""Judge via the Anthropic Messages API (``pip install 'agent-drift-monitor[api]'``).

Credentials are resolved by the SDK as usual: ``ANTHROPIC_API_KEY``, or a
profile from ``ant auth login``.

The reply is constrained to :data:`VERDICT_SCHEMA` with structured outputs, and
effort is set low: this is a short classification call that runs often, so it
should be cheap and fast.
"""

from __future__ import annotations

import logging
from typing import Any

from ..models import Evaluation
from .base import JudgeError
from .prompt import SYSTEM_PROMPT, VERDICT_SCHEMA, parse_verdict

log = logging.getLogger(__name__)


class AnthropicJudge:
    name = "anthropic"

    def __init__(self, model: str, timeout: float = 60.0, client: Any | None = None) -> None:
        self.model = model
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on install
                raise RuntimeError(
                    "the anthropic judge needs the SDK: pip install 'agent-drift-monitor[api]'"
                ) from exc
            client = anthropic.Anthropic(timeout=timeout)
        self.client = client

    def request(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "max_tokens": 2048,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {
                "effort": "low",
                "format": {"type": "json_schema", "schema": VERDICT_SCHEMA},
            },
        }

    def judge(self, prompt: str) -> Evaluation | None:
        try:
            response = self.client.messages.create(**self.request(prompt))
        except Exception as exc:  # network, auth, rate limit: report it, retry next pass
            log.warning("anthropic judge request failed: %s: %s", type(exc).__name__, exc)
            raise JudgeError(f"API request failed: {type(exc).__name__}") from exc
        if getattr(response, "stop_reason", None) == "refusal":
            log.warning("anthropic judge declined the request")
            raise JudgeError("the model declined the request")
        text = "".join(
            getattr(block, "text", "")
            for block in response.content
            if getattr(block, "type", None) == "text"
        )
        ev = parse_verdict(text)
        usage = getattr(response, "usage", None)
        if ev is not None and usage is not None:
            ev.tokens_in = getattr(usage, "input_tokens", None)
            ev.tokens_out = getattr(usage, "output_tokens", None)
        return ev
