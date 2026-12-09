"""Judge via the Anthropic Messages API (``pip install 'agent-drift-monitor[api]'``).

Credentials are resolved by the SDK's own chain: ``ANTHROPIC_API_KEY``, or a
profile from ``ant auth login``. This module passes no key. The one exception
is ``judge_api_key_env`` in the config: if you name a different environment
variable there, its value is passed as the key.

The reply is constrained to :data:`VERDICT_SCHEMA` with structured outputs, and
effort is set low: this is a short classification call that runs often, so it
should be cheap and fast.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from ..models import Evaluation
from .base import JudgeError
from .prompt import SYSTEM_PROMPT, VERDICT_SCHEMA, parse_verdict

log = logging.getLogger(__name__)

NO_CREDENTIALS = (
    "no Anthropic credentials: set ANTHROPIC_API_KEY or run 'ant auth login' "
    "(your sign-in may have expired)"
)

# Matched by class name so this module never needs the SDK at import time, and so a move of the
# SDK's private WorkloadIdentityError module (raised when an 'ant auth login' session
# can't be refreshed) cannot break the match.
_CREDENTIAL_ERROR_NAMES = {
    "AuthenticationError",  # 401
    "PermissionDeniedError",  # 403
    "CredentialsError",  # missing or corrupt profile or credentials file
    "WorkloadIdentityError",  # expired or revoked login: the token refresh failed
}


def _is_credential_error(exc: Exception) -> bool:
    """True for the SDK's 'no credentials', 'credentials rejected' and 'login expired' errors."""
    if any(c.__name__ in _CREDENTIAL_ERROR_NAMES for c in type(exc).__mro__):
        return True
    # With nothing configured the SDK raises a bare TypeError at request time.
    return isinstance(exc, TypeError) and "authentication method" in str(exc)


class AnthropicJudge:
    name = "anthropic"

    def __init__(
        self,
        model: str,
        timeout: float = 60.0,
        client: Any | None = None,
        api_key_env: str = "",
    ) -> None:
        self.model = model
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on install
                raise RuntimeError(
                    "the anthropic judge needs the SDK: pip install 'agent-drift-monitor[api]'"
                ) from exc
            kw: dict[str, Any] = {"timeout": timeout}
            if api_key_env:  # explicitly configured: use that variable instead of the chain
                key = os.environ.get(api_key_env)
                if not key:
                    raise JudgeError(f"${api_key_env} is not set ({NO_CREDENTIALS})")
                kw["api_key"] = key
            try:
                client = anthropic.Anthropic(**kw)
            except Exception as exc:
                # A configured but missing or corrupt profile fails here. The SDK's message names
                # the credentials file, so it is not passed on.
                if _is_credential_error(exc):
                    log.warning("anthropic client could not be built: %s", type(exc).__name__)
                    raise JudgeError(NO_CREDENTIALS) from exc
                raise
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
            if _is_credential_error(exc):
                log.warning("anthropic judge has no usable credentials: %s", type(exc).__name__)
                raise JudgeError(NO_CREDENTIALS) from exc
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
