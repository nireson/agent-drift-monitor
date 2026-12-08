"""Judge via any OpenAI-compatible chat completions endpoint.

The default ``base_url`` is a local Ollama server (``http://localhost:11434/v1``),
which makes a free, private judge: nothing leaves the machine. The same code
talks to LM Studio, vLLM, llama.cpp's server, or a hosted provider that speaks
the OpenAI wire format.

Standard library only (``urllib``). The reply is constrained to
:data:`VERDICT_SCHEMA` with ``response_format: json_schema`` where the server
supports it, and parsed leniently either way.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from ..models import Evaluation
from .base import JudgeError
from .prompt import SYSTEM_PROMPT, VERDICT_SCHEMA, parse_verdict

log = logging.getLogger(__name__)

#: (url, body, headers, timeout) -> parsed JSON response
Transport = Callable[[str, bytes, dict[str, str], float], dict[str, Any]]


def _urllib_transport(
    url: str, body: bytes, headers: dict[str, str], timeout: float
) -> dict[str, Any]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:200]
        raise JudgeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except TimeoutError as exc:
        raise JudgeError(f"timed out after {timeout:g}s") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError | socket.timeout):
            raise JudgeError(f"timed out after {timeout:g}s") from exc
        raise JudgeError(f"cannot reach {url}: {exc.reason}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise JudgeError(f"non-JSON response from {url}") from exc


class OpenAICompatJudge:
    name = "openai"

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key_env: str = "",
        timeout: float = 60.0,
        reasoning_effort: str = "none",
        transport: Transport = _urllib_transport,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self.transport = transport

    @property
    def url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def request(self, prompt: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 400,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "verdict", "schema": VERDICT_SCHEMA, "strict": True},
            },
        }
        if self.reasoning_effort:
            # Thinking models (qwen3.x and friends) otherwise spend most of the
            # budget reasoning about a one-line classification.
            body["reasoning_effort"] = self.reasoning_effort
        return body

    def preflight(self, timeout: float = 5.0) -> str | None:
        """Check the endpoint serves ``model``. Returns a problem, or None if fine.

        One cheap ``GET /models`` before a run turns "every call failed with
        HTTP 404" into a single message that says what to do.
        """
        url = f"{self.base_url}/models"
        try:
            req = urllib.request.Request(url, headers=self.headers())
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ids = [m.get("id") for m in json.loads(resp.read()).get("data", [])]
        except JudgeError as exc:
            return str(exc)
        except (OSError, ValueError) as exc:
            problem = f"cannot reach {url}: {getattr(exc, 'reason', exc)}"
            if getattr(exc, "code", None) == 404 and not self.base_url.endswith("/v1"):
                problem += f"; did you mean judge_base_url = {self.base_url + '/v1'!r}?"
            return problem
        if self.model not in ids:
            hint = ""
            if ":11434" in self.base_url:
                hint = f"; run: ollama pull {self.model}"
            return f"model {self.model} is not served at {self.base_url}{hint}"
        return None

    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise JudgeError(f"${self.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def judge(self, prompt: str) -> Evaluation | None:
        body = json.dumps(self.request(prompt)).encode("utf-8")
        data = self.transport(self.url, body, self.headers(), self.timeout)
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise JudgeError("response had no choices[0].message.content") from exc
        ev = parse_verdict(text)
        if ev is not None:
            usage = data.get("usage") or {}
            ev.tokens_in = usage.get("prompt_tokens")
            ev.tokens_out = usage.get("completion_tokens")
        return ev
