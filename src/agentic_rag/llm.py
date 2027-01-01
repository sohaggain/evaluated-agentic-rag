"""A small client for any server with an OpenAI-compatible chat API."""

import json
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import Settings

Json = dict[str, Any]


class LLMError(RuntimeError):
    """The model could not be reached, or did not return usable JSON."""


@dataclass
class Usage:
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0


class LLM:
    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        key = settings.llm_api_key
        self.client = client or httpx.Client(
            headers={"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}
        )

    def ask(self, system: str, user: str, schema: Json, usage: Usage, deadline: float) -> Json:
        """One reply that follows the schema. Tries three times, and never past the deadline."""
        problem = "no time left"
        for attempt in range(3):
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                reply = self.client.post(
                    self.settings.llm_url.rstrip("/") + "/chat/completions",
                    timeout=min(left, self.settings.llm_timeout_seconds),
                    json={
                        "model": self.settings.llm_model,
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                        # The same words again would give the same broken reply, so a retry may vary a little.
                        "temperature": 0.3 if attempt else 0,
                        "max_tokens": 700,
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "reply", "strict": True, "schema": schema},
                        },
                    }
                    | self.settings.llm_options,
                )
                if reply.status_code in {400, 401, 403, 404, 422}:
                    raise LLMError(f"the model server answered HTTP {reply.status_code}")  # trying again cannot help
                reply.raise_for_status()
                body = reply.json()
                used = body.get("usage") or {}
                usage.calls += 1
                usage.tokens_in += used.get("prompt_tokens", 0)
                usage.tokens_out += used.get("completion_tokens", 0)
                content = json.loads(body["choices"][0]["message"]["content"])
                if missing := [k for k in schema["required"] if k not in content]:
                    raise ValueError(f"missing {missing}")
                return dict(content)
            except httpx.HTTPError as exc:
                problem = type(exc).__name__
                time.sleep(max(0, min(random.uniform(0, 2**attempt), deadline - time.monotonic())))  # noqa: S311
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                problem = f"unusable reply: {type(exc).__name__}"
        raise LLMError(problem)
