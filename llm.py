"""Thin Cohere client: chat, tool calling, JSON output and embeddings.

Free trial keys allow about 20 chat calls a minute, so rate-limit replies are
retried with a pause. Every failure surfaces as ``LLMError`` with a message that
is safe to show: it never contains the key or the raw API response.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import cohere
import httpx

CHAT_MODEL = os.environ.get("COHERE_MODEL", "command-a-03-2025")
EMBED_MODEL = os.environ.get("COHERE_EMBED_MODEL", "embed-v4.0")
EMBED_DIMENSION = 512
EMBED_BATCH = 96  # API maximum per call
RETRY_WAITS = (10, 20, 40)  # seconds; long enough for a per-minute limit to clear


class LLMError(RuntimeError):
    """A Cohere call failed; the message is safe to show to a user."""


@dataclass
class Reply:
    """One model turn: either final text, or a plan plus tool calls."""

    text: str = ""
    plan: str = ""
    tool_calls: list[dict] = field(default_factory=list)  # {"id", "name", "args"}


def _text_of(message) -> str:
    parts = [getattr(item, "text", None) for item in (message.content or [])]
    return "".join(p for p in parts if p).strip()


class CohereLLM:
    def __init__(self, api_key: str, model: str = CHAT_MODEL, httpx_client=None, sleep=time.sleep):
        self._client = cohere.ClientV2(api_key=api_key, httpx_client=httpx_client, timeout=120)
        self.model = model
        self._sleep = sleep
        self.calls = 0  # shown in the UI so free-tier usage is visible

    def _call(self, func, **kwargs):
        for wait in (*RETRY_WAITS, None):
            try:
                self.calls += 1
                return func(**kwargs, request_options={"max_retries": 0})
            except cohere.TooManyRequestsError:
                if wait is None:
                    raise LLMError("Cohere's rate limit was reached. Trial keys allow about 20 chat "
                                   "calls a minute and have a monthly cap. Wait a minute and retry.") from None
                self._sleep(wait)
            except (cohere.UnauthorizedError, cohere.ForbiddenError):
                raise LLMError("Cohere rejected the API key.") from None
            except cohere.NotFoundError:
                raise LLMError("Cohere does not offer the configured model to this key.") from None
            except (cohere.core.api_error.ApiError, httpx.HTTPError) as exc:
                raise LLMError(f"The Cohere request failed ({type(exc).__name__}).") from None

    def check_key(self) -> None:
        """Raise ``LLMError`` if the key does not work."""
        self._call(self._client.models.list, page_size=1)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        kwargs = {"tools": tools} if tools else {}
        message = self._call(self._client.chat, model=self.model, messages=messages,
                             temperature=0.2, **kwargs).message
        calls = []
        for call in message.tool_calls or []:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None  # reported back to the model as a tool error
            calls.append({"id": call.id, "name": call.function.name, "args": args})
        return Reply(text=_text_of(message), plan=message.tool_plan or "", tool_calls=calls)

    def json(self, system: str, user: str, schema: dict) -> dict:
        """Ask for output that follows ``schema``."""
        response = self._call(
            self._client.chat, model=self.model, temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object", "json_schema": schema},
        )
        try:
            data = json.loads(_text_of(response.message))
        except json.JSONDecodeError:
            raise LLMError("Cohere returned an incomplete JSON answer.") from None
        if not isinstance(data, dict):
            raise LLMError("Cohere returned JSON in an unexpected shape.")
        return data

    def embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        """Embed texts; ``input_type`` is ``search_document`` or ``search_query``."""
        vectors: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH):
            response = self._call(
                self._client.embed, model=EMBED_MODEL, input_type=input_type,
                texts=texts[i:i + EMBED_BATCH], embedding_types=["float"],
                output_dimension=EMBED_DIMENSION,
            )
            vectors.extend(response.embeddings.float_ or [])
        if len(vectors) != len(texts):
            raise LLMError("Cohere returned an unexpected number of embeddings.")
        return vectors
