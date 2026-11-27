"""OpenAI-compatible chat client for the local freellmapi router.

The `openai` SDK is used only as an HTTP client. We do our own retries (§4.3.7) and read
the `X-Routed-Via` header to know which provider/model actually answered.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
import openai
from openai import OpenAI

from analyser.config import Settings, get_settings

log = logging.getLogger(__name__)

BACKOFF_S = (1.0, 3.0)
RATE_LIMIT_WAIT_S = 5.0


class LLMError(RuntimeError):
    """The LLM call failed (bad request, server errors after retries, timeouts)."""


class LLMUnavailable(LLMError):
    """The endpoint cannot be reached at all (connection refused, DNS, …)."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    parse_error: str | None = None

    def to_message(self) -> dict[str, Any]:
        """The assistant-message form of this call (OpenAI format)."""
        raw = self.raw_arguments or json.dumps(self.arguments, separators=(",", ":"))
        return {"id": self.id, "type": "function", "function": {"name": self.name, "arguments": raw}}


@dataclass
class LLMResponse:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    routed_via: str | None = None
    model: str | None = None
    usage: dict[str, Any] | None = None
    latency_ms: float = 0.0
    finish_reason: str | None = None

    def json(self) -> dict[str, Any] | None:
        """The JSON object in `content` (tolerates ```json fences and surrounding prose)."""
        return extract_json(self.content)

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "tool_calls": [
                {"id": c.id, "name": c.name, "arguments": c.arguments, "parse_error": c.parse_error}
                for c in self.tool_calls
            ],
            "routed_via": self.routed_via,
            "model": self.model,
            "usage": self.usage,
            "latency_ms": round(self.latency_ms, 1),
            "finish_reason": self.finish_reason,
        }


def extract_json(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    t = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, re.S)
    candidates = [fence.group(1)] if fence else []
    candidates.append(t)
    start, end = t.find("{"), t.rfind("}")
    if 0 <= start < end:
        candidates.append(t[start : end + 1])
    for c in candidates:
        try:
            obj = json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_arguments(raw: str | dict | None) -> tuple[dict[str, Any], str | None]:
    """Tool-call arguments → dict, or ({}, error message)."""
    if isinstance(raw, dict):
        return raw, None
    if raw is None or not str(raw).strip():
        return {}, None
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        return {}, f"Arguments are not valid JSON ({exc.msg} at position {exc.pos})."
    if not isinstance(obj, dict):
        return {}, "Arguments must be a JSON object."
    return obj, None


class LLMClient:
    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.settings = settings or get_settings()
        self.model = self.settings.llm_model
        self._sleep = sleep
        self._client = OpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key or "missing-key",
            timeout=self.settings.llm_timeout_s,
            max_retries=0,
            http_client=http_client,
        )
        self._no_json_mode: set[str] = set()

    # ------------------------------------------------------------ public

    def list_models(self) -> list[str]:
        try:
            return [m.id for m in self._client.models.list()]
        except openai.APIConnectionError as exc:
            raise LLMUnavailable(self._unreachable(exc)) from exc
        except openai.APIError as exc:
            raise LLMError(f"Could not list models: {exc}") from exc

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        temperature: float = 0,
        max_tokens: int = 800,
        json_mode: bool = False,
        seed: int | None = 7,
        model: str | None = None,
    ) -> LLMResponse:
        model = model or self.model
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            kwargs["seed"] = seed
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        if json_mode and model not in self._no_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            return self._call(kwargs)
        except openai.BadRequestError as exc:
            if "response_format" not in kwargs:
                raise LLMError(f"The LLM rejected the request: {_message(exc)}") from exc
            log.info("Model %s rejected JSON mode; retrying without it", model)
            self._no_json_mode.add(model)
            kwargs.pop("response_format")
            try:
                return self._call(kwargs)
            except openai.BadRequestError as exc2:
                raise LLMError(f"The LLM rejected the request: {_message(exc2)}") from exc2

    # ------------------------------------------------------------ internals

    def _call(self, kwargs: dict[str, Any]) -> LLMResponse:
        attempt, rate_limited = 0, False
        while True:
            started = time.perf_counter()
            try:
                raw = self._client.chat.completions.with_raw_response.create(**kwargs)
                completion = raw.parse()
                return self._to_response(completion, raw.headers, (time.perf_counter() - started) * 1000)
            except openai.BadRequestError:
                raise
            except openai.RateLimitError as exc:
                if rate_limited:
                    raise LLMError("Rate limited by every available model; try again later.") from exc
                rate_limited = True
                self._sleep(RATE_LIMIT_WAIT_S)
            except openai.APITimeoutError as exc:
                if attempt >= self.settings.llm_max_retries:
                    raise LLMError(f"The LLM did not answer within {self.settings.llm_timeout_s:g} s.") from exc
                self._sleep(BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)])
                attempt += 1
            except openai.APIConnectionError as exc:
                if attempt >= self.settings.llm_max_retries:
                    raise LLMUnavailable(self._unreachable(exc)) from exc
                self._sleep(BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)])
                attempt += 1
            except openai.APIStatusError as exc:
                if exc.status_code < 500 or attempt >= self.settings.llm_max_retries:
                    raise LLMError(f"LLM error {exc.status_code}: {_message(exc)}") from exc
                self._sleep(BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)])
                attempt += 1

    def _to_response(self, completion: Any, headers: Any, latency_ms: float) -> LLMResponse:
        if not getattr(completion, "choices", None):
            raise LLMError("The LLM returned no choices.")
        choice = completion.choices[0]
        msg = choice.message
        calls: list[ToolCall] = []
        for i, tc in enumerate(getattr(msg, "tool_calls", None) or []):
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            raw_args = fn.arguments if isinstance(fn.arguments, str) else json.dumps(fn.arguments)
            args, err = parse_arguments(raw_args)
            calls.append(ToolCall(id=tc.id or f"call_{i}", name=fn.name, arguments=args, raw_arguments=raw_args,
                                  parse_error=err))
        usage = completion.usage.model_dump() if getattr(completion, "usage", None) else None
        return LLMResponse(
            content=msg.content,
            tool_calls=calls,
            routed_via=headers.get("x-routed-via") if headers is not None else None,
            model=getattr(completion, "model", None),
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=choice.finish_reason,
        )

    def _unreachable(self, exc: Exception) -> str:
        return f"The AI service isn't reachable at {self.settings.llm_base_url} ({type(exc).__name__})."


def _message(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    return str(exc)
