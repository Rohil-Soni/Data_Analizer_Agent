"""FakeLLM: same interface as LLMClient, scripted. Used by tests, evals and the UI test."""

from __future__ import annotations

import json
from typing import Any, Callable, Iterable

from analyser.llm.client import LLMError, LLMResponse, LLMUnavailable, ToolCall, parse_arguments

Responder = Callable[[list[dict[str, Any]], dict[str, Any]], "LLMResponse | dict | str"]


class FakeLLM:
    """Replays scripted responses (a list) or computes them (a function of messages, kwargs).

    Items may be an LLMResponse, a dict (taken as a JSON reply), a str (text reply), or an
    Exception instance (raised). Every request is recorded in `.requests`.
    """

    model = "fake"

    def __init__(self, responses: Iterable[Any] | Responder | None = None, model: str = "fake"):
        self.model = model
        self.requests: list[dict[str, Any]] = []
        if callable(responses):
            self._fn: Responder | None = responses
            self._queue: list[Any] = []
        else:
            self._fn = None
            self._queue = list(responses or [])

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.requests.append({"messages": json.loads(json.dumps(messages, default=str)), **kwargs})
        if self._fn is not None:
            item = self._fn(messages, kwargs)
        elif self._queue:
            item = self._queue.pop(0)
        else:
            raise LLMError("FakeLLM ran out of scripted responses.")
        if isinstance(item, Exception):
            raise item
        return _coerce(item, self.model)

    def list_models(self) -> list[str]:
        return [self.model]

    # ------------------------------------------------------------ builders

    @staticmethod
    def call(name: str, arguments: dict[str, Any] | str | None = None, call_id: str | None = None) -> ToolCall:
        raw = arguments if isinstance(arguments, str) else json.dumps(arguments or {})
        args, err = parse_arguments(raw)
        return ToolCall(id=call_id or f"call_{name}_{abs(hash(raw)) % 10_000}", name=name, arguments=args,
                        raw_arguments=raw, parse_error=err)

    @classmethod
    def tools(cls, *calls: tuple[str, dict[str, Any] | str]) -> LLMResponse:
        """A turn with one or more tool calls: FakeLLM.tools(("aggregate", {...}), ...)."""
        return LLMResponse(
            tool_calls=[cls.call(n, a, call_id=f"call_{i}_{n}") for i, (n, a) in enumerate(calls)],
            finish_reason="tool_calls",
            routed_via="fake/fake-model",
            model="fake",
        )

    @staticmethod
    def text(content: str) -> LLMResponse:
        return LLMResponse(content=content, finish_reason="stop", routed_via="fake/fake-model", model="fake")

    @classmethod
    def reply_json(cls, obj: dict[str, Any]) -> LLMResponse:
        return cls.text(json.dumps(obj))

    @staticmethod
    def unavailable() -> LLMUnavailable:
        return LLMUnavailable("The AI service isn't reachable (fake).")


def _coerce(item: Any, model: str) -> LLMResponse:
    if isinstance(item, LLMResponse):
        return item
    if isinstance(item, dict):
        return FakeLLM.reply_json(item)
    if isinstance(item, str):
        return FakeLLM.text(item)
    raise TypeError(f"FakeLLM cannot use a scripted item of type {type(item).__name__}")
