"""Helpers for driving the agent with FakeLLM in tests and fake evals."""

from __future__ import annotations

from typing import Any, Iterable

from analyser.llm.fake import FakeLLM
from analyser.llm.client import LLMResponse

Q3_ARGS = {"time_column": "order_date", "time_grain": "quarter", "period_a": "2025Q2", "period_b": "2025Q3",
           "metric": {"column": "revenue", "function": "sum"}}


def triage_json(in_scope=True, intent="other", plan=(), clarify=None, reason="About the dataset.", prefs=None):
    return {
        "in_scope": in_scope,
        "reason": reason,
        "needs_clarification": bool(clarify),
        "clarifying_question": clarify,
        "intent": intent,
        "output_preferences": prefs or {"length": "standard", "format": "auto", "charts": "auto"},
        "plan": [{"step": i + 1, "tool": t, "purpose": f"step {i + 1}"} for i, t in enumerate(plan)],
        "estimated_tool_calls": len(plan),
    }


def purpose_of(messages: list[dict[str, Any]], kwargs: dict[str, Any]) -> str:
    if kwargs.get("tools"):
        return "loop"
    first = str(messages[0].get("content") or "")
    if first.startswith("You route questions"):
        return "triage"
    if first.startswith("Write the final answer"):
        return "repair" if len(messages) > 1 else "compose"
    return "other"


class ScriptedLLM(FakeLLM):
    """Routes each request to its own script: triage / loop / compose / repair."""

    def __init__(self, triage: Iterable[Any] = (), loop: Iterable[Any] = (), compose: Iterable[Any] = (),
                 repair: Iterable[Any] = ()):
        self.scripts = {"triage": list(triage), "loop": list(loop), "compose": list(compose), "repair": list(repair)}
        self.calls: list[str] = []
        super().__init__(self._respond)

    def _respond(self, messages, kwargs):
        purpose = purpose_of(messages, kwargs)
        self.calls.append(purpose)
        script = self.scripts.get(purpose) or []
        if not script:
            if purpose == "loop":
                return FakeLLM.tools(("finish_analysis", {"status": "done"}))
            raise AssertionError(f"No scripted response left for {purpose}")
        return script.pop(0)


def drive(gen):
    """Exhaust an agent generator; return (events, return value)."""
    events = []
    while True:
        try:
            events.append(next(gen))
        except StopIteration as stop:
            return events, stop.value


def turn(*calls) -> LLMResponse:
    return FakeLLM.tools(*calls)


def finish(*ids, status="done", notes=None) -> LLMResponse:
    args = {"status": status, "result_ids": list(ids)}
    if notes:
        args["notes"] = notes
    return FakeLLM.tools(("finish_analysis", args))
