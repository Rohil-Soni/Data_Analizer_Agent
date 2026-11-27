"""Triage: one LLM call for scope check + intent + plan + output preferences (§5.1).

Deterministic pre-checks run first (no dataset / empty / greeting) and never call the LLM.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Generator

from analyser.agent.prompts import TRIAGE_PROMPT
from analyser.agent.trace import AgentEvent, RunTrace
from analyser.llm.protocol import build_dataset_card
from analyser.tools.registry import CONTROL_TOOLS, TOOLS
from analyser.agent import texts

INTENTS = (
    "overview", "lookup", "ranking", "trend", "drivers", "anomaly", "relationship",
    "segment_compare", "distribution", "filtered", "derived", "other",
)
PREF_CHOICES = {
    "length": ("brief", "standard", "detailed"),
    "format": ("auto", "bullets", "table"),
    "charts": ("auto", "yes", "no"),
}
DEFAULT_PREFS = {"length": "standard", "format": "auto", "charts": "auto"}


@dataclass
class TriageResult:
    kind: str = "analyse"  # analyse | refuse | clarify | greeting | no_dataset | empty
    in_scope: bool = True
    reason: str = ""
    needs_clarification: bool = False
    clarifying_question: str | None = None
    intent: str = "other"
    output_preferences: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PREFS))
    plan: list[dict[str, Any]] = field(default_factory=list)
    estimated_tool_calls: int = 0
    dropped_tools: list[str] = field(default_factory=list)
    parsed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def plan_lines(self) -> str:
        if not self.plan:
            return "(no plan; choose the tools yourself)"
        return "\n".join(f"{p['step']}) {p['tool']}: {p.get('purpose', '')}".rstrip(": ") for p in self.plan)


def precheck(question: str, session: Any) -> TriageResult | None:
    """Cases answered without the LLM."""
    if session is None:
        return TriageResult(kind="no_dataset", in_scope=False, reason="no dataset loaded")
    if not (question or "").strip():
        return TriageResult(kind="empty", in_scope=False, reason="empty message")
    if texts.is_greeting(question):
        return TriageResult(kind="greeting", in_scope=False, reason="greeting")
    return None


def tool_index() -> str:
    return "\n".join(
        f"- {t.name}: {t.description.split('. ')[0].rstrip('.')}" for t in TOOLS.values() if t.name not in CONTROL_TOOLS
    )


def build_triage_prompt(question: str, session: Any) -> str:
    return TRIAGE_PROMPT.format(dataset_card=build_dataset_card(session), tool_index=tool_index(), question=question)


def triage(question: str, session: Any, llm: Any, trace: RunTrace) -> Generator[AgentEvent, None, TriageResult]:
    """Yields events; returns the TriageResult. LLM errors propagate (the Agent turns them into messages)."""
    messages = [{"role": "user", "content": build_triage_prompt(question, session)}]
    obj = None
    for attempt in range(2):
        resp = trace.chat(llm, "triage", messages, temperature=0, max_tokens=600, json_mode=True)
        yield trace.event("llm_call", "Understanding the question", purpose="triage", routed_via=resp.routed_via)
        obj = resp.json()
        if obj is not None:
            break
        if attempt == 0:
            messages = messages + [
                {"role": "assistant", "content": resp.content or ""},
                {"role": "user", "content": "That was not a JSON object. Return ONLY the JSON object."},
            ]
    result = parse_triage(obj)
    yield trace.event("triage", result.reason or "Triage complete", triage=result.to_dict())
    return result


def parse_triage(obj: dict[str, Any] | None) -> TriageResult:
    """Validate the triage JSON; missing or bad keys get safe defaults."""
    if not isinstance(obj, dict):
        return TriageResult(parsed=False, reason="Could not read the routing reply; analysing anyway.")
    r = TriageResult()
    r.in_scope = _bool(obj.get("in_scope"), True)
    r.reason = str(obj.get("reason") or "").strip()[:300]
    r.needs_clarification = _bool(obj.get("needs_clarification"), False)
    cq = obj.get("clarifying_question")
    r.clarifying_question = str(cq).strip() if cq and str(cq).strip().lower() not in ("null", "none") else None
    if r.needs_clarification and not r.clarifying_question:
        r.needs_clarification = False
    intent = str(obj.get("intent") or "other").strip().lower()
    r.intent = intent if intent in INTENTS else "other"
    prefs = obj.get("output_preferences") if isinstance(obj.get("output_preferences"), dict) else {}
    r.output_preferences = {
        k: (str(prefs.get(k)).lower() if str(prefs.get(k)).lower() in choices else DEFAULT_PREFS[k])
        for k, choices in PREF_CHOICES.items()
    }
    plan, dropped = [], []
    for item in obj.get("plan") or []:
        if not isinstance(item, dict):
            continue
        tool = str(item.get("tool") or "").strip()
        if tool not in TOOLS or tool in CONTROL_TOOLS:
            if tool:
                dropped.append(tool)
            continue
        plan.append({"step": len(plan) + 1, "tool": tool, "purpose": str(item.get("purpose") or "").strip()[:200]})
    r.plan, r.dropped_tools = plan, dropped
    try:
        r.estimated_tool_calls = max(0, min(8, int(obj.get("estimated_tool_calls") or len(plan))))
    except (TypeError, ValueError):
        r.estimated_tool_calls = len(plan)
    if not r.in_scope:
        r.kind = "refuse"
    elif r.needs_clarification:
        r.kind = "clarify"
    return r


def _bool(v: Any, default: bool) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false", "yes", "no"):
        return v.strip().lower() in ("true", "yes")
    return default
