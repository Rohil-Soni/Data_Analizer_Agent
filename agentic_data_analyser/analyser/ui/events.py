"""Turn agent events into short status lines for the live progress panel."""

from __future__ import annotations

from typing import Any

from analyser.agent.trace import AgentEvent


def event_line(ev: AgentEvent) -> str | None:
    k, d = ev.kind, ev.data
    if k == "llm_call" and d.get("purpose") == "triage":
        return "🧭 Understanding the question"
    if k == "plan":
        plan = d.get("plan") or []
        if not plan:
            return "🗺️ Plan: choosing tools as results come in"
        return "🗺️ Plan:\n" + "\n".join(f"{p['step']}. {p['tool']} — {p.get('purpose', '')}" for p in plan)
    if k == "tool_call":
        return f"🔧 Step {d.get('step')}: `{ev.message}`"
    if k == "tool_result":
        return ("  ✓ " if d.get("ok") else "  ✗ ") + _short(ev.message.lstrip("✓✗ "), 220)
    if k == "guard":
        return f"⚠️ {ev.message}"
    if k == "compaction":
        return f"🗜️ {ev.message}"
    if k == "compose":
        return "✍️ Writing the answer"
    if k == "validation" and "report" in d:
        return f"✅ {ev.message}"
    if k == "validation":
        return f"✅ Checking numbers: {ev.message}"
    if k == "error":
        return f"❌ {ev.message}"
    return None


def done_label(stats: dict[str, Any]) -> str:
    parts = [f"Done in {stats.get('seconds', 0):.0f} s", f"{stats.get('tool_calls', 0)} tool calls",
             f"{stats.get('llm_calls', 0)} LLM calls"]
    models = stats.get("models") or []
    if models:
        parts.append("via " + ", ".join(models[:2]))
    return " · ".join(parts)


def _short(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"
