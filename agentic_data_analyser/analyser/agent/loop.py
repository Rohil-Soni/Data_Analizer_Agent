"""The tool loop (§4.3): the LLM picks tools, Python runs them, until finish_analysis or a guard."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Generator

from analyser.agent import guards as G
from analyser.agent.prompts import EMPTY_TURN_NUDGE, EXECUTOR_SYSTEM, LOOP_USER
from analyser.agent.texts import format_preferences
from analyser.agent.trace import AgentEvent, RunTrace
from analyser.agent.triage import TriageResult
from analyser.config import Settings
from analyser.llm.client import ToolCall
from analyser.llm.protocol import (
    build_dataset_card,
    canonical_args,
    compact_history,
    compact_tool_message,
    dumps,
    parse_text_tool_calls,
    sample_rows_csv,
    tools_for_openai,
)
from analyser.tools import tool_declarations
from analyser.tools.registry import CONTROL_TOOLS

FINISH = "finish_analysis"
FINISH_STATUSES = ("done", "insufficient_data", "out_of_scope")
LOOP_MAX_TOKENS = 800
BUDGET_NUDGE = (
    "Budget check: {used} of {max} tool calls used (about {planned} were planned). If the results so far "
    "answer the question, call finish_analysis now with the supporting result_ids; otherwise make only "
    "the calls that are still missing."
)


@dataclass
class LoopOutcome:
    status: str  # done | insufficient_data | out_of_scope | stopped
    result_ids: list[str]  # ids the answer should use (cited by finish_analysis, else every OK result)
    notes: list[str] = field(default_factory=list)
    steps_used: int = 0
    stop_reason: str = "finish"  # finish | text_final | step_cap | no_progress | error_streak | wall_clock | empty_turns
    all_result_ids: list[str] = field(default_factory=list)  # every result produced in this question
    llm_calls: int = 0


def build_messages(question: str, triage: TriageResult, session: Any, settings: Settings) -> list[dict[str, Any]]:
    datasets = "\n".join(
        f"- {d['name']} ({d['rows']:,} rows): {d['description']}" for d in session.store.summary()
    )
    system = EXECUTOR_SYSTEM.format(
        max_steps=settings.agent_max_steps,
        dataset_card=build_dataset_card(session),
        sample_rows=sample_rows_csv(session.df),
        datasets=datasets,
    )
    user = LOOP_USER.format(
        question=question,
        plan_lines=triage.plan_lines,
        output_preferences=format_preferences(triage.output_preferences),
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def run_tool_loop(
    question: str,
    triage: TriageResult,
    session: Any,
    llm: Any,
    settings: Settings,
    trace: RunTrace,
    clock: Callable[[], float] = time.monotonic,
) -> Generator[AgentEvent, None, LoopOutcome]:
    """Yields live events; returns a LoopOutcome on every exit path."""
    messages = build_messages(question, triage, session, settings)
    tools = tools_for_openai(tool_declarations())
    guards = G.Guards(max_steps=settings.agent_max_steps, max_seconds=settings.agent_max_seconds, clock=clock)
    produced: list[str] = []  # result ids created (or reused) in this question, in order
    llm_calls = 0
    planned = max(triage.estimated_tool_calls, len(triage.plan), 2)

    def outcome(status: str, stop_reason: str, cited: list[str] | None = None, notes: list[str] | None = None):
        ok_ids = [rid for rid in produced if session.results.get(rid) is not None and session.results[rid].ok]
        valid_cited = [rid for rid in (cited or []) if rid in ok_ids]
        all_notes = list(notes or [])
        if stop_reason in G.STOP_NOTES:
            all_notes.append(G.STOP_NOTES[stop_reason])
        return LoopOutcome(
            status=status,
            result_ids=list(dict.fromkeys(valid_cited or ok_ids)),
            notes=all_notes,
            steps_used=guards.steps,
            stop_reason=stop_reason,
            all_result_ids=list(dict.fromkeys(produced)),
            llm_calls=llm_calls,
        )

    def stop(reason: str):
        ev = trace.event("guard", G.STOP_NOTES[reason], guard=reason, steps=guards.steps)
        return ev, outcome("stopped", reason)

    while True:
        if guards.out_of_time():
            ev, out = stop(G.WALL_CLOCK)
            yield ev
            return out

        messages, n_compacted = compact_history(messages, settings.llm_context_budget_tokens)
        if n_compacted:
            yield trace.event("compaction", f"Compacted {n_compacted} older tool result(s)", compacted=n_compacted)

        resp = trace.chat(llm, "tool_loop", messages, tools=tools, tool_choice="auto", temperature=0,
                          max_tokens=LOOP_MAX_TOKENS)
        llm_calls += 1
        yield trace.event("llm_call", "Choosing the next step", purpose="tool_loop", routed_via=resp.routed_via)

        calls = list(resp.tool_calls)
        if not calls and resp.content:
            calls = parse_text_tool_calls(resp.content)
        if not calls:
            if resp.content and resp.content.strip():
                return outcome("done", "text_final", notes=["The model ended the analysis with a text reply."])
            if guards.empty_turn():
                ev, out = stop(G.EMPTY_TURNS)
                yield ev
                return out
            messages.append({"role": "user", "content": EMPTY_TURN_NUDGE})
            continue

        messages.append({"role": "assistant", "content": resp.content or "", "tool_calls": [c.to_message() for c in calls]})
        made_progress = False
        finish: ToolCall | None = None
        for call in calls:
            if call.name == FINISH:
                finish = call
                messages.append(_tool_message(call, dumps({"ok": True, "note": "Analysis finished."})))
                continue
            if finish is not None:  # calls after finish in the same turn are ignored
                messages.append(_tool_message(call, dumps({"ok": False, "error": "Ignored: analysis already finished."})))
                continue

            if call.parse_error:
                guards.record_failure()
                yield trace.event("tool_result", f"✗ {call.name}: {call.parse_error}", tool=call.name, ok=False,
                                  error=call.parse_error)
                messages.append(_tool_message(call, dumps({"ok": False, "error": call.parse_error,
                                                           "hint": "Send the arguments as one valid JSON object."})))
                if guards.too_many_errors():
                    ev, out = stop(G.ERROR_STREAK)
                    yield ev
                    return out
                continue

            control = call.name in CONTROL_TOOLS
            key = (call.name, canonical_args(call.arguments))
            dup = None if control else guards.duplicate_of(key)
            if dup is not None:
                yield trace.event("guard", f"Duplicate call blocked: already computed as {dup}", guard="duplicate",
                                  tool=call.name, result_id=dup)
                cached = session.results[dup]
                body = json.loads(compact_tool_message(cached))
                body["note"] = f"already computed as {dup}; reuse it instead of calling again"
                messages.append(_tool_message(call, dumps(body)))
                continue

            if not control and not guards.steps_left():
                ev, out = stop(G.STEP_CAP)
                yield ev
                return out

            yield trace.event("tool_call", f"{call.name}({_args_summary(call.arguments)})", tool=call.name,
                              args=call.arguments, step=guards.steps + (0 if control else 1))
            result = session.run_tool(call.name, call.arguments)
            guards.record_result(key, result.result_id, result.ok, counts_as_step=not control)
            if result.result_id and not control:
                produced.append(result.result_id)
            mark = "✓" if result.ok else "✗"
            yield trace.event(
                "tool_result",
                f"{mark} {result.summary if result.ok else result.error}",
                tool=call.name,
                ok=result.ok,
                result_id=result.result_id,
                rows=None if result.table is None else int(len(result.table)),
                seconds=round(result.seconds, 3),
                has_chart=result.figure is not None,
            )
            messages.append(_tool_message(call, _with_budget(compact_tool_message(result), guards, planned)))
            if result.ok:
                made_progress = True
            elif guards.too_many_errors():
                ev, out = stop(G.ERROR_STREAK)
                yield ev
                return out

        if finish is not None:
            status = str(finish.arguments.get("status") or "done")
            status = status if status in FINISH_STATUSES else "done"
            cited = finish.arguments.get("result_ids") or []
            cited = [cited] if isinstance(cited, str) else [str(c) for c in cited]
            notes = finish.arguments.get("notes")
            return outcome(status, "finish", cited=cited, notes=[str(notes)] if notes else [])

        if guards.steps >= planned and guards.steps_left():
            messages.append({"role": "user", "content": BUDGET_NUDGE.format(
                used=guards.steps, max=guards.max_steps, planned=planned)})

        if guards.end_turn(made_progress):
            ev, out = stop(G.NO_PROGRESS)
            yield ev
            return out
        if not guards.steps_left():
            ev, out = stop(G.STEP_CAP)
            yield ev
            return out


def _with_budget(content: str, guards: G.Guards, planned: int) -> str:
    """Tell the model how much of the step budget is used, and nudge it to finish once it has
    gone past the planned number of steps (free models otherwise keep exploring to the cap)."""
    body = json.loads(content)
    body["steps_used"] = guards.steps
    body["steps_left"] = max(0, guards.max_steps - guards.steps)
    if guards.steps > planned or body["steps_left"] <= 1:
        body["hint_next"] = (
            "You have used more steps than planned. If the results so far answer the question, "
            "call finish_analysis now with the result_ids that support the answer."
        )
    return dumps(body)


def _tool_message(call: ToolCall, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call.id, "content": content}


def _args_summary(args: dict[str, Any], limit: int = 120) -> str:
    text = ", ".join(f"{k}={json.dumps(v, default=str)}" for k, v in args.items())
    return text if len(text) <= limit else text[: limit - 1] + "…"
