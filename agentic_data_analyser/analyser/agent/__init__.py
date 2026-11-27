"""Agent facade: triage → tool loop → compose + validate, as a stream of live events.

    for event in Agent(settings, llm).run(question, session):
        ...                      # the last event is kind="final" with data["answer"]: AgentAnswer
"""

from __future__ import annotations

import logging
import time
import traceback
from typing import Any, Callable, Iterator

from analyser.agent import texts
from analyser.agent.answer import AgentAnswer, ValidationReport
from analyser.agent.composer import compose
from analyser.agent.loop import LoopOutcome, run_tool_loop
from analyser.agent.trace import AgentEvent, RunTrace
from analyser.agent.triage import TriageResult, precheck, triage
from analyser.config import Settings, get_settings
from analyser.llm.client import LLMError, LLMUnavailable

log = logging.getLogger(__name__)

__all__ = ["Agent", "AgentAnswer", "AgentEvent", "LoopOutcome", "TriageResult", "ValidationReport"]


class Agent:
    def __init__(self, settings: Settings | None = None, llm: Any = None, clock: Callable[[], float] = time.monotonic):
        self.settings = settings or get_settings()
        self._llm = llm
        self.clock = clock

    @property
    def llm(self) -> Any:
        if self._llm is None:
            from analyser.llm.client import LLMClient

            self._llm = LLMClient(self.settings)
        return self._llm

    def run(self, question: str, session: Any) -> Iterator[AgentEvent]:
        question = (question or "").strip()
        if session is None:
            yield AgentEvent("final", texts.NO_DATASET, {"answer": AgentAnswer(texts.NO_DATASET, kind="no_dataset")})
            return
        n = session.new_question()
        trace = RunTrace(session.question_dir(n))
        trace.event("triage", "Question received", question=question, question_number=n)
        try:
            answer = yield from self._run(question, session, trace)
        except LLMUnavailable:
            msg = texts.unreachable_text(self.settings.llm_base_url)
            yield trace.event("error", msg, error="llm_unavailable")
            answer = AgentAnswer(msg, kind="error", suggestions=texts.suggested_questions(session.profile))
        except LLMError as exc:
            msg = f"The AI service returned an error: {exc}. You can still explore your data in the Data and Tools tabs."
            yield trace.event("error", msg, error="llm_error")
            answer = AgentAnswer(msg, kind="error")
        except Exception as exc:  # never show a traceback to the user
            log.error("Agent crashed: %s", traceback.format_exc())
            msg = "Something went wrong while analysing. The details were saved to the trace."
            yield trace.event("error", msg, error=f"{type(exc).__name__}: {exc}")
            answer = AgentAnswer(msg, kind="error")
        answer.trace_path = str(trace.path) if trace.path else None
        answer.stats.update(
            llm_calls=len(trace.llm_calls),
            tool_calls=sum(1 for s in answer.steps if not s.get("auto")),
            seconds=round(trace.seconds, 2),
            models=list(trace.models),
        )
        session.save_answer(n, answer.to_dict())
        yield trace.event("final", answer.headline, answer=answer)

    def _run(self, question: str, session: Any, trace: RunTrace):
        pre = precheck(question, session)
        if pre is not None:
            profile = session.profile
            if pre.kind == "greeting" or pre.kind == "empty":
                text = texts.greeting_text(profile)
            else:
                text = texts.NO_DATASET
            return AgentAnswer(text, kind="greeting", suggestions=texts.suggested_questions(profile))

        tri = yield from triage(question, session, self.llm, trace)
        if tri.kind == "refuse":
            text = texts.refusal_text(session.profile, tri.reason)
            yield trace.event("refusal", text)
            return AgentAnswer(text, kind="refusal", suggestions=texts.suggested_questions(session.profile)[:3])
        if tri.kind == "clarify":
            yield trace.event("clarify", tri.clarifying_question or "")
            return AgentAnswer(tri.clarifying_question or "Could you say a bit more?", kind="clarify",
                               suggestions=texts.suggested_questions(session.profile)[:3])
        yield trace.event("plan", tri.plan_lines, plan=tri.plan, intent=tri.intent)

        outcome = yield from run_tool_loop(question, tri, session, self.llm, self.settings, trace, clock=self.clock)
        answer = yield from compose(question, tri, outcome, session, self.llm, trace)
        answer.steps = _steps(session, outcome.all_result_ids + [c for c in answer.chart_ids
                                                                  if c not in outcome.all_result_ids])
        auto = set(answer.chart_ids) - set(outcome.all_result_ids)
        for s in answer.steps:
            s["auto"] = s["result_id"] in auto
        if outcome.stop_reason not in ("finish", "text_final"):
            note = next((n for n in outcome.notes if n.startswith("analysis stopped")), None)
            if note and note not in answer.caveats:
                answer.caveats.append(note[0].upper() + note[1:] + ".")
        answer.stats["stop_reason"] = outcome.stop_reason
        answer.stats["status"] = outcome.status
        return answer


def _steps(session: Any, ids: list[str]) -> list[dict[str, Any]]:
    steps = []
    for rid in dict.fromkeys(ids):
        r = session.results.get(rid)
        if r is None:
            continue
        steps.append(
            {
                "result_id": rid,
                "tool": r.tool,
                "args": r.args,
                "ok": r.ok,
                "summary": r.summary if r.ok else r.error,
                "rows": None if r.table is None else int(len(r.table)),
                "seconds": round(r.seconds, 3),
            }
        )
    return steps
