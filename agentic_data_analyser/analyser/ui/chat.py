"""Chat tab rendering: answer cards, live progress and suggestion buttons."""

from __future__ import annotations

import json
from typing import Any, Callable

import streamlit as st

from analyser.agent.answer import AgentAnswer


def ask(question: str) -> None:
    """Button callback: queue a question for the next run."""
    st.session_state.pending_question = question


def suggestion_buttons(questions: list[str], key: str) -> None:
    for i, q in enumerate(questions):
        st.button(q, key=f"{key}_{i}", on_click=ask, args=(q,))


def render_answer(answer: AgentAnswer, session: Any, key: str) -> None:
    if answer.kind != "answer":
        st.markdown(answer.headline)
        if answer.suggestions:
            suggestion_buttons(answer.suggestions, f"{key}_sugg")
        return

    st.markdown(f"**{answer.headline}**")
    if answer.answer_md:
        st.markdown(answer.answer_md)
    if answer.findings:
        st.markdown(
            "\n".join(
                f"- {f['text']} " + " ".join(f"`{e}`" for e in f.get("evidence") or []) for f in answer.findings
            )
        )
    for cid in answer.chart_ids:
        r = session.results.get(cid) if session is not None else None
        if r is not None and r.figure is not None:
            st.plotly_chart(r.figure, key=f"{key}_chart_{cid}")
    for tid in answer.table_ids:
        r = session.results.get(tid) if session is not None else None
        if r is None or r.table is None:
            continue
        st.caption(f"Table `{tid}` · {r.tool}")
        st.dataframe(r.table, width="stretch", hide_index=True, key=f"{key}_table_{tid}")
        st.download_button(
            "Download CSV",
            r.table.to_csv(index=False).encode(),
            file_name=f"{tid}_{r.tool}.csv",
            mime="text/csv",
            key=f"{key}_csv_{tid}",
        )
    for c in answer.caveats:
        st.info(c, icon="ℹ️")
    validation_badge(answer)
    with st.expander("How I got this"):
        if not answer.steps:
            st.caption("No tools were run.")
        for i, s in enumerate(answer.steps, 1):
            mark = "✓" if s["ok"] else "✗"
            auto = " (added automatically)" if s.get("auto") else ""
            st.markdown(f"**{i}. {mark} `{s['tool']}`**{auto} · `{s['result_id']}` · {s['seconds']:.2f} s"
                        + (f" · {s['rows']:,} rows" if s.get("rows") is not None else ""))
            st.code(json.dumps(s["args"], indent=1, default=str), language="json")
            st.caption(s["summary"] or "")
        if answer.trace_path:
            st.caption(f"Full trace: `{answer.trace_path}`")
    if answer.follow_ups:
        st.caption("Follow-up questions")
        suggestion_buttons(answer.follow_ups, f"{key}_fu")


def validation_badge(answer: AgentAnswer) -> None:
    v = answer.validation
    if v is None:
        return
    if v.all_verified and not v.removed:
        st.success(f"✓ {v.numbers_ok}/{v.numbers_checked} numbers verified against tool outputs")
    else:
        removed = f" Removed {len(v.removed)} unsupported statement(s): " + "; ".join(v.removed[:3]) if v.removed else ""
        st.warning(f"⚠ {v.numbers_ok}/{v.numbers_checked} numbers verified against tool outputs.{removed}")


def run_with_status(events: Any, on_line: Callable[[str], None] | None = None) -> AgentAnswer | None:
    """Show events live in a collapsible status box; return the final answer."""
    from analyser.ui.events import done_label, event_line

    answer = None
    with st.status("Analysing your data…", expanded=True) as status:
        for ev in events:
            if ev.kind == "final":
                answer = ev.data.get("answer")
                break
            line = event_line(ev)
            if line:
                st.markdown(line)
                if on_line:
                    on_line(line)
        if answer is not None and answer.kind == "answer":
            status.update(label=done_label(answer.stats), state="complete", expanded=False)
        elif answer is not None and answer.kind == "error":
            status.update(label="Stopped", state="error", expanded=False)
        else:
            status.update(label="Done", state="complete", expanded=False)
    return answer
