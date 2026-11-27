"""Composer (§5.3, §4.6): write the answer from verified facts only, then check, repair or strip."""

from __future__ import annotations

import json
from typing import Any, Generator

from analyser.agent.answer import AgentAnswer, ValidationReport
from analyser.agent.prompts import COMPOSER_PROMPT, REPAIR_PROMPT
from analyser.agent.texts import FALLBACK_CAVEAT, format_preferences
from analyser.agent.trace import AgentEvent, RunTrace
from analyser.agent.triage import TriageResult
from analyser.validation.checks import (
    CAUSAL_CAVEAT,
    check_causal_language,
    check_evidence,
    check_numbers,
    check_repetition,
    extract_numbers,
    recheck,
    remove_sentences_with,
)
from analyser.validation.facts import FactSheet, FactValue, build_facts

COMPOSE_MAX_TOKENS = 1500
MAX_FINDINGS = {"brief": 3, "standard": 5, "detailed": 8}
MAX_CHARTS = 2
CHART_INTENTS = {"trend", "ranking", "drivers", "distribution", "relationship"}
STRIP_CAVEAT = "Some statements were removed because their numbers could not be verified against the analysis."


def compose(
    question: str,
    triage: TriageResult,
    outcome: Any,
    session: Any,
    llm: Any,
    trace: RunTrace,
) -> Generator[AgentEvent, None, AgentAnswer]:
    ids = list(outcome.result_ids)

    # ---- auto-chart safety net (no LLM call)
    chart_ids = _chart_ids(session, outcome.all_result_ids)
    if triage.output_preferences.get("charts") != "no" and triage.intent in CHART_INTENTS and not chart_ids:
        rid = auto_chart(session, ids)
        if rid:
            chart_ids = [rid]
            ids.append(rid)
            yield trace.event("tool_result", f"✓ Added a chart automatically ({rid})", tool="create_chart", ok=True,
                              result_id=rid, auto=True, has_chart=True)

    facts = build_facts(session.results, ids)
    quality_notes = [i.message for i in session.profile.issues][:6]
    for note in quality_notes:  # profile notes are Python-made too
        facts.values.extend(FactValue(n.value, n.raw, "profile", "quality note") for n in extract_numbers(note))
    table_ids = [rid for rid in ids if _has_table(session, rid)]
    analysis_notes = list(outcome.notes)
    if outcome.status == "insufficient_data":
        analysis_notes.insert(0, "The analysis concluded the data cannot fully answer the question.")

    prompt = COMPOSER_PROMPT.format(
        question=question,
        output_preferences=format_preferences(triage.output_preferences),
        facts=facts.text(),
        chart_ids=", ".join(chart_ids) or "none",
        table_ids=", ".join(table_ids) or "none",
        quality_notes="; ".join(quality_notes) or "none",
        analysis_notes="; ".join(analysis_notes) or "none",
    )
    messages = [{"role": "user", "content": prompt}]
    report = ValidationReport()
    has_driver = _has_driver(session, ids)

    yield trace.event("compose", "Writing the answer")
    draft, raw = None, ""
    for _ in range(2):
        resp = trace.chat(llm, "compose", messages, temperature=0.2, max_tokens=COMPOSE_MAX_TOKENS, json_mode=True)
        yield trace.event("llm_call", "Writing the answer", purpose="compose", routed_via=resp.routed_via)
        raw = resp.content or ""
        draft = _parse_draft(resp.json())
        if draft is not None:
            break

    if draft is None:
        answer = fallback_answer(session, ids, chart_ids, table_ids)
        report.fallback = True
    else:
        problems, bad_numbers = _problems(draft, facts, question, session)
        report.problems = list(problems)
        if problems:
            yield trace.event("validation", f"{len(problems)} problem(s) found; asking for one repair",
                              problems=problems)
            repair_messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": REPAIR_PROMPT.format(problems="\n".join(f"- {p}" for p in problems))},
            ]
            resp = trace.chat(llm, "repair", repair_messages, temperature=0.2, max_tokens=COMPOSE_MAX_TOKENS,
                              json_mode=True)
            yield trace.event("llm_call", "Fixing unsupported statements", purpose="repair", routed_via=resp.routed_via)
            repaired = _parse_draft(resp.json())
            report.repaired = True
            if repaired is not None:
                draft = repaired
                problems, bad_numbers = _problems(draft, facts, question, session)
            if problems:
                draft, removed = _strip(draft, bad_numbers, session)
                report.removed = removed
                if _is_empty(draft):
                    answer = None
                else:
                    draft["caveats"].append(STRIP_CAVEAT)
        answer = _to_answer(draft, session, chart_ids, table_ids, triage) if draft and not _is_empty(draft) else None
        if answer is None:
            answer = fallback_answer(session, ids, chart_ids, table_ids)
            report.fallback = True

    # ---- wording and repetition
    if check_causal_language(" ".join([answer.headline, answer.answer_md] + [f["text"] for f in answer.findings]),
                             has_driver):
        if CAUSAL_CAVEAT not in answer.caveats:
            answer.caveats.append(CAUSAL_CAVEAT)
    answer.answer_md, changed = check_repetition(answer.answer_md)
    if changed:
        yield trace.event("validation", "Removed repeated sentences from the answer")
    seen, findings = set(), []
    for f in answer.findings:
        key = f["text"].strip().lower()
        if key not in seen:
            seen.add(key)
            findings.append(f)
    answer.findings = findings

    # ---- arithmetic re-checks of the tool results
    for rid in facts.result_ids:
        rc = recheck(session.results[rid], session)
        if rc is not None:
            report.rechecks.append(rc.to_dict())
            if not rc.ok:
                answer.caveats.append(f"Result {rid} could not be re-verified ({rc.message}); treat it with care.")

    # ---- final number count on what the user will read
    final = check_numbers(_answer_text(answer), facts, question)
    report.numbers_checked, report.numbers_ok = final.checked, final.ok
    if final.unsupported:  # last line of defence: never show an unverified number
        answer = _strip_answer(answer, final.unsupported_raw, report)
        final = check_numbers(_answer_text(answer), facts, question)
        report.numbers_checked, report.numbers_ok = final.checked, final.ok
    if report.fallback and FALLBACK_CAVEAT not in answer.caveats:
        answer.caveats.append(FALLBACK_CAVEAT)
    answer.validation = report
    yield trace.event("validation", _validation_message(report), report=report.to_dict())
    return answer


# ---------------------------------------------------------------- drafts


def _parse_draft(obj: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(obj, dict) or not str(obj.get("headline") or "").strip():
        return None
    findings = []
    for f in obj.get("key_findings") or []:
        if isinstance(f, str):
            f = {"text": f, "evidence": []}
        if isinstance(f, dict) and str(f.get("text") or "").strip():
            ev = f.get("evidence") or []
            ev = [ev] if isinstance(ev, str) else [str(e) for e in ev]
            findings.append({"text": str(f["text"]).strip(), "evidence": ev})

    def strings(key: str) -> list[str]:
        v = obj.get(key) or []
        v = [v] if isinstance(v, str) else v
        return [str(x).strip() for x in v if str(x).strip()]

    return {
        "headline": str(obj["headline"]).strip(),
        "answer": str(obj.get("answer") or "").strip(),
        "key_findings": findings,
        "charts": strings("charts"),
        "tables": strings("tables"),
        "caveats": strings("caveats"),
        "follow_up_questions": strings("follow_up_questions")[:3],
    }


def _draft_text(draft: dict[str, Any]) -> str:
    return "\n".join([draft["headline"], draft["answer"]] + [f["text"] for f in draft["key_findings"]] + draft["caveats"])


def _problems(draft: dict[str, Any], facts: FactSheet, question: str, session: Any) -> tuple[list[str], list[str]]:
    numbers = check_numbers(_draft_text(draft), facts, question)
    problems = [f"The number {raw} does not appear in FACTS." for raw in numbers.unsupported_raw]
    problems += check_evidence(draft["key_findings"], session.results)
    return problems, numbers.unsupported_raw


def _strip(draft: dict[str, Any], bad_numbers: list[str], session: Any) -> tuple[dict[str, Any], list[str]]:
    removed: list[str] = []
    draft = json.loads(json.dumps(draft))
    draft["answer"], gone = remove_sentences_with(draft["answer"], bad_numbers)
    removed += gone
    kept = []
    bad_ev = {i for i, p in enumerate(draft["key_findings"]) if check_evidence([p], session.results)}
    for i, f in enumerate(draft["key_findings"]):
        if i in bad_ev or any(b in f["text"] for b in bad_numbers):
            removed.append(f["text"])
        else:
            kept.append(f)
    draft["key_findings"] = kept
    draft["caveats"] = [c for c in draft["caveats"] if not any(b in c for b in bad_numbers)]
    if any(b in draft["headline"] for b in bad_numbers):
        removed.append(draft["headline"])
        draft["headline"] = kept[0]["text"] if kept else ""
    return draft, removed


def _is_empty(draft: dict[str, Any]) -> bool:
    return not draft["headline"].strip() and not draft["answer"].strip() and not draft["key_findings"]


def _to_answer(draft: dict[str, Any], session: Any, chart_ids: list[str], table_ids: list[str],
               triage: TriageResult) -> AgentAnswer:
    charts = [c for c in draft["charts"] if c in chart_ids] or chart_ids
    tables = [t for t in draft["tables"] if t in table_ids]
    limit = MAX_FINDINGS.get(triage.output_preferences.get("length", "standard"), 5)
    headline = draft["headline"] or (draft["key_findings"][0]["text"] if draft["key_findings"] else "")
    return AgentAnswer(
        headline=headline,
        answer_md=draft["answer"],
        findings=draft["key_findings"][:limit],
        chart_ids=list(dict.fromkeys(charts))[:MAX_CHARTS],
        table_ids=list(dict.fromkeys(tables)),
        caveats=list(dict.fromkeys(draft["caveats"])),
        follow_ups=draft["follow_up_questions"],
    )


def fallback_answer(session: Any, ids: list[str], chart_ids: list[str], table_ids: list[str]) -> AgentAnswer:
    """§5.5: built from the cited results' summaries only (all Python-made)."""
    results = [session.results[i] for i in ids if i in session.results and session.results[i].ok
               and session.results[i].tool != "create_chart"]
    if not results:
        return AgentAnswer(
            headline="I couldn't find enough evidence in the data to answer this question.",
            caveats=[FALLBACK_CAVEAT],
            chart_ids=chart_ids[:MAX_CHARTS],
        )
    return AgentAnswer(
        headline=results[0].summary,
        findings=[{"text": r.summary, "evidence": [r.result_id]} for r in results[1:6]],
        chart_ids=chart_ids[:MAX_CHARTS],
        table_ids=table_ids[:2],
        caveats=[FALLBACK_CAVEAT],
    )


def _answer_text(a: AgentAnswer) -> str:
    return "\n".join([a.headline, a.answer_md] + [f["text"] for f in a.findings] + a.caveats)


def _strip_answer(a: AgentAnswer, raws: list[str], report: ValidationReport) -> AgentAnswer:
    a.answer_md, gone = remove_sentences_with(a.answer_md, raws)
    report.removed += gone
    keep = [f for f in a.findings if not any(r in f["text"] for r in raws)]
    report.removed += [f["text"] for f in a.findings if f not in keep]
    a.findings = keep
    a.caveats = [c for c in a.caveats if not any(r in c for r in raws)]
    if any(r in a.headline for r in raws):
        report.removed.append(a.headline)
        a.headline = keep[0]["text"] if keep else "Here is what the analysis found."
    if STRIP_CAVEAT not in a.caveats:
        a.caveats.append(STRIP_CAVEAT)
    return a


def _validation_message(r: ValidationReport) -> str:
    msg = f"Checked numbers: {r.numbers_ok}/{r.numbers_checked} verified against tool outputs"
    if r.removed:
        msg += f"; removed {len(r.removed)} unsupported statement(s)"
    if r.fallback:
        msg += "; used the automatic answer"
    return msg


# ---------------------------------------------------------------- charts


def _chart_ids(session: Any, ids: list[str]) -> list[str]:
    return [rid for rid in ids if rid in session.results and session.results[rid].ok
            and session.results[rid].figure is not None]


def _has_table(session: Any, rid: str) -> bool:
    r = session.results.get(rid)
    return r is not None and r.ok and r.table is not None and r.tool not in ("create_chart",) and len(r.table) > 0


def _has_driver(session: Any, ids: list[str]) -> bool:
    for rid in ids:
        r = session.results.get(rid)
        if r is not None and r.ok and r.tool == "compare_periods" and r.args.get("by"):
            return True
    return False


def auto_chart(session: Any, ids: list[str]) -> str | None:
    """Pick a sensible chart from the latest suitable result, by rule (time → line, groups → bar,
    two numerics → scatter). Returns the new result id, or None."""
    for rid in reversed(ids):
        r = session.results.get(rid)
        if r is None or not r.ok:
            continue
        args = _chart_args(r)
        if args is None:
            continue
        chart = session.run_tool("create_chart", args)
        if chart.ok:
            return chart.result_id
    return None


def _chart_args(r: Any) -> dict[str, Any] | None:
    t, a = r.table, r.args or {}
    if r.tool == "trend_analysis" and r.output_dataset and t is not None:
        args = {"dataset": r.output_dataset, "chart_type": "line", "x": "period", "y": r.data.get("metric")}
        if a.get("by"):
            by_col = [c for c in t.columns if c not in ("period",)][0]
            args["color"] = by_col
        return args
    if r.tool == "aggregate" and r.output_dataset and t is not None and len(t) > 1:
        numeric = [c for c in t.columns if c != "pct_of_total" and str(t[c].dtype) not in ("object", "category", "str")
                   and c.split("_", 1)[0] in ("sum", "mean", "median", "min", "max", "count", "nunique", "std", "row")]
        keys = [c for c in t.columns if c not in numeric and c != "pct_of_total"]
        if not numeric or not keys:
            return None
        chart_type = "line" if a.get("time_grain") else "bar"
        return {"dataset": r.output_dataset, "chart_type": chart_type, "x": keys[0], "y": numeric[0],
                **({"color": keys[1]} if len(keys) > 1 and chart_type == "line" else {})}
    if r.tool == "compare_periods" and r.output_dataset and a.get("by") and t is not None and "change" in t.columns:
        return {"dataset": r.output_dataset, "chart_type": "bar", "x": t.columns[0], "y": "change", "top_n": 15}
    if r.tool == "correlation" and isinstance(r.data.get("strongest"), dict):
        s = r.data["strongest"]
        return {"dataset": a.get("dataset") or "df", "chart_type": "scatter", "x": s["column_a"], "y": s["column_b"]}
    if r.tool == "describe_statistics" and t is not None and "column" in t.columns and len(t):
        return {"dataset": a.get("dataset") or "df", "chart_type": "histogram", "x": str(t["column"].iloc[0])}
    if r.tool == "compare_groups":
        return {"dataset": a.get("dataset") or "df", "chart_type": "box", "x": r.data.get("group_column"),
                "y": r.data.get("metric")}
    return None
