"""Composer with FakeLLM: verified answers, repair, stripping, wording, repetition, fallback, auto-chart."""

import pytest

from agent_helpers import Q3_ARGS, ScriptedLLM, drive
from analyser.agent.composer import STRIP_CAVEAT, compose
from analyser.agent.loop import LoopOutcome
from analyser.agent.texts import FALLBACK_CAVEAT
from analyser.agent.trace import RunTrace
from analyser.agent.triage import TriageResult
from analyser.session import Session
from analyser.validation.checks import CAUSAL_CAVEAT


@pytest.fixture
def session(sample_df, tmp_path):
    s = Session(sample_df, "sales", workspace=tmp_path)
    s.run_tool("compare_periods", {**Q3_ARGS, "by": ["product_category"]})  # r1
    return s


def run(session, llm, intent="drivers", ids=("r1",), charts="auto"):
    tri = TriageResult(intent=intent, output_preferences={"length": "standard", "format": "auto", "charts": charts})
    out = LoopOutcome(status="done", result_ids=list(ids), all_result_ids=list(ids))
    events, answer = drive(compose("Why did revenue drop in Q3?", tri, out, session, llm, RunTrace(None)))
    return events, answer


def draft(headline="Revenue fell 18.8% to 380,892.11 in 2025Q3.", answer="Electronics fell by 94,418.36.",
          findings=None, **extra):
    return {
        "headline": headline,
        "answer": answer,
        "key_findings": findings if findings is not None else [{"text": "Furniture rose by 9,434.58.", "evidence": ["r1"]}],
        "charts": [], "tables": ["r1"], "caveats": [], "follow_up_questions": ["What about Q4?"], **extra,
    }


def test_clean_answer_all_verified(session):
    llm = ScriptedLLM(compose=[draft()])
    _, a = run(session, llm, charts="no")
    v = a.validation
    assert v.numbers_checked == 4 and v.numbers_ok == 4 and not v.repaired and not v.removed
    assert a.table_ids == ["r1"] and a.follow_ups == ["What about Q4?"]
    assert llm.calls == ["compose"]


def test_hallucinated_number_is_repaired(session):
    llm = ScriptedLLM(compose=[draft(headline="Revenue fell 73.1% in Q3.")], repair=[draft()])
    events, a = run(session, llm, charts="no")
    assert llm.calls == ["compose", "repair"]
    assert a.validation.repaired and "The number 73.1% does not appear in FACTS." in a.validation.problems
    assert a.headline.startswith("Revenue fell 18.8%") and a.validation.all_verified
    assert STRIP_CAVEAT not in a.caveats


def test_persistent_hallucination_is_stripped(session):
    bad = draft(answer="Electronics fell by 94,418.36. Toys fell by 7,777,777.", findings=[
        {"text": "Furniture rose by 9,434.58.", "evidence": ["r1"]},
        {"text": "Clothing fell by 6,543,210.", "evidence": ["r1"]},
    ])
    llm = ScriptedLLM(compose=[bad], repair=[bad])
    _, a = run(session, llm, charts="no")
    assert "7,777,777" not in a.answer_md and "Electronics fell by 94,418.36." in a.answer_md
    assert [f["text"] for f in a.findings] == ["Furniture rose by 9,434.58."]
    assert STRIP_CAVEAT in a.caveats and a.validation.all_verified and len(a.validation.removed) == 2


def test_causal_wording_gets_caveat(session):
    session.results["r1"].args.pop("by")  # pretend there is no driver breakdown
    llm = ScriptedLLM(compose=[draft(answer="Revenue fell because Electronics fell by 94,418.36.")])
    _, a = run(session, llm, charts="no")
    assert CAUSAL_CAVEAT in a.caveats


def test_repetitive_answer_deduplicated(session):
    rep = "Electronics fell by 94,418.36. Electronics fell by 94,418.36. Furniture rose by 9,434.58."
    llm = ScriptedLLM(compose=[draft(answer=rep)])
    _, a = run(session, llm, charts="no")
    assert a.answer_md == "Electronics fell by 94,418.36. Furniture rose by 9,434.58."


def test_garbage_twice_gives_fallback(session):
    llm = ScriptedLLM(compose=["not json", "{\"oops\": true}"])
    _, a = run(session, llm, charts="no")
    assert llm.calls == ["compose", "compose"]
    assert a.validation.fallback and FALLBACK_CAVEAT in a.caveats
    assert a.headline == session.results["r1"].summary
    assert a.validation.all_verified


def test_auto_chart_for_trend_question(session):
    trend = session.run_tool("trend_analysis", {"time_column": "order_date",
                                                "metric": {"column": "revenue", "function": "sum"}})
    llm = ScriptedLLM(compose=[draft(findings=[])])
    events, a = run(session, llm, intent="trend", ids=("r1", trend.result_id))
    assert len(a.chart_ids) == 1
    chart = session.results[a.chart_ids[0]]
    assert chart.tool == "create_chart" and chart.data["chart_type"] == "line"
    assert any(e.data.get("auto") for e in events)


def test_no_auto_chart_when_charts_no(session):
    llm = ScriptedLLM(compose=[draft()])
    _, a = run(session, llm, intent="trend", charts="no")
    assert a.chart_ids == []
