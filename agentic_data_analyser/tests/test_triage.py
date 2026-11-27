"""Triage: deterministic pre-checks, scope refusal, clarification, plan validation, defaults."""

import pytest

from agent_helpers import ScriptedLLM, drive, triage_json
from analyser.agent import Agent
from analyser.agent.trace import RunTrace
from analyser.agent.triage import parse_triage, precheck, triage
from analyser.config import Settings
from analyser.session import Session


@pytest.fixture
def session(sample_df, tmp_path):
    return Session(sample_df, "sales_data.xlsx", workspace=tmp_path)


def run_agent(llm, session, question):
    events = list(Agent(Settings(workspace_dir=session.dir.parent), llm=llm).run(question, session))
    return events, events[-1].data["answer"]


def test_out_of_scope_refused_and_loop_never_runs(session):
    llm = ScriptedLLM(triage=[triage_json(in_scope=False, reason="Writing poems is not data analysis.")])
    events, answer = run_agent(llm, session, "write a poem about sales")
    assert answer.kind == "refusal"
    assert answer.headline.startswith("I can only analyse the dataset you've loaded — **sales_data.xlsx** (3,169 rows")
    assert "writing poems is not data analysis" in answer.headline and answer.suggestions
    assert any(e.kind == "refusal" for e in events)
    assert llm.calls == ["triage"]


def test_clarify_returns_question(session):
    llm = ScriptedLLM(triage=[triage_json(clarify="Which metric do you mean: revenue or units?")])
    _, answer = run_agent(llm, session, "how is it doing?")
    assert answer.kind == "clarify" and answer.headline == "Which metric do you mean: revenue or units?"
    assert llm.calls == ["triage"]


def test_in_scope_gives_plan_and_drops_unknown_tools(session):
    llm = ScriptedLLM(triage=[triage_json(intent="drivers", plan=["compare_periods", "magic_tool", "create_chart"])])
    events, result = drive(triage("why did sales drop?", session, llm, RunTrace(None)))
    assert result.kind == "analyse" and result.intent == "drivers"
    assert [p["tool"] for p in result.plan] == ["compare_periods", "create_chart"]
    assert result.dropped_tools == ["magic_tool"]
    assert "1) compare_periods" in result.plan_lines


def test_malformed_json_retries_then_defaults(session):
    llm = ScriptedLLM(triage=["not json at all", "still not json"])
    _, result = drive(triage("total revenue?", session, llm, RunTrace(None)))
    assert llm.calls == ["triage", "triage"]
    assert result.in_scope and result.intent == "other" and result.plan == [] and not result.parsed
    assert result.output_preferences == {"length": "standard", "format": "auto", "charts": "auto"}


def test_missing_keys_get_safe_defaults():
    r = parse_triage({"intent": "weird", "output_preferences": {"length": "huge"}, "plan": "nope"})
    assert r.in_scope and r.intent == "other" and r.output_preferences["length"] == "standard" and r.plan == []


def test_prechecks_need_no_llm(session):
    assert precheck("", session).kind == "empty"
    assert precheck("hello!", session).kind == "greeting"
    assert precheck("what is total revenue", session) is None
    assert precheck("anything", None).kind == "no_dataset"
    llm = ScriptedLLM()
    _, answer = run_agent(llm, session, "hi")
    assert answer.kind == "greeting" and len(answer.suggestions) == 4 and llm.calls == []


def test_unreachable_llm_message(session):
    from analyser.llm.fake import FakeLLM

    llm = FakeLLM([FakeLLM.unavailable()])
    _, answer = run_agent(llm, session, "total revenue?")
    assert answer.kind == "error" and "isn't reachable" in answer.headline
