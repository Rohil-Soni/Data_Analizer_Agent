"""Tool loop with FakeLLM: chaining, guards, compaction, text tool calls, finish handling."""

import itertools
import json

import pandas as pd
import pytest

from agent_helpers import ScriptedLLM, drive, finish, turn
from analyser.agent.loop import run_tool_loop
from analyser.agent.trace import RunTrace
from analyser.agent.triage import TriageResult
from analyser.config import Settings
from analyser.llm.fake import FakeLLM
from analyser.session import Session
from analyser.tools import TOOLS

SETTINGS = Settings(agent_max_steps=8, agent_max_seconds=180, llm_context_budget_tokens=24000)
AGG = {"metrics": [{"column": "sales", "function": "sum"}], "group_by": ["cat"]}


@pytest.fixture
def session(tmp_path):
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-15", "2025-02-10", "2025-04-05", "2025-04-20", "2025-07-01", "2025-08-15"]),
            "region": ["N", "S", "N", "S", "N", "S"],
            "cat": ["A", "A", "B", "B", "A", "B"],
            "sales": [100.0, 200.0, 300.0, 400.0, 50.0, 150.0],
        }
    )
    return Session(df, "tiny.csv", workspace=tmp_path)


def loop(session, llm, settings=SETTINGS, clock=None):
    kwargs = {"clock": clock} if clock else {}
    events, outcome = drive(run_tool_loop("q", TriageResult(), session, llm, settings, RunTrace(None), **kwargs))
    return events, outcome


def test_happy_path_three_chained_tools(session):
    llm = ScriptedLLM(loop=[
        turn(("filter_rows", {"conditions": [{"column": "region", "operator": "==", "value": "N"}]})),
        turn(("aggregate", {**AGG, "dataset": "df_1"})),
        turn(("create_chart", {"dataset": "df_2", "chart_type": "bar", "x": "cat", "y": "sum_sales"})),
        finish("r1", "r2", "r3"),
    ])
    events, out = loop(session, llm)
    assert out.status == "done" and out.stop_reason == "finish" and out.steps_used == 3
    assert out.result_ids == ["r1", "r2", "r3"]
    assert session.results["r2"].table.set_index("cat")["sum_sales"].to_dict() == {"A": 150.0, "B": 300.0}
    assert session.results["r3"].figure is not None
    # every tool message answers its call id
    msgs = llm.requests[-1]["messages"]
    call_ids = [c["id"] for m in msgs if m["role"] == "assistant" for c in m.get("tool_calls", [])]
    reply_ids = [m["tool_call_id"] for m in msgs if m["role"] == "tool"]
    assert call_ids[:3] == reply_ids[:3]
    assert json.loads(msgs[3]["content"])["result_id"] == "r1"


def test_duplicate_call_blocked_without_rerun(session, monkeypatch):
    calls = []
    original = TOOLS["aggregate"].func
    monkeypatch.setattr(TOOLS["aggregate"], "func", lambda *a, **k: calls.append(1) or original(*a, **k))
    llm = ScriptedLLM(loop=[turn(("aggregate", AGG)), turn(("aggregate", AGG)), finish("r1")])
    events, out = loop(session, llm)
    assert len(calls) == 1 and len(session.results) == 1 and out.steps_used == 1
    assert any(e.kind == "guard" and e.data.get("guard") == "duplicate" for e in events)
    dup_reply = json.loads(llm.requests[2]["messages"][-1]["content"])
    assert "already computed as r1" in dup_reply["note"]


def test_error_then_fix(session):
    llm = ScriptedLLM(loop=[
        turn(("aggregate", {"metrics": [{"column": "salez", "function": "sum"}]})),
        turn(("aggregate", AGG)),
        finish(),
    ])
    events, out = loop(session, llm)
    first_reply = json.loads(llm.requests[1]["messages"][-1]["content"])
    assert first_reply["ok"] is False and "Did you mean: sales" in first_reply["error"] and first_reply["hint"]
    assert out.status == "done" and out.result_ids == ["r2"]


def test_error_streak_stops(session):
    bad = ("aggregate", {"metrics": [{"column": "nope", "function": "sum"}]})
    llm = ScriptedLLM(loop=[turn(bad, bad), turn(bad, bad)])
    _, out = loop(session, llm)
    assert out.stop_reason == "error_streak" and out.status == "stopped"
    assert llm.calls.count("loop") == 2 and len(session.results) == 3
    assert "3 failed tool calls" in out.notes[-1]


def test_step_cap_stops(session):
    llm = ScriptedLLM(loop=[turn(("aggregate", {**AGG, "top_n": n})) for n in range(1, 10)])
    _, out = loop(session, llm, settings=Settings(agent_max_steps=2))
    assert out.stop_reason == "step_cap" and out.steps_used == 2 and len(session.results) == 2
    assert out.result_ids == ["r1", "r2"]


def test_step_cap_mid_turn(session):
    llm = ScriptedLLM(loop=[turn(*[("aggregate", {**AGG, "top_n": n}) for n in range(1, 5)])])
    _, out = loop(session, llm, settings=Settings(agent_max_steps=2))
    assert out.stop_reason == "step_cap" and len(session.results) == 2


def test_wall_clock_stops(session):
    ticks = itertools.chain([0.0], itertools.repeat(1_000.0))
    llm = ScriptedLLM(loop=[turn(("aggregate", AGG))])
    _, out = loop(session, llm, clock=lambda: next(ticks))
    assert out.stop_reason == "wall_clock" and llm.calls == []


def test_no_progress_stops(session):
    llm = ScriptedLLM(loop=[turn(("aggregate", AGG)), turn(("aggregate", AGG)), turn(("aggregate", AGG)),
                            turn(("aggregate", AGG))])
    _, out = loop(session, llm)
    assert out.stop_reason == "no_progress" and out.result_ids == ["r1"]


def test_empty_turns_stop(session):
    llm = ScriptedLLM(loop=[FakeLLM.text(""), FakeLLM.text("   ")])
    _, out = loop(session, llm)
    assert out.stop_reason == "empty_turns"


def test_compaction_and_get_result(session, sample_df):
    big = Session(sample_df, "sales", workspace=session.dir.parent)
    calls = [turn(("filter_rows", {"sort_by": "revenue", "limit": 200, "ascending": bool(i % 2),
                                   "columns": ["order_id", "product", "revenue"] if i < 2 else None}))
             for i in range(4)]
    llm = ScriptedLLM(loop=calls + [turn(("get_result", {"result_id": "r1", "max_rows": 3})), finish("r1")])
    events, out = loop(big, llm, settings=Settings(llm_context_budget_tokens=2500))
    assert any(e.kind == "compaction" for e in events)
    last = llm.requests[-1]["messages"]
    tool_payloads = [json.loads(m["content"]) for m in last if m["role"] == "tool"]
    assert tool_payloads[0].get("compacted") is True and tool_payloads[0]["result_id"] == "r1"
    assert tool_payloads[-1]["result_id"] == "r1" and len(tool_payloads[-1]["table"]["rows"]) == 3
    assert len(big.results) == 4  # get_result does not create a result


def test_text_json_tool_call_fallback(session):
    text = 'Calling the tool:\n```json\n{"name": "aggregate", "arguments": ' + json.dumps(AGG) + "}\n```"
    llm = ScriptedLLM(loop=[FakeLLM.text(text), finish("r1")])
    _, out = loop(session, llm)
    assert out.result_ids == ["r1"] and session.results["r1"].tool == "aggregate"


def test_prose_reply_ends_loop(session):
    llm = ScriptedLLM(loop=[turn(("aggregate", AGG)), FakeLLM.text("Revenue is mostly category B.")])
    _, out = loop(session, llm)
    assert out.stop_reason == "text_final" and out.result_ids == ["r1"]


def test_finish_insufficient_data(session):
    llm = ScriptedLLM(loop=[finish(status="insufficient_data", notes="There is no profit column.")])
    _, out = loop(session, llm)
    assert out.status == "insufficient_data" and out.notes == ["There is no profit column."] and out.result_ids == []


def test_malformed_arguments_get_one_chance(session):
    llm = ScriptedLLM(loop=[turn(("aggregate", "{bad json")), turn(("aggregate", AGG)), finish()])
    _, out = loop(session, llm)
    reply = json.loads(llm.requests[1]["messages"][-1]["content"])
    assert reply["ok"] is False and "valid JSON" in reply["error"]
    assert out.result_ids == ["r1"]


def test_tool_replies_carry_budget_and_finish_hint(session):
    llm = ScriptedLLM(loop=[turn(("aggregate", {**AGG, "top_n": n})) for n in range(1, 4)] + [finish()])
    loop(session, llm, settings=Settings(agent_max_steps=8))
    replies = [json.loads(m["content"]) for m in llm.requests[-1]["messages"] if m["role"] == "tool"]
    assert [(r["steps_used"], r["steps_left"]) for r in replies] == [(1, 7), (2, 6), (3, 5)]
    assert ["hint_next" in r for r in replies] == [False, False, True]  # planned = 2 (no triage plan)
    nudges = [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "user" and "Budget check" in m["content"]]
    assert [n.split(" tool calls")[0] for n in nudges] == ["Budget check: 2 of 8", "Budget check: 3 of 8"]
    assert "call finish_analysis now" in nudges[0]
