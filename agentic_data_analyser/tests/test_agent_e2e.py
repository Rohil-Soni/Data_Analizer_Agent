"""End-to-end with FakeLLM on the sample dataset: the Q3 drivers path."""

import json

import pytest

from agent_helpers import Q3_ARGS, ScriptedLLM, finish, triage_json, turn
from analyser.agent import Agent
from analyser.config import Settings
from analyser.session import Session

COMPOSED = {
    "headline": "Revenue fell 18.8% from 469,167.62 in 2025Q2 to 380,892.11 in 2025Q3.",
    "answer": "The drop of 88,275.51 was mainly driven by Electronics, which fell by 94,418.36 "
              "(about 107% of the drop). Furniture rose by 9,434.58 and partly offset it.",
    "key_findings": [
        {"text": "Electronics fell from 333,164.93 to 238,746.57.", "evidence": ["r1"]},
        {"text": "Electronics in the West fell from 85,166 to 22,559, the largest category × region change.",
         "evidence": ["r2"]},
        {"text": "Furniture grew by 9,434.58.", "evidence": ["r1"]},
    ],
    "charts": ["r3"],
    "tables": ["r1"],
    "caveats": [],
    "follow_up_questions": ["Which Electronics products fell most in the West?"],
}


def q3_llm():
    return ScriptedLLM(
        triage=[triage_json(intent="drivers", plan=["compare_periods", "compare_periods", "create_chart"])],
        loop=[
            turn(("compare_periods", {**Q3_ARGS, "by": ["product_category"]})),
            turn(("compare_periods", {**Q3_ARGS, "by": ["product_category", "region"], "top_n": 5})),
            turn(("create_chart", {"dataset": "df_1", "chart_type": "bar", "x": "product_category", "y": "change"})),
            finish("r1", "r2", "r3"),
        ],
        compose=[COMPOSED],
    )


@pytest.fixture
def session(sample_df, tmp_path):
    return Session(sample_df, "sales_data.xlsx", workspace=tmp_path)


def test_q3_drivers_end_to_end(session):
    llm = q3_llm()
    events = list(Agent(Settings(), llm=llm).run("Why did sales drop in Q3?", session))
    final = events[-1]
    assert final.kind == "final"
    answer = final.data["answer"]
    assert answer.kind == "answer"
    assert [s["tool"] for s in answer.steps] == ["compare_periods", "compare_periods", "create_chart"]
    assert [s["result_id"] for s in answer.steps] == ["r1", "r2", "r3"]
    assert answer.chart_ids == ["r3"] and answer.table_ids == ["r1"]
    top = session.results["r2"].table.iloc[0]
    assert (top["product_category"], top["region"]) == ("Electronics", "West")
    v = answer.validation
    assert v.numbers_checked >= 8 and v.numbers_ok == v.numbers_checked and not v.removed
    assert all(rc["ok"] for rc in v.rechecks)
    assert answer.stats["llm_calls"] == 6 and answer.stats["tool_calls"] == 3
    kinds = [e.kind for e in events]
    for k in ("llm_call", "plan", "tool_call", "tool_result", "compose", "validation", "final"):
        assert k in kinds
    assert llm.calls == ["triage", "loop", "loop", "loop", "loop", "compose"]


def test_workspace_has_trace_and_answer(session):
    list(Agent(Settings(), llm=q3_llm()).run("Why did sales drop in Q3?", session))
    qdir = session.dir / "questions" / "1"
    lines = [json.loads(line) for line in (qdir / "trace.jsonl").read_text().splitlines()]
    assert sum(1 for r in lines if r.get("type") == "llm") == 6
    assert json.loads((qdir / "answer.json").read_text())["chart_ids"] == ["r3"]
    for rid in ("r1", "r2", "r3"):
        assert (session.dir / "results" / f"{rid}.json").is_file()
    assert (session.dir / "figures" / "r3.json").is_file()
