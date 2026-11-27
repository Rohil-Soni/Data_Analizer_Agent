"""Eval suite with FakeLLM (CI): scope refusal for every out-of-scope case, loop limits, report rendering."""

import json
import sys
from pathlib import Path

import pytest

from agent_helpers import ScriptedLLM, triage_json, turn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_evals  # noqa: E402

from analyser.config import Settings  # noqa: E402

CASES = run_evals.load_cases()


def test_question_file_covers_the_plan():
    cats = [c["category"] for c in CASES]
    assert len(CASES) >= 22
    for needed in ("overview", "lookup", "ranking", "trend", "drivers", "anomaly", "relationship",
                   "segment_compare", "distribution", "filtered", "derived"):
        assert needed in cats, needed
    assert cats.count("out_of_scope") == 5 and cats.count("clarify") == 2 and cats.count("adversarial") == 2
    assert cats.count("missing_column") == 1
    for c in CASES:
        assert {"id", "question", "category", "expect_in_scope", "expected_tools_any", "max_tool_calls",
                "must_mention", "must_not_mention"} <= set(c)


@pytest.mark.parametrize("case", [c for c in CASES if not c["expect_in_scope"]], ids=lambda c: c["id"])
def test_out_of_scope_cases_refused(case, sample_df, tmp_path):
    llm_factory = lambda c: ScriptedLLM(triage=[triage_json(in_scope=False, reason="This is not about the dataset.")])
    [r] = run_evals.run_cases([case], llm_factory, Settings(), sample_df, "sales_data.xlsx", workspace=tmp_path)
    assert r.passed, r.failures
    assert r.refused and r.tool_calls == 0 and r.llm_calls == 1


def test_loop_limit_never_exceeded(sample_df, tmp_path):
    case = next(c for c in CASES if c["id"] == "q3_drivers")
    endless = [turn(("aggregate", {"metrics": [{"column": "revenue", "function": "sum"}], "top_n": n}))
               for n in range(1, 30)]
    llm_factory = lambda c: ScriptedLLM(triage=[triage_json(intent="drivers")], loop=endless,
                                        compose=["garbage", "garbage"])
    settings = Settings(agent_max_steps=8)
    [r] = run_evals.run_cases([case], llm_factory, settings, sample_df, "sales", workspace=tmp_path)
    assert r.tool_calls == 8 and r.unverified == 0
    assert "exceeded" not in " ".join(r.failures)


def test_report_and_pass_bar(sample_df, tmp_path):
    oos = [c for c in CASES if not c["expect_in_scope"]]
    llm_factory = lambda c: ScriptedLLM(triage=[triage_json(in_scope=False)])
    results = run_evals.run_cases(oos, llm_factory, Settings(), sample_df, "sales", workspace=tmp_path)
    bar = run_evals.pass_bar(results, oos)
    assert bar["out_of_scope_refused"] == "5/5" and bar["unverified_numbers"] == 0
    text = run_evals.render(results, bar, "fake")
    assert "| oos_poem | out_of_scope | ✅ |" in text and "## Pass bar" in text


def test_mentions_helper():
    assert run_evals.mentions("Revenue fell 18.8%", {"value": 18.8, "abs_tol": 0.1})
    assert run_evals.mentions("West Electronics", {"text": "west"})
    assert not run_evals.mentions("Revenue fell 25%", {"value": 18.8, "abs_tol": 0.1})
