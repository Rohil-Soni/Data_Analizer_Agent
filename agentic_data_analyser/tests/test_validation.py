"""Fact sheet, number extraction/checks, evidence, wording, repetition and arithmetic re-checks."""

import pandas as pd
import pytest

from analyser.session import Session
from analyser.validation.checks import (
    check_causal_language,
    check_evidence,
    check_numbers,
    check_repetition,
    extract_numbers,
    recheck,
)
from analyser.validation.facts import FactSheet, FactValue, build_facts, fmt_number

Q3 = {"time_column": "order_date", "time_grain": "quarter", "period_a": "2025Q2", "period_b": "2025Q3",
      "metric": {"column": "revenue", "function": "sum"}, "by": ["product_category"]}


@pytest.fixture(scope="module")
def q3_session(sample_df, tmp_path_factory):
    s = Session(sample_df, "sales", workspace=tmp_path_factory.mktemp("ws"))
    s.run_tool("compare_periods", Q3)
    return s


def test_compare_periods_facts(q3_session):
    facts = build_facts(q3_session.results, ["r1"])
    labels = {v.label: v.value for v in facts.values}
    assert labels["total a"] == pytest.approx(469167.62, abs=0.01)
    assert labels["total b"] == pytest.approx(380892.11, abs=0.01)
    assert labels["total change"] == pytest.approx(-88275.51, abs=0.01)
    assert labels["total pct change"] == pytest.approx(-18.815, abs=0.01)
    text = facts.text()
    assert "[r1] Electronics — 2025Q2: 333,164.93, 2025Q3: 238,746.57, change: -94,418.36" in text
    assert any("Furniture" in line and "9,434.58" in line for line in facts.lines)


def test_fmt_number():
    assert fmt_number(1234567) == "1,234,567"
    assert fmt_number(-88275.514) == "-88,275.51"
    assert fmt_number(18.81512) == "18.8151"
    assert fmt_number(0.86412) == "0.8641"
    assert fmt_number(3.0) == "3"


def _facts(*values):
    return FactSheet(values=[FactValue(v, str(v), "r1", "x") for v in values])


FACTS = _facts(469167.62, 380892.11, -88275.51, -18.815, 333164.93, 238746.57, -94418.36, 106.96, 9434.58, 0.8642,
               1_200_000, 3, 63, 6, 0.188)

CASES = [
    ("fell 18.8% to 380,892", True),
    ("fell 25%", False),
    ("in 2025", True),
    ("sales were $1.2M", True),
    ("sales were $1.5M", False),
    ("Electronics −94k", True),
    ("Electronics -94,418.36", True),
    ("Electronics (94,418.36)", True),
    ("107% of the drop", True),
    ("Q2 total 469,167.62", True),
    ("Q2 total 469,168", True),
    ("Q2 total 469.2k", True),
    ("Q2 total 470,000", True),
    ("Q2 total 480,000", False),
    ("r = 0.86", True),
    ("r = 0.95", False),
    ("a fall of 18.8 percent", True),
    ("3 duplicate rows", True),
    ("4 duplicate rows", False),
    ("63 missing values", True),
    ("units of 60–120", False),
    ("1. Electronics\n2. Furniture", True),
    ("on 2025-07-01 in 2025Q3 (df_3, r2)", True),
    ("Q3 vs Q2", True),
    ("fell by 0.188", True),
    ("fell 18.8% (0.188 as a fraction)", True),
    ("revenue was 1 million", False),
    ("revenue was 1.2 million", True),
    ("Furniture +9,434.58", True),
    ("Furniture +9,435", True),
    ("total 2,000,000", False),
]


@pytest.mark.parametrize("text, ok", CASES)
def test_check_numbers_table(text, ok):
    report = check_numbers(text, FACTS, question="")
    assert (not report.unsupported) == ok, (text, report.unsupported_raw)


def test_numbers_in_question_are_allowed():
    assert not check_numbers("The top 5 regions", _facts(), question="Show the top 5 regions").unsupported
    assert check_numbers("The top 5 regions", _facts(), question="Show the regions").unsupported


def test_extract_numbers_details():
    nums = extract_numbers("Revenue −1,234.5 (2,000) $1.2M 18.8% and 94k")
    assert [n.value for n in nums] == [-1234.5, -2000, 1_200_000, 18.8, 94_000]
    assert nums[3].is_percent and nums[0].decimals == 1


def test_evidence_check(q3_session):
    results = q3_session.results
    assert check_evidence([{"text": "x", "evidence": ["r1"]}], results) == []
    assert check_evidence([{"text": "x", "evidence": []}], results)
    assert check_evidence([{"text": "x", "evidence": ["r99"]}], results)


def test_causal_language():
    text = "Revenue fell because Electronics dropped. Furniture rose."
    assert check_causal_language(text, has_driver_result=False) == ["Revenue fell because Electronics dropped."]
    assert check_causal_language(text, has_driver_result=True) == []
    assert check_causal_language("Revenue fell, mainly driven by Electronics.", False) == []


def test_repetition():
    text, changed = check_repetition("Revenue fell. Revenue fell. Electronics dropped.")
    assert changed and text == "Revenue fell. Electronics dropped."
    loop = " ".join(f"The total revenue for the region was high in month {i}." for i in range(5))
    text, changed = check_repetition(loop)
    assert changed and text.count("The total revenue for the region was high") == 2
    assert check_repetition("One. Two.") == ("One. Two.", False)


def test_recheck_passes_and_catches_tampering(sample_df, tmp_path):
    s = Session(sample_df, "sales", workspace=tmp_path)
    cp = s.run_tool("compare_periods", Q3)
    agg = s.run_tool("aggregate", {"metrics": [{"column": "revenue", "function": "sum"}],
                                   "group_by": ["region"], "percent_of_total": True})
    assert recheck(cp, s).ok and recheck(agg, s).ok
    cp.table.loc[0, "change"] += 1000
    assert not recheck(cp, s).ok
    agg.table.loc[0, "pct_of_total"] += 5
    assert not recheck(agg, s).ok
    assert recheck(s.run_tool("describe_statistics", {}), s) is None
