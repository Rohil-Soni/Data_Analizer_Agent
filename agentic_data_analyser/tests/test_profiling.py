import json

import numpy as np
import pandas as pd
import pytest

from analyser.profiling import (
    BOOLEAN,
    CATEGORICAL,
    DATETIME,
    IDENTIFIER,
    NUMERIC,
    TEXT,
    detect_role,
    profile_dataframe,
)


@pytest.mark.parametrize(
    "values,name,expected",
    [
        ([1.5, 2.5, 3.0] * 10, "price", NUMERIC),
        (list(range(100)), "customer_id", IDENTIFIER),
        (list(range(100)), "units", NUMERIC),  # unique ints but no id-like name
        ([f"ORD-{i}" for i in range(100)], "order", IDENTIFIER),
        (["a", "b", "c"] * 30, "grade", CATEGORICAL),
        (["yes", "no"] * 20, "churned", BOOLEAN),
        ([0, 1, 1, 0] * 10, "flag", BOOLEAN),
        ([True, False] * 5, "active", BOOLEAN),
        ([("long free text comment number %d " % i) * 3 for i in range(40)], "comment", TEXT),
    ],
)
def test_detect_role(values, name, expected):
    assert detect_role(pd.Series(values), name) == expected


def test_detect_role_datetime():
    assert detect_role(pd.Series(pd.date_range("2024-01-01", periods=10)), "d") == DATETIME


def test_sample_profile_roles(sample_df):
    p = profile_dataframe(sample_df, "sales_data.xlsx")
    roles = p.roles
    assert roles["order_id"] == IDENTIFIER
    assert roles["order_date"] == DATETIME
    for c in ("region", "product_category", "product", "customer_segment"):
        assert roles[c] == CATEGORICAL
    for c in ("units", "unit_price", "discount", "revenue"):
        assert roles[c] == NUMERIC
    assert p.n_rows == len(sample_df)
    assert p.duplicate_rows == 3


def test_numeric_stats_match_pandas(sample_df):
    p = profile_dataframe(sample_df)
    st = p.column("revenue").stats
    assert st["sum"] == pytest.approx(sample_df["revenue"].sum(), rel=1e-9)
    assert st["median"] == pytest.approx(sample_df["revenue"].median())
    assert st["max"] == pytest.approx(sample_df["revenue"].max())


def test_datetime_stats(sample_df):
    st = profile_dataframe(sample_df).column("order_date").stats
    assert st["min"].startswith("2025-01-01")
    assert st["max"].startswith("2025-12-31")
    assert st["granularity"] == "daily"


def test_quality_issues_on_sample(sample_df):
    kinds = {(i.kind, i.column) for i in profile_dataframe(sample_df).issues}
    assert ("duplicate_rows", None) in kinds
    assert ("missing_values", "discount") in kinds
    assert ("outliers", "units") in kinds


def test_quality_issue_kinds():
    df = pd.DataFrame(
        {
            "const": ["x"] * 10,
            "mostly_missing": [1.0] + [np.nan] * 9,
            "city": ["Delhi", "delhi ", "Mumbai", "Pune", "Delhi", "Pune", "Mumbai", "Pune", "Delhi", "Pune"],
        }
    )
    issues = profile_dataframe(df).issues
    found = {(i.kind, i.column): i for i in issues}
    assert ("constant_column", "const") in found
    assert found[("missing_values", "mostly_missing")].severity == "warning"  # 90% missing
    assert "delhi" in found[("inconsistent_labels", "city")].message.lower()


def test_llm_context_contents_and_bound(sample_df):
    p = profile_dataframe(sample_df, "sales_data.xlsx")
    ctx = p.llm_context()
    assert "3,169 rows × 10 columns" in ctx
    assert "region [categorical, 4 values]" in ctx
    assert "order_date [datetime] 2025-01-01 → 2025-12-31" in ctx
    assert "duplicate" in ctx
    assert len(p.llm_context(max_chars=400)) <= 400


def test_llm_context_wide_table_truncates():
    wide = pd.DataFrame({f"col_{i}": np.arange(5) * i for i in range(500)})
    ctx = profile_dataframe(wide).llm_context(max_chars=2000)
    assert len(ctx) <= 2000
    assert "truncated" in ctx


def test_profile_is_json_serialisable(sample_df):
    json.dumps(profile_dataframe(sample_df).to_dict())


def test_empty_column_and_all_nan_numeric():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [np.nan, np.nan, np.nan]})
    p = profile_dataframe(df)
    assert any(i.kind == "empty_column" and i.column == "b" for i in p.issues)
