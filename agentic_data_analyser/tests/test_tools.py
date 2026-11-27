"""Analysis tools checked against hand-computed values (tiny table) and pandas (sample data)."""

import json

import numpy as np
import pandas as pd
import pytest

from analyser.datastore import DataStore
from analyser.tools import TOOLS, run_tool, tool_declarations
from analyser.tools.analysis import normalize_period


@pytest.fixture
def tiny():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-15", "2025-02-10", "2025-04-05", "2025-04-20", "2025-07-01", "2025-08-15"]),
            "region": ["N", "S", "N", "S", "N", "S"],
            "cat": ["A", "A", "B", "B", "A", "B"],
            "sales": [100.0, 200.0, 300.0, 400.0, 50.0, 150.0],
            "units": [1, 2, 3, 4, 1, 3],
        }
    )


@pytest.fixture
def store(tiny):
    return DataStore(tiny)


def ok(res):
    assert res.ok, res.error
    return res


# ---------------------------------------------------------------- statistics


def test_statistics_hand_values(store):
    r = ok(run_tool("describe_statistics", {"columns": ["sales"]}, store))
    s = r.data["sales"]
    assert s["sum"] == 1200 and s["mean"] == 200 and s["median"] == 175
    assert s["min"] == 50 and s["max"] == 400 and s["count"] == 6


def test_statistics_grouped(store):
    r = ok(run_tool("describe_statistics", {"columns": ["sales"], "group_by": ["region"]}, store))
    t = r.table.set_index("region")
    assert t.loc["N", "sum_sales"] == 450 and t.loc["S", "sum_sales"] == 750


# ---------------------------------------------------------------- filter


def test_filter_numeric(store):
    r = ok(run_tool("filter_rows", {"conditions": [{"column": "sales", "operator": ">=", "value": "200"}]}, store))
    assert r.data["rows_out"] == 3
    assert r.output_dataset == "df_1"
    assert sorted(store.get("df_1")["sales"]) == [200, 300, 400]


def test_filter_text_is_case_insensitive(store):
    r = ok(run_tool("filter_rows", {"conditions": [{"column": "Region", "operator": "==", "value": "n"}]}, store))
    assert r.data["rows_out"] == 3
    assert any("Interpreted column" in n for n in r.notes)


def test_filter_date_between_includes_end_day(store):
    cond = {"column": "date", "operator": "between", "values": ["2025-04-01", "2025-04-20"]}
    assert ok(run_tool("filter_rows", {"conditions": [cond]}, store)).data["rows_out"] == 2


def test_filter_in_and_or_logic(store):
    conds = [
        {"column": "cat", "operator": "in", "values": ["a"]},
        {"column": "sales", "operator": ">", "value": 350},
    ]
    assert ok(run_tool("filter_rows", {"conditions": conds, "logic": "or"}, store)).data["rows_out"] == 4
    assert ok(run_tool("filter_rows", {"conditions": conds}, store)).data["rows_out"] == 0


def test_filter_sort_limit(store):
    r = ok(run_tool("filter_rows", {"sort_by": "sales", "limit": 2}, store))
    assert store.get(r.output_dataset)["sales"].tolist() == [400, 300]


def test_filter_missing_value_hint(store):
    r = ok(run_tool("filter_rows", {"conditions": [{"column": "region", "operator": "==", "value": "West"}]}, store))
    assert r.data["rows_out"] == 0
    assert any("not found" in n for n in r.notes)


# ---------------------------------------------------------------- aggregate


def test_aggregate_by_group(store):
    r = ok(run_tool("aggregate", {"metrics": [{"column": "sales", "function": "sum"}], "group_by": ["region"],
                                  "percent_of_total": True}, store))
    t = r.table.set_index("region")
    assert t.loc["S", "sum_sales"] == 750 and t.loc["N", "sum_sales"] == 450
    assert t.loc["S", "pct_of_total"] == pytest.approx(62.5)
    assert r.table.iloc[0]["region"] == "S"  # sorted desc by default
    assert r.data["total_sum_sales"] == 1200


def test_aggregate_by_quarter_and_count(store):
    r = ok(run_tool("aggregate", {"metrics": [{"column": "sales", "function": "sum"}, {"function": "count", "column": "*"}],
                                  "time_column": "date", "time_grain": "quarter"}, store))
    assert r.table["date_quarter"].tolist() == ["2025Q1", "2025Q2", "2025Q3"]
    assert r.table["sum_sales"].tolist() == [300, 700, 200]
    assert r.table["row_count"].tolist() == [2, 2, 2]


def test_aggregate_overall_and_month(store):
    r = ok(run_tool("aggregate", {"metrics": [{"column": "units", "function": "mean"}]}, store))
    assert r.table.iloc[0]["mean_units"] == pytest.approx(14 / 6)
    r = ok(run_tool("aggregate", {"metrics": [{"column": "sales", "function": "sum"}], "time_column": "date",
                                  "time_grain": "month"}, store))
    assert r.table["date_month"].tolist() == ["2025-01", "2025-02", "2025-04", "2025-07", "2025-08"]


def test_chaining_filter_then_aggregate(store):
    f = ok(run_tool("filter_rows", {"conditions": [{"column": "cat", "operator": "==", "value": "B"}]}, store))
    a = ok(run_tool("aggregate", {"dataset": f.output_dataset, "metrics": [{"column": "sales", "function": "sum"}]}, store))
    assert a.table.iloc[0]["sum_sales"] == 850


# ---------------------------------------------------------------- compare periods


def test_compare_periods_hand_values(store):
    r = ok(run_tool("compare_periods", {"time_column": "date", "time_grain": "quarter", "period_a": "Q2 2025",
                                        "period_b": "2025-Q3", "metric": {"column": "sales", "function": "sum"},
                                        "by": ["cat"]}, store))
    d = r.data
    assert (d["total_a"], d["total_b"], d["total_change"]) == (700, 200, -500)
    assert d["total_pct_change"] == pytest.approx(-500 / 7)
    t = r.table.set_index("cat")
    assert t.loc["B", "change"] == -550 and t.loc["A", "change"] == 50
    assert t.loc["B", "share_of_total_change_pct"] == pytest.approx(110)
    assert t.loc["A", "share_of_total_change_pct"] == pytest.approx(-10)
    assert r.table.iloc[0]["cat"] == "B"  # biggest drop first
    assert d["top_drivers"][0]["cat"] == "B"


def test_compare_periods_unknown_period(store):
    r = run_tool("compare_periods", {"time_column": "date", "time_grain": "quarter", "period_a": "2024Q1",
                                     "period_b": "2025Q3", "metric": {"column": "sales", "function": "sum"}}, store)
    assert not r.ok and "Available" in r.error


@pytest.mark.parametrize(
    "label,grain,expected",
    [("2025Q3", "quarter", "2025Q3"), ("Q3 2025", "quarter", "2025Q3"), ("2025-q3", "quarter", "2025Q3"),
     ("Jul 2025", "month", "2025-07"), ("2025-07", "month", "2025-07"), ("2025", "year", "2025"),
     ("2025-07-03", "week", "2025-06-30")],
)
def test_normalize_period(label, grain, expected):
    assert normalize_period(label, grain) == expected


# ---------------------------------------------------------------- correlation / outliers


def test_correlation_matches_numpy(store, tiny):
    r = ok(run_tool("correlation", {"columns": ["sales", "units"]}, store))
    expected = np.corrcoef(tiny["sales"], tiny["units"])[0, 1]
    assert r.table.iloc[0]["r"] == pytest.approx(expected)
    assert "not causation" in " ".join(r.notes)


def test_correlation_target_spearman(store):
    r = ok(run_tool("correlation", {"target": "sales", "method": "spearman"}, store))
    assert set(r.table["column_b"]) == {"units"}


def test_outliers_iqr_hand_values():
    st = DataStore(pd.DataFrame({"v": [10, 11, 12, 13, 14, 100]}))
    r = ok(run_tool("detect_outliers", {"column": "v", "log_scale": "no"}, st))
    # q1=11.25, q3=13.75, IQR=2.5 → bounds 7.5 .. 17.5
    assert r.data["lower_bound"] == pytest.approx(7.5) and r.data["upper_bound"] == pytest.approx(17.5)
    assert r.data["outlier_count"] == 1 and r.data["high_count"] == 1
    assert st.get(r.output_dataset)["v"].tolist() == [100]


def test_outliers_zscore():
    vals = [10.0] * 50 + [11.0] * 50 + [100.0]
    st = DataStore(pd.DataFrame({"v": vals}))
    r = ok(run_tool("detect_outliers", {"column": "v", "method": "zscore", "log_scale": "no"}, st))
    assert r.data["outlier_count"] == 1


# ---------------------------------------------------------------- registry behaviour


def test_unknown_column_suggests(store):
    r = run_tool("aggregate", {"metrics": [{"column": "sale", "function": "sum"}]}, store)
    assert not r.ok and "Did you mean: sales" in r.error


def test_validation_errors(store):
    assert "Unknown tool" in run_tool("nope", {}, store).error
    assert "Missing required argument 'metrics'" in run_tool("aggregate", {}, store).error
    bad_enum = run_tool("aggregate", {"metrics": [{"column": "sales", "function": "sum"}], "time_grain": "decade",
                                      "time_column": "date"}, store)
    assert not bad_enum.ok and "must be one of" in bad_enum.error
    assert "not numeric" in run_tool("describe_statistics", {"columns": ["region"]}, store).error
    assert "does not exist" in run_tool("describe_statistics", {"dataset": "df_99"}, store).error


def test_tool_crash_is_contained(store, monkeypatch):
    def boom(store, **kw):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(TOOLS["correlation"], "func", boom)
    r = run_tool("correlation", {}, store)
    assert not r.ok and "Internal error" in r.error and "kaboom" in r.error


def test_unknown_args_ignored_with_note(store):
    r = ok(run_tool("describe_statistics", {"columns": ["sales"], "foo": 1}, store))
    assert any("foo" in n for n in r.notes)


def test_llm_payload_is_json_and_capped(sample_df):
    st = DataStore(sample_df)
    r = ok(run_tool("filter_rows", {"sort_by": "revenue", "limit": 100}, st))
    payload = r.to_llm()
    json.dumps(payload)
    assert len(payload["table"]["rows"]) == 25 and payload["table"]["total_rows"] == 100


def test_declarations_are_well_formed():
    decls = tool_declarations()
    assert {d["name"] for d in decls} == set(TOOLS)
    for d in decls:
        assert d["parameters"]["type"] == "object" and d["description"]
        json.dumps(d)


# ---------------------------------------------------------------- the planted story in the sample data


def test_sample_q3_drop_drivers(sample_df):
    st = DataStore(sample_df)
    r = ok(run_tool("compare_periods", {"time_column": "order_date", "time_grain": "quarter", "period_a": "2025Q2",
                                        "period_b": "2025Q3", "metric": {"column": "revenue", "function": "sum"},
                                        "by": ["product_category"]}, st))
    q = sample_df.assign(q=sample_df["order_date"].dt.quarter)
    exp = q[q.q.isin([2, 3])].pivot_table(index="product_category", columns="q", values="revenue", aggfunc="sum")
    t = r.table.set_index("product_category")
    assert t.loc["Electronics", "change"] == pytest.approx(exp.loc["Electronics", 3] - exp.loc["Electronics", 2])
    assert r.table.iloc[0]["product_category"] == "Electronics"
    r2 = ok(run_tool("compare_periods", {"time_column": "order_date", "time_grain": "quarter", "period_a": "2025Q2",
                                         "period_b": "2025Q3", "metric": {"column": "revenue", "function": "sum"},
                                         "by": ["product_category", "region"], "top_n": 1}, st))
    top = r2.table.iloc[0]
    assert (top["product_category"], top["region"]) == ("Electronics", "West")


# ---------------------------------------------------------------- Phase 4: category dtype (observed=True)


@pytest.fixture
def cat_store(tiny):
    df = tiny.copy()
    df["region"] = pd.Categorical(df["region"], categories=["N", "S", "W"])  # W is unused
    df["cat"] = df["cat"].astype("category")
    return DataStore(df)


def test_category_aggregate_has_no_empty_groups(cat_store):
    r = ok(run_tool("aggregate", {"metrics": [{"column": "sales", "function": "sum"}],
                                  "group_by": ["region", "cat"]}, cat_store))
    assert len(r.table) == 4  # N/A, N/B, S/A, S/B — no cartesian product with the unused 'W'
    assert r.table["sum_sales"].sum() == 1200


def test_category_describe_statistics(cat_store):
    r = ok(run_tool("describe_statistics", {"columns": ["sales"], "group_by": ["region"]}, cat_store))
    assert set(r.table["region"].astype(str)) == {"N", "S"}


def test_category_compare_periods(cat_store):
    r = ok(run_tool("compare_periods", {"time_column": "date", "time_grain": "quarter", "period_a": "2025Q2",
                                        "period_b": "2025Q3", "metric": {"column": "sales", "function": "sum"},
                                        "by": ["region"]}, cat_store))
    assert len(r.table) == 2
    assert r.table["change"].sum() == pytest.approx(r.data["total_change"])


# ---------------------------------------------------------------- Phase 4: data tools


def test_data_quality_report_tiny():
    df = pd.DataFrame({"a": [1.0, None, 3.0, 3.0], "b": ["x", "y", "z", "z"]})
    r = ok(run_tool("data_quality_report", {}, DataStore(df)))
    assert r.data["duplicate_rows"] == 1
    assert r.data["columns_with_missing"] == {"a": 1}
    assert r.data["missing_cells"] == 1


def test_data_quality_report_sample(sample_df):
    r = ok(run_tool("data_quality_report", {}, DataStore(sample_df)))
    assert r.data["duplicate_rows"] == 3
    assert r.data["columns_with_missing"]["discount"] == 63
    assert r.data["outlier_counts"]["units"] == 6


def test_column_values_search_and_numeric(sample_df, store):
    st = DataStore(sample_df)
    r = ok(run_tool("column_values", {"column": "product_category", "search": "elec"}, st))
    assert r.data["values"] == ["Electronics"]
    r = ok(run_tool("column_values", {"column": "region"}, store))
    assert r.data["values"] == ["N", "S"] and r.table["count"].tolist() == [3, 3]
    r = ok(run_tool("column_values", {"column": "sales"}, store))
    assert r.data["min"] == 50 and r.data["max"] == 400 and r.data["p50"] == 175


def test_derive_divide_by_zero_gives_nan():
    st = DataStore(pd.DataFrame({"a": [10, 20], "b": [2, 0]}))
    r = ok(run_tool("derive_column", {"new_column": "ratio", "operation": "divide", "columns": ["a", "b"]}, st))
    out = st.get(r.output_dataset)["ratio"]
    assert out.iloc[0] == 5 and np.isnan(out.iloc[1])
    assert any("divided by zero" in n for n in r.notes)


def test_derive_arithmetic_hand_values():
    st = DataStore(pd.DataFrame({"a": [10.0, 20.0], "b": [5.0, 25.0]}))
    get = lambda args: st.get(ok(run_tool("derive_column", args, st)).output_dataset)
    assert get({"new_column": "s", "operation": "add", "columns": ["a", "b"]})["s"].tolist() == [15, 45]
    assert get({"new_column": "m", "operation": "multiply", "column": "a", "value": 3})["m"].tolist() == [30, 60]
    assert get({"new_column": "p", "operation": "percent_of", "columns": ["a", "b"]})["p"].tolist() == [200, 80]
    assert get({"new_column": "d", "operation": "difference_pct", "columns": ["a", "b"]})["d"].tolist() == [100, -20]
    assert get({"new_column": "share", "operation": "percent_of", "column": "a"})["share"].round(4).tolist() == [33.3333, 66.6667]


def test_derive_date_part(store):
    r = ok(run_tool("derive_column", {"new_column": "q", "operation": "date_part", "column": "date",
                                      "date_part": "quarter"}, store))
    df = store.get(r.output_dataset)
    assert df.loc[df["date"] == "2025-08-15", "q"].item() == 3
    r = ok(run_tool("derive_column", {"new_column": "wd", "operation": "date_part", "column": "date",
                                      "date_part": "weekday"}, store))
    assert store.get(r.output_dataset)["wd"].iloc[0] == "Wednesday"  # 2025-01-15


def test_derive_bin_edges(store):
    r = ok(run_tool("derive_column", {"new_column": "band", "operation": "bin", "column": "sales",
                                      "bins": [0, 100, 300, 400]}, store))
    bands = store.get(r.output_dataset)["band"].tolist()
    # sales: 100, 200, 300, 400, 50, 150 — left-closed bins, the top edge goes in the last bin
    assert bands == ["[100, 300)", "[100, 300)", "[300, 400]", "[300, 400]", "[0, 100)", "[100, 300)"]


def test_derive_rejects_bad_input(store):
    assert "must be one of" in run_tool("derive_column", {"new_column": "x", "operation": "eval",
                                                             "columns": ["sales"]}, store).error
    assert "already exists" in run_tool("derive_column", {"new_column": "sales", "operation": "add",
                                                          "columns": ["sales", "units"]}, store).error
    assert "not numeric" in run_tool("derive_column", {"new_column": "x", "operation": "add",
                                                       "columns": ["region", "units"]}, store).error


# ---------------------------------------------------------------- Phase 4: statistical tools


def _series_store(values, start="2025-01-01", freq="MS"):
    dates = pd.date_range(start, periods=len(values), freq=freq)
    return DataStore(pd.DataFrame({"date": dates, "v": values}))


def test_trend_linear_hand_values():
    st = _series_store([10.0, 20.0, 30.0, 40.0])
    r = ok(run_tool("trend_analysis", {"time_column": "date", "metric": {"column": "v", "function": "sum"},
                                       "time_grain": "month"}, st))
    info = r.data["series"]["overall"]
    assert info["slope"] == pytest.approx(10) and info["r2"] == pytest.approx(1)
    assert info["direction"] == "increasing" and info["anomalies"] == []
    assert r.table["pct_vs_prev"].round(4).tolist()[1:] == [100.0, 50.0, 33.3333]
    assert info["peak"]["period"] == "2025-04" and info["trough"]["period"] == "2025-01"


def test_trend_flags_planted_spike():
    values = [10.0] * 12
    values[7] = 100.0
    st = _series_store(values)
    r = ok(run_tool("trend_analysis", {"time_column": "date", "metric": {"column": "v", "function": "sum"}}, st))
    anomalies = r.data["series"]["overall"]["anomalies"]
    assert [a["period"] for a in anomalies] == ["2025-08"] and anomalies[0]["position"] == "above"


def test_trend_incomplete_last_period():
    st = DataStore(pd.DataFrame({"date": pd.to_datetime(["2025-01-10", "2025-02-10", "2025-03-05"]),
                                 "v": [1.0, 2.0, 3.0]}))
    r = ok(run_tool("trend_analysis", {"time_column": "date", "metric": {"column": "v", "function": "sum"}}, st))
    assert r.data["incomplete_last_period"] == "2025-03"
    assert any("incomplete" in n for n in r.notes)


def test_trend_sample_q3_below_trend(sample_df):
    st = DataStore(sample_df)
    r = ok(run_tool("trend_analysis", {"time_column": "order_date", "metric": {"column": "revenue", "function": "sum"},
                                       "time_grain": "month"}, st))
    below = set(r.data["series"]["overall"]["below_trend_periods"])
    assert {"2025-07", "2025-08", "2025-09"} <= below


def test_compare_groups_significance():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"g": ["a"] * 50 + ["b"] * 50,
                       "v": np.concatenate([rng.normal(10, 1, 50), rng.normal(20, 1, 50)])})
    r = ok(run_tool("compare_groups", {"metric_column": "v", "group_column": "g"}, DataStore(df)))
    assert r.data["test"] == "Welch t-test" and r.data["significant_at_5pct"] == "yes"
    assert r.data["effect_size_label"] == "large"
    same = pd.DataFrame({"g": ["a"] * 4 + ["b"] * 4, "v": [1.0, 2.0, 3.0, 4.0] * 2})
    r = ok(run_tool("compare_groups", {"metric_column": "v", "group_column": "g"}, DataStore(same)))
    assert r.data["significant_at_5pct"] == "no" and r.data["p_value"] == pytest.approx(1.0)


def test_compare_groups_anova_and_chi_square(store):
    df = pd.DataFrame({"g": list("aaabbbccc"), "v": [1.0, 2, 3, 1, 2, 3, 1, 2, 3], "c": list("xyxyxyxyx")})
    r = ok(run_tool("compare_groups", {"metric_column": "v", "group_column": "g"}, DataStore(df)))
    assert r.data["test"] == "one-way ANOVA" and r.data["effect_size_eta_squared"] == pytest.approx(0)
    r = ok(run_tool("compare_groups", {"metric_column": "c", "group_column": "g"}, DataStore(df)))
    assert r.data["test"] == "chi-square"
    assert "not found" in run_tool("compare_groups", {"metric_column": "sales", "group_column": "region",
                                                      "groups": ["N", "Mars"]}, store).error


# ---------------------------------------------------------------- Phase 4: control tools / registry


def test_fifteen_tools_with_short_descriptions():
    decls = tool_declarations()
    assert len(decls) == 15
    for d in decls:
        assert len(d["description"]) <= 300, d["name"]
    total = len(json.dumps([{"type": "function", "function": d} for d in decls]))
    print(f"tool schemas: {total} chars ≈ {total // 4} tokens")
    assert total / 4 <= 3500


def test_finish_analysis_is_not_runnable(store):
    r = run_tool("finish_analysis", {"status": "done"}, store)
    assert not r.ok and "agent loop" in r.error


def test_get_result_needs_session(store):
    assert not run_tool("get_result", {"result_id": "r1"}, store).ok


def test_filter_accepts_list_in_value_and_single_values(store):
    # what free models actually send for a date range
    r = ok(run_tool("filter_rows", {"conditions": [{"column": "date", "operator": "between",
                                                    "value": ["2025-04-01", "2025-06-30"]}]}, store))
    assert r.data["rows_out"] == 2
    r = ok(run_tool("filter_rows", {"conditions": [{"column": "date", "operator": "between",
                                                    "value": "2025-04-01, 2025-06-30"}]}, store))
    assert r.data["rows_out"] == 2
    r = ok(run_tool("filter_rows", {"conditions": [{"column": "region", "operator": "==", "values": ["N"]}]}, store))
    assert r.data["rows_out"] == 3
    r = ok(run_tool("filter_rows", {"conditions": [{"column": "region", "operator": "in", "value": ["N", "S"]}]}, store))
    assert r.data["rows_out"] == 6
    bad = run_tool("filter_rows", {"conditions": [{"column": "date", "operator": "between", "value": ["2025-04-01"]}]},
                   store)
    assert not bad.ok and '"values": [low, high]' in bad.error
