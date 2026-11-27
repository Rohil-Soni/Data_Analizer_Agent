"""create_chart: one test per chart type, downsampling, caps and invalid combinations."""

import numpy as np
import pandas as pd
import pytest

from analyser.datastore import DataStore
from analyser.tools import run_tool


@pytest.fixture
def store():
    rng = np.random.default_rng(1)
    n = 200
    df = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=n, freq="D"),
            "cat": rng.choice(list("ABCD"), n),
            "seg": rng.choice(["x", "y"], n),
            "a": rng.normal(10, 2, n),
            "b": rng.normal(5, 1, n),
        }
    )
    return DataStore(df)


def chart(store, **args):
    r = run_tool("create_chart", args, store)
    assert r.ok, r.error
    return r


def test_bar_aggregates_duplicates(store):
    r = chart(store, chart_type="bar", x="cat", y="a")
    assert r.figure.data[0].type == "bar"
    assert r.data["n_points"] == 4 and sum(len(t.x) for t in r.figure.data) == 4
    assert r.table["sum_a"].sum() == pytest.approx(store.get()["a"].sum())


def test_bar_top_n_with_other():
    df = pd.DataFrame({"k": [f"k{i:02d}" for i in range(40)], "v": np.arange(40, dtype=float)})
    r = chart(DataStore(df), chart_type="bar", x="k", y="v")
    labels = list(r.figure.data[0].x)
    assert len(labels) == 31 and "Other" in labels
    assert r.table["v"].sum() == pytest.approx(df["v"].sum())


def test_line_on_dates(store):
    r = chart(store, chart_type="line", x="date", y="a")
    assert r.figure.data[0].type == "scatter" and r.data["n_points"] == 200


def test_line_on_period_labels():
    df = pd.DataFrame({"order_date_month": ["2025-02", "2025-01", "2025-03"], "v": [2.0, 1.0, 3.0]})
    r = chart(DataStore(df), chart_type="line", x="order_date_month", y="v")
    assert list(r.figure.data[0].x) == ["2025-01", "2025-02", "2025-03"]


def test_scatter_downsamples():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=20_000), "y": rng.normal(size=20_000)})
    r = chart(DataStore(df), chart_type="scatter", x="x", y="y")
    assert r.figure.data[0].type in ("scatter", "scattergl") and len(r.figure.data[0].x) == 5000
    assert any("5,000" in n for n in r.notes)


def test_histogram_bins_with_numpy(store):
    r = chart(store, chart_type="histogram", x="a", top_n=10)
    assert r.figure.data[0].type == "bar" and len(r.figure.data[0].x) == 10
    assert r.table["count"].sum() == 200


def test_box_precomputed(store):
    r = chart(store, chart_type="box", x="cat", y="a")
    assert r.figure.data[0].type == "box" and r.data["n_points"] == 4


def test_heatmap_two_categoricals(store):
    r = chart(store, chart_type="heatmap", x="cat", y="seg", color="a")
    assert r.figure.data[0].type == "heatmap"
    assert np.asarray(r.figure.data[0].z).shape == (2, 4)


def test_heatmap_from_correlation_result(store):
    corr = run_tool("correlation", {"columns": ["a", "b"]}, store)
    r = chart(store, chart_type="heatmap", dataset=corr.output_dataset, x="column_a", y="column_b")
    assert np.asarray(r.figure.data[0].z).shape == (2, 2)


@pytest.mark.parametrize(
    "args, message",
    [
        ({"chart_type": "line", "x": "cat", "y": "a"}, "ordered x axis"),
        ({"chart_type": "scatter", "x": "cat", "y": "a"}, "not numeric"),
        ({"chart_type": "heatmap", "x": "cat", "y": "seg"}, "heatmap needs"),
        ({"chart_type": "pie", "x": "cat"}, "must be one of"),
        ({"chart_type": "bar", "x": "nope"}, "not found"),
    ],
)
def test_invalid_combinations(store, args, message):
    r = run_tool("create_chart", args, store)
    assert not r.ok and message in r.error


def test_bar_orders_changes_by_size():
    df = pd.DataFrame({"cat": ["Toys", "Electronics", "Furniture"], "change": [-850.0, -94418.0, 9434.0]})
    r = chart(DataStore(df), chart_type="bar", x="cat", y="change")
    assert list(r.figure.layout.xaxis.categoryarray) == ["Electronics", "Furniture", "Toys"]
    assert "first Electronics" in r.summary
