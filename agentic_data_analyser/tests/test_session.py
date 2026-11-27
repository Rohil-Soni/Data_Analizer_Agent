"""Session: result ids, caching, workspace persistence."""

import json

import pandas as pd
import pytest

from analyser.session import Session
from analyser.tools import TOOLS


@pytest.fixture
def tiny():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-15", "2025-04-05", "2025-07-01", "2025-08-15"]),
            "region": ["N", "S", "N", "S"],
            "sales": [100.0, 200.0, 300.0, 400.0],
        }
    )


@pytest.fixture
def session(tiny, tmp_path):
    return Session(tiny, "tiny.csv", workspace=tmp_path)


AGG = {"metrics": [{"column": "sales", "function": "sum"}], "group_by": ["region"]}


def test_result_ids_are_sequential_and_in_payload(session):
    r1 = session.run_tool("aggregate", AGG)
    r2 = session.run_tool("describe_statistics", {})
    assert (r1.result_id, r2.result_id) == ("r1", "r2")
    assert r1.to_llm()["result_id"] == "r1"
    assert set(session.results) == {"r1", "r2"}


def test_repeated_call_is_a_cache_hit(session, monkeypatch):
    first = session.run_tool("aggregate", AGG)
    calls = []
    original = TOOLS["aggregate"].func
    monkeypatch.setattr(TOOLS["aggregate"], "func", lambda *a, **k: calls.append(1) or original(*a, **k))
    again = session.run_tool("aggregate", {"group_by": ["region"], "metrics": [{"function": "sum", "column": "sales"}]})
    assert again.result_id == first.result_id and not calls
    assert any("reused" in n for n in again.notes)
    assert len(session.results) == 1


def test_failed_calls_get_ids_but_are_not_cached(session):
    bad = session.run_tool("aggregate", {"metrics": [{"column": "nope", "function": "sum"}]})
    assert not bad.ok and bad.result_id == "r1"
    assert session.run_tool("aggregate", {"metrics": [{"column": "nope", "function": "sum"}]}).result_id == "r2"


def test_workspace_files(session, tmp_path):
    session.run_tool("aggregate", AGG)
    session.run_tool("create_chart", {"dataset": "df_1", "chart_type": "bar", "x": "region", "y": "sum_sales"})
    d = tmp_path / session.session_id
    info = json.loads((d / "session.json").read_text())
    assert info["source_name"] == "tiny.csv" and "llm_api_key" not in json.dumps(info)
    assert (d / "datasets" / "df.parquet").is_file() and (d / "datasets" / "df_1.parquet").is_file()
    payload = json.loads((d / "results" / "r1.json").read_text())
    assert payload["tool"] == "aggregate" and payload["payload"]["result_id"] == "r1"
    assert (d / "results" / "r1.parquet").is_file()
    assert (d / "figures" / "r2.json").is_file()


def test_get_result_through_session(session):
    session.run_tool("aggregate", AGG)
    r = session.run_tool("get_result", {"result_id": "r1", "offset": 1, "max_rows": 1})
    assert r.ok and r.result_id == "r1" and len(r.table) == 1
    assert len(session.results) == 1  # control tools do not create results
    assert not session.run_tool("get_result", {"result_id": "r9"}).ok


def test_persist_failure_never_breaks(tiny, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")  # workspace path is a file: every write fails
    s = Session(tiny, "t", workspace=blocker)
    assert s.run_tool("aggregate", AGG).ok


def test_fingerprint_changes_with_shape(session):
    a = session.store.fingerprint("df")
    name = session.store.add(session.df.head(2), "head")
    assert session.store.fingerprint(name) != a


def test_from_load_result(tmp_path):
    from analyser.ingestion import load_file

    lr = load_file(b"a,b\n1,2\n3,4\n", "t.csv")
    s = Session.from_load_result(lr, workspace=tmp_path)
    assert s.source_name == "t.csv" and s.profile.n_rows == 2
