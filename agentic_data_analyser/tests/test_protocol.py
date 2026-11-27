"""Payload rules: card size, compact messages, compaction, text tool calls, canonical args."""

import json

import numpy as np
import pandas as pd
import pytest

from analyser.llm.protocol import (
    build_dataset_card,
    canonical_args,
    compact_history,
    compact_tool_message,
    estimate_tokens,
    parse_text_tool_calls,
    round_sig,
    sample_rows_csv,
    tools_for_openai,
)
from analyser.session import Session
from analyser.tools import tool_declarations


def test_card_bounded_on_wide_table(tmp_path):
    df = pd.DataFrame(np.arange(1500).reshape(3, 500), columns=[f"column_number_{i}" for i in range(500)])
    s = Session(df, "wide.csv", workspace=tmp_path)
    card = build_dataset_card(s)
    assert len(card) <= 6000
    assert build_dataset_card(s) is card  # cached


def test_sample_rows_csv_truncates_cells():
    df = pd.DataFrame({"id": ["A1", "A2"], "text": ["x" * 100, "short"], "d": pd.to_datetime(["2025-01-01", None])})
    out = sample_rows_csv(df, n=5, max_cell=40)
    lines = out.splitlines()
    assert lines[0] == "id,text,d" and len(lines) == 3
    assert "x" * 39 + "…" in lines[1] and lines[1].endswith("2025-01-01") and lines[2].endswith(",")


def test_compact_tool_message_valid_json_capped(sample_df, tmp_path):
    s = Session(sample_df, "sales", workspace=tmp_path)
    r = s.run_tool("filter_rows", {"sort_by": "revenue", "limit": 100})
    payload = json.loads(compact_tool_message(r))
    assert payload["result_id"] == "r1" and payload["tool"] == "filter_rows"
    assert len(payload["table"]["rows"]) == 15
    bad = s.run_tool("aggregate", {"metrics": [{"column": "nope", "function": "sum"}]})
    err = json.loads(compact_tool_message(bad))
    assert err["ok"] is False and err["hint"] and err["result_id"] == "r2"


def test_round_sig():
    assert round_sig(0.123456789) == 0.123457
    assert round_sig(469167.6234) == 469168
    assert round_sig(-88275.51) == -88275.5


def _conversation(n_tools=5, size=2000):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    for i in range(1, n_tools + 1):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}"}]})
        body = {"result_id": f"r{i}", "tool": "aggregate", "ok": True, "summary": f"sum {i}",
                "output_dataset": f"df_{i}", "table": {"rows": ["x" * size]}}
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": json.dumps(body)})
    return msgs


def test_compaction_keeps_last_two_and_marks_older():
    msgs = _conversation()
    out, n = compact_history(msgs, budget=1200)
    tools = [json.loads(m["content"]) for m in out if m["role"] == "tool"]
    assert n == 3
    assert all(t.get("compacted") for t in tools[:3])
    assert not any(t.get("compacted") for t in tools[3:])
    assert tools[0]["result_id"] == "r1" and tools[0]["summary"] == "sum 1" and tools[0]["output_dataset"] == "df_1"
    assert estimate_tokens(out) < estimate_tokens(msgs)
    assert json.loads(msgs[2 + 1]["content"]).get("compacted") is None  # input not mutated


def test_no_compaction_under_budget():
    msgs = _conversation(2, 10)
    out, n = compact_history(msgs, budget=10_000)
    assert n == 0 and out == msgs


def test_text_tool_call_parser():
    calls = parse_text_tool_calls('I will call:\n```json\n{"name": "aggregate", "arguments": {"metrics": []}}\n```')
    assert [c.name for c in calls] == ["aggregate"] and calls[0].arguments == {"metrics": []}
    calls = parse_text_tool_calls('{"name": "column_values", "arguments": "{\\"column\\": \\"region\\"}"}')
    assert calls[0].arguments == {"column": "region"}
    assert parse_text_tool_calls("Revenue fell because of Electronics.") == []
    assert parse_text_tool_calls('```json\n{"headline": "x"}\n```') == []
    assert parse_text_tool_calls("```json\nnot json\n```") == []


def test_canonical_args_order_independent():
    a = {"metrics": [{"column": "x", "function": "sum"}], "group_by": ["r"]}
    b = {"group_by": ["r"], "metrics": [{"function": "sum", "column": "x"}]}
    assert canonical_args(a) == canonical_args(b)
    assert canonical_args(a) != canonical_args({**a, "top_n": 3})


def test_tools_for_openai_shape():
    tools = tools_for_openai(tool_declarations())
    assert len(tools) == 15 and all(t["type"] == "function" and t["function"]["parameters"] for t in tools)
