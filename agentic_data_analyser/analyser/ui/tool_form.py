"""Tools tab: a form generated from each tool's JSON schema, so any tool can be run by hand."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from analyser.tools.analysis import AGG_FUNCS, FILTER_OPS
from analyser.tools.registry import TOOLS

COLUMN_PARAMS = {"column", "x", "y", "color", "time_column", "sort_by", "target", "metric_column", "group_column", "by"}
COLUMN_LIST_PARAMS = {"columns", "group_by", "by"}
HIDDEN_TOOLS = {"finish_analysis"}
MAX_ROWS_IN_FORM = 3


def runnable_tools() -> list[str]:
    return [name for name in TOOLS if name not in HIDDEN_TOOLS]


def tool_form(tool_name: str, session: Any) -> dict[str, Any]:
    """Render inputs for every parameter; returns the arguments (blank inputs omitted)."""
    tool = TOOLS[tool_name]
    props: dict[str, Any] = tool.parameters.get("properties", {})
    required = set(tool.parameters.get("required", []))
    key = f"tool_{tool_name}"
    args: dict[str, Any] = {}

    dataset = "df"
    if "dataset" in props:
        names = session.store.names()
        dataset = st.selectbox("dataset", names, key=f"{key}_dataset", help=props["dataset"].get("description"))
        args["dataset"] = dataset
    columns = [str(c) for c in session.store.get(dataset).columns]

    for name, spec in props.items():
        if name == "dataset":
            continue
        label = name + (" *" if name in required else "")
        help_text = spec.get("description")
        k = f"{key}_{name}"
        typ = spec.get("type")
        value: Any = None
        if name in ("metrics", "metric"):
            value = _metric_builder(name, columns, k, multiple=name == "metrics")
        elif name == "conditions":
            value = _conditions_builder(columns, k)
        elif name == "result_id":
            ids = list(session.results)
            value = st.selectbox(label, [""] + ids, key=k, help=help_text) or None
        elif typ == "array" and name in COLUMN_LIST_PARAMS:
            value = st.multiselect(label, columns, key=k, help=help_text) or None
        elif typ == "string" and name in COLUMN_PARAMS:
            value = st.selectbox(label, [""] + columns, key=k, help=help_text) or None
        elif "enum" in spec:
            options = list(spec["enum"]) if name in required else [""] + list(spec["enum"])
            value = st.selectbox(label, options, key=k, help=help_text) or None
        elif typ == "boolean":
            choice = st.selectbox(label, ["", "true", "false"], key=k, help=help_text)
            value = None if not choice else choice == "true"
        elif typ in ("integer", "number"):
            raw = st.text_input(label, key=k, help=help_text).strip()
            value = raw or None  # run_tool coerces and reports bad numbers
        elif typ == "array":
            raw = st.text_input(label + " (comma-separated)", key=k, help=help_text).strip()
            value = [v.strip() for v in raw.split(",") if v.strip()] or None
        else:
            value = st.text_input(label, key=k, help=help_text).strip() or None
        if value is not None:
            args[name] = value
    return args


def _metric_builder(name: str, columns: list[str], key: str, multiple: bool) -> Any:
    rows = MAX_ROWS_IN_FORM if multiple else 1
    out = []
    st.caption(f"{name}: column + function" + (" (up to 3)" if multiple else ""))
    for i in range(rows):
        c1, c2 = st.columns([2, 1])
        col = c1.selectbox(f"{name} column {i + 1}", ["", "*"] + columns, key=f"{key}_col_{i}")
        fn = c2.selectbox(f"{name} function {i + 1}", list(AGG_FUNCS), key=f"{key}_fn_{i}")
        if col:
            out.append({"column": col, "function": fn})
    if not out:
        return None
    return out if multiple else out[0]


def _conditions_builder(columns: list[str], key: str) -> list[dict[str, Any]] | None:
    st.caption("conditions: column, operator, value (lists comma-separated for in / not_in / between)")
    out = []
    for i in range(MAX_ROWS_IN_FORM):
        c1, c2, c3 = st.columns([2, 1, 2])
        col = c1.selectbox(f"condition column {i + 1}", [""] + columns, key=f"{key}_ccol_{i}")
        op = c2.selectbox(f"operator {i + 1}", list(FILTER_OPS), key=f"{key}_cop_{i}")
        val = c3.text_input(f"value {i + 1}", key=f"{key}_cval_{i}").strip()
        if not col:
            continue
        cond: dict[str, Any] = {"column": col, "operator": op}
        if op in ("in", "not_in", "between"):
            cond["values"] = [v.strip() for v in val.split(",") if v.strip()]
        elif op not in ("is_null", "not_null"):
            cond["value"] = val
        out.append(cond)
    return out or None


def show_result(result: Any, key: str) -> None:
    from analyser.llm.protocol import compact_tool_message

    if result.ok:
        st.success(f"{result.result_id or ''} · {result.summary}")
    else:
        st.error(result.error)
    if result.figure is not None:
        st.plotly_chart(result.figure, key=f"{key}_fig")
    if result.table is not None:
        st.dataframe(result.table, width="stretch", hide_index=True, key=f"{key}_table")
    for note in result.notes:
        st.caption(f"ℹ️ {note}")
    with st.expander("Exact JSON the LLM would receive"):
        st.code(json.dumps(json.loads(compact_tool_message(result)), indent=2, ensure_ascii=False), language="json")
