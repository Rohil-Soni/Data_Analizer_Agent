"""Tool registry: JSON-schema declarations (what the LLM sees) + safe dispatch (what runs).

Schemas use a small JSON-schema subset (type, description, enum, items, properties,
required) that every OpenAI-compatible provider behind freellmapi accepts.

15 tools: 13 analysis/data tools + 2 control tools (get_result, finish_analysis).
Keep it at ~15: more than ~20 tools degrades tool choice for mid-size free models.
"""

from __future__ import annotations

import logging
import traceback
from typing import Any

from analyser.datastore import DataStore
from analyser.tools import analysis as A
from analyser.tools import charts as C
from analyser.tools import data as D
from analyser.tools.base import Tool, ToolError, ToolResult

log = logging.getLogger(__name__)

_DATASET = {
    "type": "string",
    "description": "Name of the dataset to use: 'df' is the uploaded data; tools that create tables return new names like 'df_1'. Default 'df'.",
}
_COLUMNS = {"type": "array", "items": {"type": "string"}}
_METRIC = {
    "type": "object",
    "properties": {
        "column": {"type": "string", "description": "Column to aggregate. For function 'count' use '*' to count rows."},
        "function": {"type": "string", "enum": list(A.AGG_FUNCS)},
    },
    "required": ["function"],
}


def _list_datasets(store: DataStore) -> ToolResult:
    items = store.summary()
    text = "; ".join(f"{d['name']} ({d['rows']:,} rows): {d['description']}" for d in items)
    return ToolResult("list_datasets", True, f"Available datasets: {text}", data={"datasets": items})


def _get_result(store: DataStore, result_id: str, offset: int = 0, max_rows: int = 25, context=None) -> ToolResult:
    """Re-fetch an earlier result (e.g. one whose details were compacted out of the conversation)."""
    results = getattr(context, "results", None)
    if results is None:
        raise ToolError("get_result needs a session.")
    rid = str(result_id).strip()
    if rid not in results:
        known = ", ".join(results) or "none yet"
        raise ToolError(f"Unknown result_id '{rid}'. Known: {known}.")
    original = results[rid]
    offset, max_rows = max(0, int(offset)), max(1, min(int(max_rows), 100))
    notes = [f"Re-fetched {rid} ({original.tool})."]
    table = original.table
    if table is not None:
        table = table.iloc[offset : offset + max_rows]
        notes.append(f"Table rows {offset + 1}-{offset + len(table)} of {len(original.table)}.")
    return ToolResult(
        "get_result",
        original.ok,
        summary=original.summary,
        table=table,
        data=dict(original.data),
        output_dataset=original.output_dataset,
        error=original.error,
        notes=notes + list(original.notes),
        result_id=rid,
    )


def _finish_analysis(store: DataStore, **_: Any) -> ToolResult:
    raise ToolError("finish_analysis is handled by the agent loop, not run as a tool.")


_METRIC_DESC = {**_METRIC, "description": "e.g. {\"column\": \"revenue\", \"function\": \"sum\"}"}


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            "describe_statistics",
            "Summary statistics (count, missing, mean, std, min, quartiles, max, sum) for numeric columns, optionally per group.",
            {
                "type": "object",
                "properties": {
                    "dataset": _DATASET,
                    "columns": {**_COLUMNS, "description": "Numeric columns. Omit for all numeric columns."},
                    "group_by": {**_COLUMNS, "description": "Optional columns to group by."},
                },
            },
            A.describe_statistics,
        ),
        Tool(
            "filter_rows",
            "Select rows by conditions, and/or sort and limit them (e.g. top 10 orders by revenue). "
            "Saves the result as a new dataset for later tools. Text matching ignores case. "
            "Dates use YYYY-MM-DD; 'between' includes both ends.",
            {
                "type": "object",
                "properties": {
                    "dataset": _DATASET,
                    "conditions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "column": {"type": "string"},
                                "operator": {"type": "string", "enum": list(A.FILTER_OPS)},
                                "value": {"type": "string", "description": "Single value for ==, !=, >, >=, <, <=, contains."},
                                "values": {**_COLUMNS, "description": "List for in / not_in, or [low, high] for between."},
                            },
                            "required": ["column", "operator"],
                        },
                    },
                    "logic": {"type": "string", "enum": ["and", "or"], "description": "How to combine conditions. Default 'and'."},
                    "sort_by": {"type": "string"},
                    "ascending": {"type": "boolean", "description": "Default false (largest first)."},
                    "limit": {"type": "integer", "description": "Keep only the first N rows."},
                    "columns": {**_COLUMNS, "description": "Keep only these columns."},
                },
            },
            A.filter_rows,
        ),
        Tool(
            "aggregate",
            "Group and aggregate (sum, mean, median, min, max, count, nunique, std). Can group by a time period "
            "(time_column + time_grain, e.g. quarter → labels like '2025Q3'). Saves the result as a new dataset.",
            {
                "type": "object",
                "properties": {
                    "dataset": _DATASET,
                    "metrics": {"type": "array", "items": _METRIC, "description": "One or more metrics."},
                    "group_by": {**_COLUMNS, "description": "Columns to group by. Omit for overall totals."},
                    "time_column": {"type": "string", "description": "Date column to bucket into periods."},
                    "time_grain": {"type": "string", "enum": list(A.TIME_GRAINS)},
                    "sort_by": {"type": "string", "description": "Output column to sort by, e.g. 'sum_revenue'."},
                    "ascending": {"type": "boolean"},
                    "top_n": {"type": "integer"},
                    "percent_of_total": {"type": "boolean", "description": "Add pct_of_total for the first sum/count metric."},
                },
                "required": ["metrics"],
            },
            A.aggregate,
        ),
        Tool(
            "compare_periods",
            "Compare a metric between two time periods and (optionally) break the change down by one or more "
            "columns to find what drove it. Returns each group's change, % change and share of the total change. "
            "Use this for 'why did X go up/down' questions.",
            {
                "type": "object",
                "properties": {
                    "dataset": _DATASET,
                    "time_column": {"type": "string"},
                    "time_grain": {"type": "string", "enum": list(A.TIME_GRAINS)},
                    "period_a": {"type": "string", "description": "Earlier period, e.g. '2025Q2', '2025-06', '2025'."},
                    "period_b": {"type": "string", "description": "Later period."},
                    "metric": _METRIC,
                    "by": {**_COLUMNS, "description": "Columns to break the change down by."},
                    "top_n": {"type": "integer"},
                },
                "required": ["time_column", "time_grain", "period_a", "period_b", "metric"],
            },
            A.compare_periods,
        ),
        Tool(
            "correlation",
            "Pearson or Spearman correlation between numeric columns, with p-values. "
            "With 'target', correlates every other column against it.",
            {
                "type": "object",
                "properties": {
                    "dataset": _DATASET,
                    "columns": {**_COLUMNS, "description": "Numeric columns. Omit for all."},
                    "method": {"type": "string", "enum": ["pearson", "spearman"]},
                    "target": {"type": "string"},
                },
            },
            A.correlation,
        ),
        Tool(
            "detect_outliers",
            "Find outliers in a numeric column with the IQR rule (default k=1.5) or z-score (default 3). "
            "log_scale 'auto' uses a log scale for positive, right-skewed columns. Saves outlier rows as a dataset.",
            {
                "type": "object",
                "properties": {
                    "dataset": _DATASET,
                    "column": {"type": "string"},
                    "method": {"type": "string", "enum": ["iqr", "zscore"]},
                    "threshold": {"type": "number"},
                    "log_scale": {"type": "string", "enum": ["auto", "yes", "no"]},
                },
                "required": ["column"],
            },
            A.detect_outliers,
        ),
        Tool(
            "list_datasets",
            "List the datasets available in this session (the upload plus tables created by earlier tools).",
            {"type": "object", "properties": {}},
            _list_datasets,
        ),
        Tool(
            "data_quality_report",
            "Irregularities in the data itself: quality issues, missing values per column, exact duplicate rows "
            "and extreme-outlier counts. Use for overview and 'anything unusual / data problems' questions.",
            {"type": "object", "properties": {"dataset": _DATASET}},
            D.data_quality_report,
            needs_context=True,
        ),
        Tool(
            "column_values",
            "Look up the real values of a column before filtering: distinct values with counts for text "
            "(optionally only those containing 'search'), or min/max/quantiles for numbers and dates.",
            {
                "type": "object",
                "properties": {
                    "column": {"type": "string"},
                    "dataset": _DATASET,
                    "search": {"type": "string", "description": "Case-insensitive substring to look for."},
                    "limit": {"type": "integer", "description": "Max values to return. Default 30."},
                },
                "required": ["column"],
            },
            D.column_values,
        ),
        Tool(
            "derive_column",
            "Add a computed column (no code): add/subtract/multiply/divide/percent_of/difference_pct of "
            "columns=[a, b] (or one column and 'value'), date_part of a date column, or bin a number with "
            "'bins' edges. Saves a new dataset.",
            {
                "type": "object",
                "properties": {
                    "new_column": {"type": "string"},
                    "operation": {"type": "string", "enum": list(D.DERIVE_OPERATIONS)},
                    "dataset": _DATASET,
                    "columns": {**_COLUMNS, "description": "Input columns [a, b]; difference_pct = 100*(a-b)/|b|."},
                    "column": {"type": "string", "description": "Single input column (date_part, bin, or with value)."},
                    "value": {"type": "number", "description": "Constant used instead of a second column."},
                    "date_part": {"type": "string", "enum": list(D.DATE_PARTS)},
                    "bins": {"type": "array", "items": {"type": "number"},
                             "description": "Bin edges, e.g. [0, 10, 50, 100], or [N] for N equal bins."},
                },
                "required": ["new_column", "operation"],
            },
            D.derive_column,
        ),
        Tool(
            "trend_analysis",
            "Trend of a metric over time: value per period, % vs previous, rolling mean, linear trend "
            "(slope, R², p-value, direction), peak/trough and anomalous periods. Optional 'by' (top 5 groups).",
            {
                "type": "object",
                "properties": {
                    "time_column": {"type": "string"},
                    "metric": _METRIC_DESC,
                    "time_grain": {"type": "string", "enum": list(A.TIME_GRAINS), "description": "Default month."},
                    "dataset": _DATASET,
                    "by": {"type": "string", "description": "Optional column to split the trend by."},
                    "window": {"type": "integer", "description": "Rolling-mean window in periods. Default 3."},
                },
                "required": ["time_column", "metric"],
            },
            A.trend_analysis,
        ),
        Tool(
            "compare_groups",
            "Test whether groups really differ: per-group n/mean/median; 2 groups Welch t-test + Mann-Whitney; "
            "more groups ANOVA + Kruskal-Wallis; text metric chi-square. Gives effect size and 'significant at 5%'.",
            {
                "type": "object",
                "properties": {
                    "metric_column": {"type": "string"},
                    "group_column": {"type": "string"},
                    "dataset": _DATASET,
                    "groups": {**_COLUMNS, "description": "Optional subset of group values to compare."},
                },
                "required": ["metric_column", "group_column"],
            },
            A.compare_groups,
        ),
        Tool(
            "create_chart",
            "Make a chart from any dataset (best: a saved result like 'df_3'). bar/line/scatter/histogram/box/"
            "heatmap. agg combines rows sharing an x value. Heatmap: x, y categorical + numeric 'color'.",
            {
                "type": "object",
                "properties": {
                    "chart_type": {"type": "string", "enum": list(C.CHART_TYPES)},
                    "x": {"type": "string"},
                    "dataset": _DATASET,
                    "y": {"type": "string"},
                    "color": {"type": "string", "description": "Column for colour/series (heatmap: the value)."},
                    "agg": {"type": "string", "enum": list(C.CHART_AGGS)},
                    "title": {"type": "string"},
                    "top_n": {"type": "integer", "description": "Max categories (bar) or bins (histogram)."},
                    "sort": {"type": "string", "enum": ["desc", "asc", "none"]},
                },
                "required": ["chart_type", "x"],
            },
            C.create_chart,
        ),
        Tool(
            "get_result",
            "Re-fetch an earlier result by result_id (e.g. 'r2') when its details were compacted out of the "
            "conversation, or to page through more table rows with offset.",
            {
                "type": "object",
                "properties": {
                    "result_id": {"type": "string"},
                    "offset": {"type": "integer", "description": "First table row to return. Default 0."},
                    "max_rows": {"type": "integer", "description": "Default 25."},
                },
                "required": ["result_id"],
            },
            _get_result,
            needs_context=True,
            control=True,
        ),
        Tool(
            "finish_analysis",
            "Call when the evidence is enough (status 'done', with the result_ids that support the answer), when "
            "the data cannot answer ('insufficient_data', say what is missing in notes), or if 'out_of_scope'.",
            {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["done", "insufficient_data", "out_of_scope"]},
                    "result_ids": {**_COLUMNS, "description": "Result ids supporting the answer, e.g. ['r1', 'r3']."},
                    "notes": {"type": "string"},
                },
                "required": ["status"],
            },
            _finish_analysis,
            control=True,
        ),
    ]
}

CONTROL_TOOLS = {name for name, t in TOOLS.items() if t.control}


def tool_declarations() -> list[dict[str, Any]]:
    """Name/description/parameters for every tool (wrapped for OpenAI by llm.protocol.tools_for_openai)."""
    return [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in TOOLS.values()]


def run_tool(name: str, args: dict[str, Any] | None, store: DataStore, context: Any = None) -> ToolResult:
    """Validate arguments against the schema and run the tool. Never raises.

    `context` (normally the Session) is passed only to tools that declare `needs_context`.
    """
    args = {k: v for k, v in dict(args or {}).items() if v is not None}
    tool = TOOLS.get(name)
    if tool is None:
        return ToolResult(name, False, error=f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}.", args=args)
    problems, args, ignored = _validate(tool.parameters, args)
    if problems:
        return ToolResult(name, False, error=" ".join(problems), args=args)
    try:
        result = tool.func(store, **args, context=context) if tool.needs_context else tool.func(store, **args)
    except ToolError as exc:
        return ToolResult(name, False, error=str(exc), args=args)
    except Exception as exc:  # a bug in a tool must not crash the agent loop
        log.error("Tool %s crashed: %s", name, traceback.format_exc())
        return ToolResult(name, False, error=f"Internal error in {name}: {type(exc).__name__}: {exc}", args=args)
    result.args = args
    if ignored:
        result.notes.append(f"Ignored unknown argument(s): {', '.join(ignored)}.")
    return result


def _validate(schema: dict, args: dict) -> tuple[list[str], dict, list[str]]:
    props = schema.get("properties", {})
    problems = [f"Missing required argument '{r}'." for r in schema.get("required", []) if r not in args]
    ignored = [k for k in args if k not in props]
    clean = {k: v for k, v in args.items() if k in props}
    for key, value in list(clean.items()):
        spec = props[key]
        typ = spec.get("type")
        if typ == "array" and isinstance(value, str):
            clean[key] = value = [value]  # tolerate a single string for a list
        if typ == "integer":
            try:
                clean[key] = value = int(value)
            except (TypeError, ValueError):
                problems.append(f"Argument '{key}' must be an integer.")
                continue
        if typ == "number":
            try:
                clean[key] = value = float(value)
            except (TypeError, ValueError):
                problems.append(f"Argument '{key}' must be a number.")
                continue
        if typ == "boolean" and not isinstance(value, bool):
            clean[key] = str(value).lower() in ("true", "1", "yes")
        if "enum" in spec and value not in spec["enum"]:
            problems.append(f"Argument '{key}' must be one of: {', '.join(map(str, spec['enum']))}.")
    return problems, clean, ignored
