"""Data tools: data-quality report, real-value lookup and safe computed columns (no eval)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analyser.datastore import DataStore
from analyser.profiling import NUMERIC, profile_dataframe
from analyser.tools.base import (
    UI_MAX_ROWS,
    ToolError,
    ToolResult,
    get_frame,
    require_numeric,
    resolve_column,
    resolve_columns,
)

DERIVE_OPERATIONS = ("add", "subtract", "multiply", "divide", "percent_of", "difference_pct", "date_part", "bin")
DATE_PARTS = ("year", "quarter", "month", "week", "weekday", "hour")
_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ================================================================ data quality


def data_quality_report(store: DataStore, dataset: str = "df", context: Any = None) -> ToolResult:
    """Irregularities in the data itself: issues, missing values, duplicates, outlier counts."""
    df = get_frame(store, dataset)
    profile = None
    if dataset in (None, "df") and context is not None:
        profile = getattr(context, "profile", None)
    if profile is None:
        profile = profile_dataframe(df, dataset)
    table = pd.DataFrame(
        [
            {
                "column": c.name,
                "role": c.role,
                "missing": c.missing,
                "missing_pct": c.missing_pct,
                "unique": c.unique,
                "extreme_outliers": int(c.stats.get("extreme_outliers", 0)) if c.role == NUMERIC else 0,
            }
            for c in profile.columns
        ]
    )
    issues = [{"severity": i.severity, "kind": i.kind, "column": i.column, "message": i.message} for i in profile.issues]
    missing_total = int(table["missing"].sum()) if len(table) else 0
    data = {
        "rows": profile.n_rows,
        "columns": profile.n_cols,
        "duplicate_rows": profile.duplicate_rows,
        "missing_cells": missing_total,
        "columns_with_missing": {r.column: int(r.missing) for r in table.itertuples() if r.missing},
        "outlier_counts": {r.column: int(r.extreme_outliers) for r in table.itertuples() if r.extreme_outliers},
        "issue_count": len(issues),
        "issues": issues,
    }
    if issues:
        summary = f"{len(issues)} data-quality issue(s) in '{dataset}' ({profile.n_rows:,} rows): " + " ".join(
            i["message"] for i in issues
        )
    else:
        summary = f"No data-quality issues found in '{dataset}' ({profile.n_rows:,} rows)."
    return ToolResult("data_quality_report", True, summary, table=table, data=data)


# ================================================================ value lookup


def column_values(
    store: DataStore,
    column: str,
    dataset: str = "df",
    search: str | None = None,
    limit: int = 30,
) -> ToolResult:
    """Real values of a column, so filters use existing values instead of guesses."""
    notes: list[str] = []
    df = get_frame(store, dataset)
    col = resolve_column(df, column, notes)
    s = df[col]
    limit = max(1, min(int(limit or 30), 200))
    missing = int(s.isna().sum())
    non_null = s.dropna()

    is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if (is_num or pd.api.types.is_datetime64_any_dtype(s)) and not search:
        if non_null.empty:
            raise ToolError(f"Column '{col}' has no values.")
        qs = non_null.quantile([0.05, 0.25, 0.5, 0.75, 0.95]) if is_num else None
        data = {
            "column": col,
            "kind": "numeric" if is_num else "datetime",
            "distinct": int(non_null.nunique()),
            "missing": missing,
            "min": non_null.min(),
            "max": non_null.max(),
        }
        if qs is not None:
            data.update({f"p{int(q * 100)}": float(v) for q, v in qs.items()})
            summary = (
                f"'{col}' (numeric): {data['distinct']:,} distinct values from {_num(data['min'])} to "
                f"{_num(data['max'])}; median {_num(data['p50'])}; {missing:,} missing."
            )
        else:
            data["min"], data["max"] = non_null.min().isoformat(), non_null.max().isoformat()
            summary = (
                f"'{col}' (dates): {data['distinct']:,} distinct values from {data['min'][:10]} to "
                f"{data['max'][:10]}; {missing:,} missing."
            )
        return ToolResult("column_values", True, summary, data=data, notes=notes)

    labels = non_null.astype(str)
    counts = labels.value_counts().sort_index().sort_values(ascending=False, kind="stable")
    if search:
        needle = str(search).strip().lower()
        counts = counts[counts.index.str.lower().str.contains(needle, regex=False)]
    total_distinct = int(labels.nunique())
    shown = counts.head(limit)
    table = pd.DataFrame({"value": shown.index, "count": shown.values.astype(int)})
    data = {
        "column": col,
        "kind": "text",
        "distinct": total_distinct,
        "missing": missing,
        "matches": int(len(counts)),
        "values": [str(v) for v in shown.index],
    }
    found = f" matching '{search}'" if search else ""
    if search and counts.empty:
        notes.append(f"No values of '{col}' contain '{search}'.")
    more = f" (showing {len(shown)})" if len(counts) > len(shown) else ""
    summary = f"'{col}' has {total_distinct:,} distinct value(s); {len(counts):,}{found}{more}: " + ", ".join(
        f"{v} ({n:,})" for v, n in shown.head(15).items()
    )
    return ToolResult("column_values", True, summary.rstrip(": "), table=table, data=data, notes=notes)


def _num(x: Any) -> str:
    x = float(x)
    return f"{int(x):,}" if x.is_integer() else f"{x:,.4g}"


# ================================================================ derived columns


def derive_column(
    store: DataStore,
    new_column: str,
    operation: str,
    dataset: str = "df",
    columns: list[str] | None = None,
    column: str | None = None,
    value: float | None = None,
    date_part: str | None = None,
    bins: list[float] | None = None,
) -> ToolResult:
    """Add a computed column from a fixed set of operations. Saves a new dataset."""
    notes: list[str] = []
    if operation not in DERIVE_OPERATIONS:
        raise ToolError(f"Unknown operation '{operation}'. Use one of: {', '.join(DERIVE_OPERATIONS)}.")
    new_column = str(new_column or "").strip()
    if not new_column:
        raise ToolError("new_column (the name of the column to create) is required.")
    df = get_frame(store, dataset)
    if new_column in df.columns:
        raise ToolError(f"Column '{new_column}' already exists in '{dataset}'; choose another name.")
    cols = resolve_columns(df, columns, notes)
    if column:
        cols = [resolve_column(df, column, notes)] + [c for c in cols if c != column]
    if not cols:
        raise ToolError("Give the input column(s) in 'columns' (or 'column').")

    if operation == "date_part":
        out, desc = _date_part(df[cols[0]], cols[0], date_part)
    elif operation == "bin":
        out, desc = _bin(df[cols[0]], cols[0], bins)
    else:
        out, desc = _arithmetic(df, operation, cols, value, notes)

    result_df = df.copy()
    result_df[new_column] = out
    name = store.add(result_df, f"'{dataset}' plus {new_column} = {desc}", parent=dataset)
    data: dict[str, Any] = {
        "new_column": new_column,
        "operation": operation,
        "formula": desc,
        "non_null": int(out.notna().sum()),
        "nulls": int(out.isna().sum()),
    }
    if pd.api.types.is_numeric_dtype(out) and out.notna().any():
        data.update(mean=float(out.mean()), min=float(out.min()), max=float(out.max()))
    summary = f"Added '{new_column}' = {desc} to {len(result_df):,} rows. Saved as '{name}'."
    preview_cols = list(dict.fromkeys(cols + [new_column]))
    return ToolResult(
        "derive_column",
        True,
        summary,
        table=result_df[preview_cols].head(UI_MAX_ROWS),
        data=data,
        output_dataset=name,
        notes=notes,
    )


def _arithmetic(df: pd.DataFrame, op: str, cols: list[str], value, notes: list[str]) -> tuple[pd.Series, str]:
    for c in cols[:2]:
        require_numeric(df, c)
    a = df[cols[0]].astype("float64")
    if len(cols) >= 2:
        b, b_name = df[cols[1]].astype("float64"), cols[1]
    elif value is not None:
        try:
            b = pd.Series(float(value), index=df.index)
        except (TypeError, ValueError) as exc:
            raise ToolError(f"'value' must be a number, got {value!r}.") from exc
        b_name = f"{float(value):g}"
    elif op == "percent_of":
        total = a.sum()
        b, b_name = pd.Series(total, index=df.index), f"total {cols[0]}"
    else:
        raise ToolError(f"Operation '{op}' needs two columns, or one column and a 'value'.")

    def safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
        zero = int((den == 0).sum())
        if zero:
            notes.append(f"{zero:,} row(s) divided by zero; set to blank (NaN).")
        return num / den.where(den != 0)

    if op == "add":
        return a + b, f"{cols[0]} + {b_name}"
    if op == "subtract":
        return a - b, f"{cols[0]} - {b_name}"
    if op == "multiply":
        return a * b, f"{cols[0]} × {b_name}"
    if op == "divide":
        return safe_div(a, b), f"{cols[0]} / {b_name}"
    if op == "percent_of":
        return 100 * safe_div(a, b), f"100 × {cols[0]} / {b_name}"
    # difference_pct: % difference of a relative to b
    return 100 * safe_div(a - b, b.abs()), f"100 × ({cols[0]} - {b_name}) / |{b_name}|"


def _date_part(s: pd.Series, col: str, part: str | None) -> tuple[pd.Series, str]:
    if part not in DATE_PARTS:
        raise ToolError(f"date_part must be one of: {', '.join(DATE_PARTS)}.")
    if not pd.api.types.is_datetime64_any_dtype(s):
        conv = pd.to_datetime(s, errors="coerce", format="mixed")
        if conv.notna().mean() < 0.9:
            raise ToolError(f"Column '{col}' does not contain dates.")
        s = conv
    if part == "week":
        out = s.dt.isocalendar().week.astype("float64")
    elif part == "weekday":
        out = s.dt.day_of_week.map(lambda d: _WEEKDAYS[int(d)] if pd.notna(d) else None)
    else:
        out = getattr(s.dt, part).astype("float64")
    if part != "weekday" and out.notna().all():
        out = out.astype("int64")
    return out, f"{part} of {col}"


def _bin(s: pd.Series, col: str, bins) -> tuple[pd.Series, str]:
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        raise ToolError(f"Column '{col}' is not numeric, so it cannot be binned.")
    if not bins:
        raise ToolError("'bins' is required: a list of edges like [0, 10, 50, 100], or [N] for N equal-width bins.")
    try:
        edges = [float(b) for b in bins]
    except (TypeError, ValueError) as exc:
        raise ToolError("'bins' must contain numbers.") from exc
    if len(edges) == 1:
        n = int(edges[0])
        if n < 1:
            raise ToolError("The number of bins must be at least 1.")
        lo, hi = float(s.min()), float(s.max())
        edges = list(np.linspace(lo, hi, n + 1)) if hi > lo else [lo, lo + 1]
    if sorted(edges) != edges or len(set(edges)) != len(edges):
        raise ToolError("Bin edges must be strictly increasing.")
    labels = [f"[{_num(edges[i])}, {_num(edges[i + 1])})" for i in range(len(edges) - 1)]
    labels[-1] = labels[-1][:-1] + "]"
    out = pd.cut(s.astype("float64"), bins=edges, labels=labels, right=False, include_lowest=True)
    # pd.cut with right=False excludes the last edge; put values equal to the top edge in the last bin
    out = out.astype(object).where(~(s == edges[-1]), labels[-1])
    return out.astype(object), f"bins of {col} at {', '.join(_num(e) for e in edges)}"
