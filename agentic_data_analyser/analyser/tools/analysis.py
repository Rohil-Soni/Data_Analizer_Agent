"""Deterministic analysis tools. Every number the user sees is computed here, never by the LLM.

Each tool: (store, **validated_args) -> ToolResult. User-fixable problems raise ToolError.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats as sps

from analyser.datastore import DataStore
from analyser.tools.base import (
    UI_MAX_ROWS,
    ToolError,
    ToolResult,
    get_frame,
    require_numeric,
    resolve_column,
    resolve_columns,
)

AGG_FUNCS = ("sum", "mean", "median", "min", "max", "count", "nunique", "std")
TIME_GRAINS = ("day", "week", "month", "quarter", "year")
FILTER_OPS = ("==", "!=", ">", ">=", "<", "<=", "in", "not_in", "contains", "between", "is_null", "not_null")
_GRAIN_FREQ = {"day": "D", "week": "W-SUN", "month": "M", "quarter": "Q", "year": "Y"}


# ================================================================ statistics


def describe_statistics(
    store: DataStore, dataset: str = "df", columns: list[str] | None = None, group_by: list[str] | None = None
) -> ToolResult:
    notes: list[str] = []
    df = get_frame(store, dataset)
    cols = resolve_columns(df, columns, notes) or _numeric_columns(df)
    if not cols:
        raise ToolError("The dataset has no numeric columns to describe.")
    for c in cols:
        require_numeric(df, c)
    groups = resolve_columns(df, group_by, notes)

    if groups:
        agg = df.groupby(groups, dropna=False, observed=True)[cols].agg(["count", "mean", "median", "std", "min", "max", "sum"])
        agg.columns = [f"{fn}_{col}" for col, fn in agg.columns]
        table = agg.reset_index()
        summary = f"Statistics for {', '.join(cols)} by {', '.join(groups)} ({len(table)} groups)."
        data = {}
    else:
        rows, data = [], {}
        for c in cols:
            x = df[c].dropna().astype("float64")
            row = {
                "column": c,
                "count": int(x.count()),
                "missing": int(df[c].isna().sum()),
                "mean": x.mean(),
                "std": x.std(),
                "min": x.min(),
                "p25": x.quantile(0.25),
                "median": x.median(),
                "p75": x.quantile(0.75),
                "max": x.max(),
                "sum": x.sum(),
            }
            rows.append(row)
            data[c] = {k: v for k, v in row.items() if k != "column"}
        table = pd.DataFrame(rows)
        summary = f"Statistics for {len(cols)} numeric column(s) over {len(df):,} rows of '{dataset}'."
    return ToolResult("describe_statistics", True, summary, table=table.head(UI_MAX_ROWS), data=data, notes=notes)


# ================================================================ filtering


def filter_rows(
    store: DataStore,
    dataset: str = "df",
    conditions: list[dict] | None = None,
    logic: str = "and",
    sort_by: str | None = None,
    ascending: bool = False,
    limit: int | None = None,
    columns: list[str] | None = None,
) -> ToolResult:
    notes: list[str] = []
    df = get_frame(store, dataset)
    conditions = conditions or []
    if not conditions and not sort_by and not limit and not columns:
        raise ToolError("Give at least one condition, or sort_by/limit/columns.")

    mask = pd.Series(True if logic == "and" else False, index=df.index)
    described = []
    for cond in conditions:
        m, text = _condition_mask(df, cond, notes)
        mask = (mask & m) if logic == "and" else (mask | m)
        described.append(text)
    if not conditions:
        mask = pd.Series(True, index=df.index)

    out = df[mask]
    if sort_by:
        key = resolve_column(out, sort_by, notes)
        out = out.sort_values(key, ascending=ascending, kind="stable")
        described.append(f"sorted by {key} {'ascending' if ascending else 'descending'}")
    if limit:
        out = out.head(int(limit))
        described.append(f"first {int(limit)} rows")
    if columns:
        out = out[resolve_columns(out, columns, notes)]

    desc = "; ".join(described) or "all rows"
    name = store.add(out.reset_index(drop=True), f"rows of '{dataset}' where {desc}", parent=dataset)
    pct = 100 * len(out) / len(df) if len(df) else 0.0
    summary = f"Kept {len(out):,} of {len(df):,} rows ({pct:.1f}%) [{desc}]. Saved as '{name}'."
    if len(out) == 0:
        notes.append("No rows matched. Check the values; text matching ignores case and surrounding spaces.")
    return ToolResult(
        "filter_rows",
        True,
        summary,
        table=out.head(UI_MAX_ROWS),
        data={"rows_in": len(df), "rows_out": len(out)},
        output_dataset=name,
        notes=notes,
    )


def _condition_mask(df: pd.DataFrame, cond: dict, notes: list[str]) -> tuple[pd.Series, str]:
    if not isinstance(cond, dict):
        raise ToolError("Each condition must be an object with column, operator and value.")
    col = resolve_column(df, cond.get("column", ""), notes)
    op = cond.get("operator", "==")
    if op not in FILTER_OPS:
        raise ToolError(f"Unknown operator '{op}'. Use one of: {', '.join(FILTER_OPS)}.")
    s = df[col]
    if op == "is_null":
        return s.isna(), f"{col} is empty"
    if op == "not_null":
        return s.notna(), f"{col} is not empty"

    values = cond.get("values")
    value = cond.get("value")
    # Models often put a list in 'value' (or one item in 'values'); accept the obvious intent.
    if isinstance(value, (list, tuple)):
        values, value = (list(value) if values is None else values), None
    if op in ("in", "not_in", "between"):
        if values is None:
            if op == "between" and isinstance(value, str) and value.count(",") == 1:
                values = [v.strip() for v in value.split(",")]  # "2025-07-01, 2025-09-30"
            else:
                values = [value] if value is not None else []
        if not isinstance(values, list) or not values:
            raise ToolError(f"Operator '{op}' needs a non-empty 'values' list.")
        if op == "between" and len(values) != 2:
            raise ToolError("Operator 'between' needs exactly two values: \"values\": [low, high].")
    elif value is None:
        if isinstance(values, list) and len(values) == 1:
            value = values[0]
        else:
            raise ToolError(f"Operator '{op}' needs a 'value'.")

    if op == "contains":
        return s.astype(str).str.contains(str(value), case=False, regex=False, na=False), f"{col} contains '{value}'"

    if pd.api.types.is_datetime64_any_dtype(s):
        conv = [_to_timestamp(v, col) for v in (values or [value])]
        if op == "between":
            lo, hi = conv
            if hi == hi.normalize():  # date without time: include the whole end day
                hi = hi + pd.Timedelta(days=1) - pd.Timedelta(1, "ns")
            return s.between(lo, hi), f"{col} between {values[0]} and {values[1]}"
        target, cmp = conv[0], s
    elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        conv = [_to_number(v, col) for v in (values or [value])]
        if op == "between":
            return s.between(conv[0], conv[1]), f"{col} between {conv[0]:g} and {conv[1]:g}"
        target, cmp = conv[0], s
    else:  # text: case/space-insensitive equality
        cmp = s.astype(str).str.strip().str.lower().where(s.notna())
        conv = [str(v).strip().lower() for v in (values or [value])]
        if op in (">", ">=", "<", "<=", "between"):
            raise ToolError(f"Operator '{op}' needs a numeric or date column; '{col}' is text.")
        target = conv[0]
        if op in ("==", "in"):
            missing = [v for v in conv if v not in set(cmp.dropna().unique())]
            if missing:
                sample = ", ".join(map(str, s.dropna().astype(str).unique()[:15]))
                notes.append(f"Value(s) {missing} not found in '{col}'. Existing values include: {sample}.")

    shown = values if op in ("in", "not_in") else value
    if op == "in":
        return cmp.isin(conv), f"{col} in {shown}"
    if op == "not_in":
        return ~cmp.isin(conv) & s.notna(), f"{col} not in {shown}"
    ops = {
        "==": cmp.__eq__,
        "!=": cmp.__ne__,
        ">": cmp.__gt__,
        ">=": cmp.__ge__,
        "<": cmp.__lt__,
        "<=": cmp.__le__,
    }
    return ops[op](target).fillna(False).astype(bool), f"{col} {op} {shown}"


def _to_number(v, col: str) -> float:
    try:
        return float(str(v).replace(",", "").strip())
    except ValueError as exc:
        raise ToolError(f"'{v}' is not a number, but column '{col}' is numeric.") from exc


def _to_timestamp(v, col: str) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(str(v))
    except (ValueError, TypeError) as exc:
        raise ToolError(f"'{v}' is not a date, but column '{col}' contains dates. Use YYYY-MM-DD.") from exc
    if ts is pd.NaT:
        raise ToolError(f"'{v}' is not a valid date for column '{col}'.")
    return ts


# ================================================================ aggregation


def aggregate(
    store: DataStore,
    metrics: list[dict],
    dataset: str = "df",
    group_by: list[str] | None = None,
    time_column: str | None = None,
    time_grain: str | None = None,
    sort_by: str | None = None,
    ascending: bool | None = None,
    top_n: int | None = None,
    percent_of_total: bool = False,
) -> ToolResult:
    notes: list[str] = []
    df = get_frame(store, dataset)
    keys = resolve_columns(df, group_by, notes)

    period_col = None
    if time_column or time_grain:
        if not (time_column and time_grain):
            raise ToolError("Give both time_column and time_grain to group by time.")
        df, period_col = add_period_column(df, resolve_column(df, time_column, notes), time_grain)
        keys = [period_col] + [k for k in keys if k != period_col]

    specs = _metric_specs(df, metrics, notes)
    if keys:
        grouped = df.groupby(keys, dropna=False, sort=True, observed=True)
        parts = {}
        for out_name, col, fn in specs:
            parts[out_name] = grouped.size() if col is None else grouped[col].agg(fn)
        table = pd.DataFrame(parts).reset_index()
    else:
        table = pd.DataFrame(
            {out: [len(df) if col is None else df[col].agg(fn)] for out, col, fn in specs}
        )

    first_metric, first_fn = specs[0][0], specs[0][2]
    if percent_of_total and keys:
        if first_fn not in ("sum", "count", "size"):
            notes.append("percent_of_total only applies to sum/count metrics; skipped.")
        else:
            total = table[first_metric].sum()
            table["pct_of_total"] = 100 * table[first_metric] / total if total else np.nan

    if sort_by:
        sort_key = resolve_column(table, sort_by, notes)
        table = table.sort_values(sort_key, ascending=bool(ascending), kind="stable")
    elif keys and not period_col:
        table = table.sort_values(first_metric, ascending=bool(ascending), kind="stable")
    if top_n:
        table = table.head(int(top_n))
    table = table.reset_index(drop=True)

    what = ", ".join(n for n, _, _ in specs)
    by = f" by {', '.join(keys)}" if keys else ""
    name = store.add(table, f"{what}{by} from '{dataset}'", parent=dataset)
    data = {}
    for out_name, col, fn in specs:
        if fn in ("sum", "count", "size"):
            data[f"total_{out_name}"] = float(len(df) if col is None else df[col].agg(fn))
    summary = f"Computed {what}{by} over {len(df):,} rows → {len(table)} row(s). Saved as '{name}'."
    return ToolResult(
        "aggregate", True, summary, table=table.head(UI_MAX_ROWS), data=data, output_dataset=name, notes=notes
    )


def _metric_specs(df: pd.DataFrame, metrics: list[dict], notes: list[str]) -> list[tuple[str, str | None, str]]:
    if not metrics:
        raise ToolError("Give at least one metric, e.g. {\"column\": \"revenue\", \"function\": \"sum\"}.")
    specs = []
    for m in metrics:
        if not isinstance(m, dict):
            raise ToolError("Each metric must be an object with 'column' and 'function'.")
        fn = str(m.get("function", "sum")).lower()
        if fn not in AGG_FUNCS:
            raise ToolError(f"Unknown function '{fn}'. Use one of: {', '.join(AGG_FUNCS)}.")
        raw_col = m.get("column")
        if fn == "count" and (raw_col in (None, "", "*")):
            specs.append(("row_count", None, "size"))
            continue
        col = resolve_column(df, raw_col or "", notes)
        if fn not in ("count", "nunique"):
            require_numeric(df, col)
        specs.append((f"{fn}_{col}", col, fn))
    return specs


def add_period_column(df: pd.DataFrame, col: str, grain: str) -> tuple[pd.DataFrame, str]:
    if grain not in TIME_GRAINS:
        raise ToolError(f"Unknown time_grain '{grain}'. Use one of: {', '.join(TIME_GRAINS)}.")
    s = df[col]
    if not pd.api.types.is_datetime64_any_dtype(s):
        conv = pd.to_datetime(s, errors="coerce", format="mixed")
        if conv.notna().mean() < 0.9:
            raise ToolError(f"Column '{col}' does not contain dates.")
        s = conv
    out_col = f"{col}_{grain}"
    period = s.dt.to_period(_GRAIN_FREQ[grain])
    labels = period.dt.start_time.dt.strftime("%Y-%m-%d") if grain == "week" else period.astype(str)
    df = df.copy()
    df[out_col] = labels.where(s.notna())
    return df, out_col


def normalize_period(label: str, grain: str) -> str:
    """Accept '2025Q3', '2025-Q3', 'Q3 2025', 'q3-2025' → '2025Q3'; months 'Jul 2025' → '2025-07'."""
    t = str(label).strip()
    if grain == "quarter":
        m = re.fullmatch(r"(?i)\s*(\d{4})\s*[-/ ]?\s*q([1-4])\s*", t) or re.fullmatch(
            r"(?i)\s*q([1-4])\s*[-/ ]?\s*(\d{4})\s*", t
        )
        if m:
            a, b = m.groups()
            year, q = (a, b) if len(a) == 4 else (b, a)
            return f"{year}Q{q}"
    if grain == "month":
        try:
            return pd.Timestamp(t).strftime("%Y-%m")
        except (ValueError, TypeError):
            pass
    if grain == "year":
        m = re.fullmatch(r"\s*(\d{4})\s*", t)
        if m:
            return m.group(1)
    if grain in ("day", "week"):
        try:
            ts = pd.Timestamp(t)
            if grain == "week":
                ts = ts.to_period("W-SUN").start_time
            return ts.strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            pass
    return t


# ================================================================ period comparison / drivers


def compare_periods(
    store: DataStore,
    time_column: str,
    time_grain: str,
    period_a: str,
    period_b: str,
    metric: dict,
    dataset: str = "df",
    by: list[str] | None = None,
    top_n: int | None = None,
) -> ToolResult:
    """Change of a metric between two periods, optionally broken down to find the drivers."""
    notes: list[str] = []
    df = get_frame(store, dataset)
    tcol = resolve_column(df, time_column, notes)
    df, pcol = add_period_column(df, tcol, time_grain)
    a, b = normalize_period(period_a, time_grain), normalize_period(period_b, time_grain)
    available = sorted(df[pcol].dropna().unique())
    for p in (a, b):
        if p not in available:
            raise ToolError(f"Period '{p}' not found for grain '{time_grain}'. Available: {', '.join(available[:24])}.")
    (out_name, col, fn), = _metric_specs(df, [metric], notes)
    keys = resolve_columns(df, by, notes)

    def measure(frame: pd.DataFrame):
        if keys:
            g = frame.groupby(keys, dropna=False, observed=True)
            return g.size() if col is None else g[col].agg(fn)
        return len(frame) if col is None else frame[col].agg(fn)

    fa, fb = df[df[pcol] == a], df[df[pcol] == b]
    total_a = float(len(fa) if col is None else fa[col].agg(fn))
    total_b = float(len(fb) if col is None else fb[col].agg(fn))
    total_change = total_b - total_a
    data = {
        "metric": out_name,
        "period_a": a,
        "period_b": b,
        "total_a": total_a,
        "total_b": total_b,
        "total_change": total_change,
        "total_pct_change": (100 * total_change / total_a) if total_a else None,
    }
    additive = fn in ("sum", "count", "size")
    if keys:
        table = pd.concat([measure(fa).rename(f"{a}"), measure(fb).rename(f"{b}")], axis=1).fillna(0.0)
        table["change"] = table[b] - table[a]
        table["pct_change"] = np.where(table[a] != 0, 100 * table["change"] / table[a].replace(0, np.nan), np.nan)
        if additive and total_change:
            table["share_of_total_change_pct"] = 100 * table["change"] / total_change
        table = table.reset_index().sort_values("change", ascending=total_change < 0, kind="stable")
        if top_n:
            table = table.head(int(top_n))
        table = table.reset_index(drop=True)
        drivers = table.head(3)
        data["top_drivers"] = [
            {**{k: r[k] for k in keys}, "change": float(r["change"])} for _, r in drivers.iterrows()
        ]
        if not additive:
            notes.append("Contributions are only computed for sum/count metrics.")
    else:
        table = pd.DataFrame([{"metric": out_name, a: total_a, b: total_b, "change": total_change,
                               "pct_change": data["total_pct_change"]}])
    direction = "fell" if total_change < 0 else "rose" if total_change > 0 else "did not change"
    pct = data["total_pct_change"]
    summary = (
        f"{out_name} {direction} from {total_a:,.2f} ({a}) to {total_b:,.2f} ({b}), "
        f"change {total_change:+,.2f}" + (f" ({pct:+.1f}%)" if pct is not None else "") + "."
    )
    if keys:
        summary += f" Broken down by {', '.join(keys)}."
    name = store.add(table, f"{out_name} {a} vs {b}" + (f" by {', '.join(keys)}" if keys else ""), parent=dataset)
    summary += f" Saved as '{name}'."
    return ToolResult("compare_periods", True, summary, table=table, data=data, output_dataset=name, notes=notes)


# ================================================================ correlation


def correlation(
    store: DataStore,
    dataset: str = "df",
    columns: list[str] | None = None,
    method: str = "pearson",
    target: str | None = None,
) -> ToolResult:
    notes: list[str] = ["Correlation measures association, not causation."]
    if method not in ("pearson", "spearman"):
        raise ToolError("method must be 'pearson' or 'spearman'.")
    df = get_frame(store, dataset)
    cols = resolve_columns(df, columns, notes) or _numeric_columns(df)
    for c in cols:
        require_numeric(df, c)
    cols = [c for c in cols if df[c].nunique(dropna=True) > 1]
    tgt = resolve_column(df, target, notes) if target else None
    if tgt:
        require_numeric(df, tgt)
        cols = [c for c in cols if c != tgt]
    if (len(cols) < 2 and not tgt) or (tgt and not cols):
        raise ToolError("Need at least two numeric columns with varying values.")

    fn = sps.pearsonr if method == "pearson" else sps.spearmanr
    pairs = [(tgt, c) for c in cols] if tgt else [(x, y) for i, x in enumerate(cols) for y in cols[i + 1 :]]
    rows = []
    for x, y in pairs:
        sub = df[[x, y]].dropna()
        if len(sub) < 3:
            continue
        r, p = fn(sub[x].astype(float), sub[y].astype(float))
        r, p = float(r), float(p)
        rows.append({"column_a": x, "column_b": y, "r": r, "p_value": p, "n": len(sub), "strength": _strength(r)})
    if not rows:
        raise ToolError("Not enough overlapping non-missing values to compute correlations.")
    table = pd.DataFrame(rows)
    table = table.reindex(table["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    data = {"method": method, "strongest": rows and table.iloc[0][["column_a", "column_b", "r"]].to_dict()}
    if not tgt and len(cols) <= 15:
        data["matrix"] = df[cols].corr(method=method).round(4).to_dict()
    top = table.iloc[0]
    name = store.add(table, f"{method} correlations from '{dataset}'", parent=dataset)
    summary = (
        f"{method.title()} correlation over {len(table)} pair(s). Strongest: {top.column_a} ~ {top.column_b} "
        f"r = {top.r:.3f} ({top.strength}). Saved as '{name}'."
    )
    return ToolResult("correlation", True, summary, table=table, data=data, output_dataset=name, notes=notes)


def _strength(r: float) -> str:
    a = abs(r)
    label = "negligible" if a < 0.1 else "weak" if a < 0.3 else "moderate" if a < 0.5 else "strong"
    return f"{label} {'positive' if r > 0 else 'negative'}" if a >= 0.1 else label


# ================================================================ outliers


def detect_outliers(
    store: DataStore,
    column: str,
    dataset: str = "df",
    method: str = "iqr",
    threshold: float | None = None,
    log_scale: str = "auto",
) -> ToolResult:
    notes: list[str] = []
    df = get_frame(store, dataset)
    col = resolve_column(df, column, notes)
    require_numeric(df, col)
    if method not in ("iqr", "zscore"):
        raise ToolError("method must be 'iqr' or 'zscore'.")
    if log_scale not in ("auto", "yes", "no"):
        raise ToolError("log_scale must be 'auto', 'yes' or 'no'.")
    x = df[col].astype("float64")
    valid = x.dropna()
    if len(valid) < 4:
        raise ToolError(f"Column '{col}' has too few values for outlier detection.")
    positive = bool((valid > 0).all())
    use_log = (log_scale == "yes" and positive) or (log_scale == "auto" and positive and valid.skew() > 1)
    if log_scale == "yes" and not positive:
        notes.append("log scale needs strictly positive values; used linear scale.")
    y = np.log(valid) if use_log else valid
    k = float(threshold) if threshold is not None else (1.5 if method == "iqr" else 3.0)

    if method == "iqr":
        q1, q3 = y.quantile(0.25), y.quantile(0.75)
        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    else:
        mu, sd = y.mean(), y.std()
        if sd == 0:
            raise ToolError(f"Column '{col}' has no variation.")
        lo, hi = mu - k * sd, mu + k * sd
    flags = (y < lo) | (y > hi)
    lo_o, hi_o = (float(np.exp(lo)), float(np.exp(hi))) if use_log else (float(lo), float(hi))
    out_idx = flags[flags].index
    outliers = df.loc[out_idx].sort_values(col, ascending=False)

    data = {
        "column": col,
        "method": method,
        "threshold": k,
        "scale": "log" if use_log else "linear",
        "lower_bound": lo_o,
        "upper_bound": hi_o,
        "outlier_count": int(len(outliers)),
        "outlier_pct": 100 * len(outliers) / len(valid),
        "high_count": int((valid.loc[out_idx] > hi_o).sum()),
        "low_count": int((valid.loc[out_idx] < lo_o).sum()),
    }
    name = None
    if len(outliers):
        name = store.add(outliers.reset_index(drop=True), f"outlier rows of {col} ({method}, k={k:g})", parent=dataset)
    summary = (
        f"{len(outliers):,} outlier(s) in '{col}' ({data['outlier_pct']:.2f}% of {len(valid):,} values) using "
        f"{method.upper()} k={k:g}{' on log scale' if use_log else ''}; normal range {lo_o:,.4g} to {hi_o:,.4g}."
        + (f" Outlier rows saved as '{name}'." if name else "")
    )
    return ToolResult(
        "detect_outliers", True, summary, table=outliers.head(UI_MAX_ROWS), data=data, output_dataset=name, notes=notes
    )


# ================================================================ trends


ANOMALY_Z = 3.0
MAX_TREND_GROUPS = 5


def trend_analysis(
    store: DataStore,
    time_column: str,
    metric: dict,
    time_grain: str = "month",
    dataset: str = "df",
    by: str | None = None,
    window: int | None = None,
) -> ToolResult:
    """Per-period values, % vs previous, rolling mean, linear trend and anomalous periods."""
    notes: list[str] = []
    df = get_frame(store, dataset)
    tcol = resolve_column(df, time_column, notes)
    df, pcol = add_period_column(df, tcol, time_grain)
    (out_name, col, fn), = _metric_specs(df, [metric], notes)
    group_col = resolve_column(df, by, notes) if by else None
    win = int(window) if window else 3
    if win < 1:
        raise ToolError("window must be at least 1.")

    if group_col:
        totals = df.groupby(group_col, observed=True).size() if col is None else df.groupby(
            group_col, observed=True
        )[col].agg("sum" if fn in ("sum", "count") else fn)
        groups = list(totals.sort_values(ascending=False).index[:MAX_TREND_GROUPS])
        if totals.size > MAX_TREND_GROUPS:
            notes.append(f"'{group_col}' has {totals.size} groups; analysed the top {MAX_TREND_GROUPS}.")
        series_list = [(g, df[df[group_col] == g]) for g in groups]
    else:
        series_list = [(None, df)]

    tables, data_series = [], {}
    for g, frame in series_list:
        grouped = frame.dropna(subset=[pcol]).groupby(pcol, sort=True)
        values = grouped.size() if col is None else grouped[col].agg(fn)
        values = values.astype("float64").sort_index()
        table, info = _trend_one(values, win)
        table.insert(0, "period", table.pop("period"))
        if group_col:
            table.insert(1, group_col, g)
        table = table.rename(columns={"value": out_name})
        tables.append(table)
        data_series["overall" if g is None else str(g)] = info

    table = pd.concat(tables, ignore_index=True)
    last_date = df[tcol].max() if pd.api.types.is_datetime64_any_dtype(df[tcol]) else None
    incomplete = _incomplete_last_period(last_date, time_grain)
    if incomplete:
        notes.append(
            f"The last period ({incomplete}) looks incomplete: the data ends on {last_date:%Y-%m-%d}. "
            "Its value is probably understated."
        )
    name = store.add(table, f"{out_name} by {time_grain}" + (f" and {group_col}" if group_col else ""), parent=dataset)
    data = {"metric": out_name, "time_grain": time_grain, "series": data_series, "incomplete_last_period": incomplete}
    parts = []
    for key, info in data_series.items():
        if info.get("direction") is None:
            parts.append(f"{key}: too few periods for a trend")
            continue
        anomalies = ", ".join(f"{a['period']} ({a['position']} trend)" for a in info["anomalies"]) or "none"
        parts.append(
            f"{key}: {info['direction']} (slope {info['slope']:+,.2f} per {time_grain}, R² {info['r2']:.2f}); "
            f"peak {info['peak']['period']}, trough {info['trough']['period']}; anomalous periods: {anomalies}"
        )
    summary = f"Trend of {out_name} per {time_grain}. " + " | ".join(parts) + f". Saved as '{name}'."
    return ToolResult("trend_analysis", True, summary, table=table.head(UI_MAX_ROWS), data=data,
                      output_dataset=name, notes=notes)


def _trend_one(values: pd.Series, window: int) -> tuple[pd.DataFrame, dict]:
    y = values.to_numpy(dtype="float64")
    n = len(y)
    table = pd.DataFrame({"period": values.index.astype(str), "value": y})
    prev = table["value"].shift(1)
    table["pct_vs_prev"] = np.where(prev.fillna(0) != 0, 100 * (table["value"] - prev) / prev.abs(), np.nan)
    table["rolling_mean"] = table["value"].rolling(window, min_periods=1).mean()
    info: dict = {"n_periods": n, "direction": None, "anomalies": []}
    if n == 0:
        return table, info
    imax, imin = int(np.argmax(y)), int(np.argmin(y))
    info["peak"] = {"period": table["period"][imax], "value": float(y[imax])}
    info["trough"] = {"period": table["period"][imin], "value": float(y[imin])}
    info["first"] = {"period": table["period"][0], "value": float(y[0])}
    info["last"] = {"period": table["period"][n - 1], "value": float(y[-1])}
    if y[0]:
        info["change_first_to_last_pct"] = float(100 * (y[-1] - y[0]) / abs(y[0]))
    if n < 3:
        return table, info

    x = np.arange(n, dtype="float64")
    if np.ptp(y) == 0:
        slope, intercept, r2, p_value = 0.0, float(y[0]), 0.0, 1.0
    else:
        fit = sps.linregress(x, y)
        slope, intercept = float(fit.slope), float(fit.intercept)
        r2, p_value = float(fit.rvalue**2), float(fit.pvalue)
    trend = intercept + slope * x
    resid = y - trend
    z = robust_z(resid)
    table["trend"] = trend
    table["residual"] = resid
    table["vs_trend"] = np.where(resid > 0, "above", np.where(resid < 0, "below", "on"))
    table["robust_z"] = z
    table["anomaly"] = np.abs(z) > ANOMALY_Z
    if p_value < 0.05 and slope > 0:
        direction = "increasing"
    elif p_value < 0.05 and slope < 0:
        direction = "decreasing"
    else:
        direction = "no clear trend"
    info.update(
        slope=slope,
        intercept=intercept,
        r2=r2,
        p_value=p_value,
        direction=direction,
        anomalies=[
            {
                "period": table["period"][i],
                "value": float(y[i]),
                "expected": float(trend[i]),
                "robust_z": float(z[i]),
                "position": "above" if resid[i] > 0 else "below",
            }
            for i in range(n)
            if abs(z[i]) > ANOMALY_Z
        ],
        below_trend_periods=[table["period"][i] for i in range(n) if resid[i] < 0],
    )
    return table, info


def robust_z(x: np.ndarray) -> np.ndarray:
    """0.6745·(x − median)/MAD; falls back to the mean absolute deviation when MAD is 0."""
    x = np.asarray(x, dtype="float64")
    med = np.median(x)
    dev = np.abs(x - med)
    mad = np.median(dev)
    if mad > 1e-12 * max(1.0, float(np.max(np.abs(x)))):
        return 0.6745 * (x - med) / mad
    mean_ad = dev.mean()
    if mean_ad <= 1e-12 * max(1.0, float(np.max(np.abs(x)))):
        return np.zeros_like(x)
    return (x - med) / (1.253314 * mean_ad)


def _incomplete_last_period(last_date, grain: str) -> str | None:
    if last_date is None or pd.isna(last_date) or grain == "day":
        return None
    period = pd.Timestamp(last_date).to_period(_GRAIN_FREQ[grain])
    if pd.Timestamp(last_date).normalize() < period.end_time.normalize():
        return period.start_time.strftime("%Y-%m-%d") if grain == "week" else str(period)
    return None


# ================================================================ group comparison


MAX_COMPARE_GROUPS = 20


def compare_groups(
    store: DataStore,
    metric_column: str,
    group_column: str,
    dataset: str = "df",
    groups: list[str] | None = None,
) -> ToolResult:
    """Are the groups really different? t-test / Mann-Whitney, ANOVA / Kruskal-Wallis, or chi-square."""
    notes: list[str] = []
    df = get_frame(store, dataset)
    mcol = resolve_column(df, metric_column, notes)
    gcol = resolve_column(df, group_column, notes)
    if mcol == gcol:
        raise ToolError("metric_column and group_column must be different columns.")
    sub = df[[gcol, mcol]].dropna()
    labels = sub[gcol].astype(str).str.strip()
    if groups:
        wanted = {str(g).strip().lower(): str(g) for g in groups}
        keep = labels.str.lower().isin(wanted)
        missing = [g for k, g in wanted.items() if k not in set(labels.str.lower())]
        if missing:
            raise ToolError(
                f"Group(s) {missing} not found in '{gcol}'. Existing values include: "
                f"{', '.join(labels.unique()[:15])}."
            )
        sub, labels = sub[keep], labels[keep]
    counts = labels.value_counts()
    if len(counts) > MAX_COMPARE_GROUPS:
        notes.append(f"'{gcol}' has {len(counts)} groups; compared the {MAX_COMPARE_GROUPS} largest.")
        top = set(counts.index[:MAX_COMPARE_GROUPS])
        keep = labels.isin(top)
        sub, labels = sub[keep], labels[keep]
        counts = labels.value_counts()
    if len(counts) < 2:
        raise ToolError(f"Need at least two groups in '{gcol}' to compare.")

    numeric = pd.api.types.is_numeric_dtype(sub[mcol]) and not pd.api.types.is_bool_dtype(sub[mcol])
    if numeric:
        result = _compare_numeric(sub[mcol].astype("float64"), labels, mcol, gcol)
    else:
        result = _compare_categorical(sub[mcol].astype(str), labels, mcol, gcol)
    result.notes = notes + result.notes
    name = store.add(result.table, f"{mcol} compared across {gcol}", parent=dataset)
    result.output_dataset = name
    result.summary += f" Saved as '{name}'."
    return result


def _compare_numeric(x: pd.Series, labels: pd.Series, mcol: str, gcol: str) -> ToolResult:
    samples = {g: x[labels == g].to_numpy() for g in labels.value_counts().index}
    small = [g for g, v in samples.items() if len(v) < 2]
    if small:
        raise ToolError(f"Each group needs at least 2 values; too few in: {', '.join(map(str, small))}.")
    table = pd.DataFrame(
        [
            {gcol: g, "n": len(v), "mean": float(np.mean(v)), "median": float(np.median(v)),
             "std": float(np.std(v, ddof=1)), "sum": float(np.sum(v))}
            for g, v in samples.items()
        ]
    ).sort_values("mean", ascending=False, kind="stable").reset_index(drop=True)
    arrays = list(samples.values())
    data: dict = {"metric": mcol, "group_column": gcol, "groups": len(arrays)}
    notes: list[str] = []
    if len(arrays) == 2:
        a, b = arrays
        t = sps.ttest_ind(a, b, equal_var=False)
        u = sps.mannwhitneyu(a, b, alternative="two-sided")
        pooled = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
        d = float((np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else 0.0
        p_main = float(t.pvalue)
        data.update(test="Welch t-test", statistic=float(t.statistic), p_value=p_main,
                    mann_whitney_u=float(u.statistic), mann_whitney_p=float(u.pvalue),
                    effect_size_cohens_d=d, effect_size_label=_effect_label(abs(d), (0.2, 0.5, 0.8)))
        effect_text = f"Cohen's d {d:.2f}"
    else:
        f = sps.f_oneway(*arrays)
        k = sps.kruskal(*arrays)
        allv = np.concatenate(arrays)
        grand = allv.mean()
        ss_between = sum(len(v) * (v.mean() - grand) ** 2 for v in arrays)
        ss_total = float(((allv - grand) ** 2).sum())
        eta2 = float(ss_between / ss_total) if ss_total > 0 else 0.0
        p_main = float(f.pvalue)
        data.update(test="one-way ANOVA", statistic=float(f.statistic), p_value=p_main,
                    kruskal_h=float(k.statistic), kruskal_p=float(k.pvalue),
                    effect_size_eta_squared=eta2, effect_size_label=_effect_label(eta2, (0.01, 0.06, 0.14)))
        effect_text = f"eta² {eta2:.3f}"
    if np.isnan(p_main):
        notes.append("The test could not be computed (no variation within groups); treated as not significant.")
    significant = bool(p_main < 0.05) if not np.isnan(p_main) else False
    data["significant_at_5pct"] = "yes" if significant else "no"
    top, bottom = table.iloc[0], table.iloc[-1]
    summary = (
        f"Mean {mcol} by {gcol}: highest {top[gcol]} {top['mean']:,.2f} (n={int(top['n'])}), lowest "
        f"{bottom[gcol]} {bottom['mean']:,.2f} (n={int(bottom['n'])}). {data['test']} p = {p_main:.4g}; "
        f"{effect_text} ({data['effect_size_label']}). Significant at 5%: {data['significant_at_5pct']}."
    )
    return ToolResult("compare_groups", True, summary, table=table, data=data, notes=notes)


def _compare_categorical(x: pd.Series, labels: pd.Series, mcol: str, gcol: str) -> ToolResult:
    ct = pd.crosstab(labels, x)
    if ct.shape[1] < 2:
        raise ToolError(f"'{mcol}' has a single value; nothing to compare.")
    chi2, p, dof, _ = sps.chi2_contingency(ct)
    n = int(ct.to_numpy().sum())
    v = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1)))) if n else 0.0
    shares = (100 * ct.div(ct.sum(axis=1), axis=0)).round(4)
    shares.columns = [f"pct_{c}" for c in shares.columns]
    table = pd.concat([ct.sum(axis=1).rename("n"), shares], axis=1).reset_index().rename(columns={"index": gcol})
    table.columns = [gcol if i == 0 else c for i, c in enumerate(table.columns)]
    significant = bool(p < 0.05)
    data = {"metric": mcol, "group_column": gcol, "groups": int(ct.shape[0]), "test": "chi-square",
            "statistic": float(chi2), "p_value": float(p), "dof": int(dof), "effect_size_cramers_v": v,
            "effect_size_label": _effect_label(v, (0.1, 0.3, 0.5)),
            "significant_at_5pct": "yes" if significant else "no"}
    summary = (
        f"Distribution of {mcol} across {ct.shape[0]} {gcol} groups: chi-square p = {p:.4g}, Cramér's V {v:.2f} "
        f"({data['effect_size_label']}). Significant at 5%: {data['significant_at_5pct']}."
    )
    return ToolResult("compare_groups", True, summary, table=table, data=data)


def _effect_label(value: float, cuts: tuple[float, float, float]) -> str:
    small, medium, large = cuts
    return "large" if value >= large else "medium" if value >= medium else "small" if value >= small else "negligible"


# ================================================================ helpers


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
