"""create_chart: Plotly figures from any dataset in the session, sized for millions of rows.

Scatter plots downsample to 5,000 points, histograms are binned with NumPy, box plots use
precomputed quartiles and bar charts keep the top 30 categories (+ "Other").
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from analyser.datastore import DataStore
from analyser.tools.base import ToolError, ToolResult, get_frame, require_numeric, resolve_column

CHART_TYPES = ("bar", "line", "scatter", "histogram", "box", "heatmap")
CHART_AGGS = ("sum", "mean", "median", "count", "min", "max")
SCATTER_MAX_POINTS = 5000
MAX_CATEGORIES = 30
HIST_BINS = 30
TEMPLATE = "plotly_white"
_PERIOD_LABEL = re.compile(r"^\d{4}(Q[1-4]|-\d{2}(-\d{2})?)?$")


def create_chart(
    store: DataStore,
    chart_type: str,
    x: str,
    dataset: str = "df",
    y: str | None = None,
    color: str | None = None,
    agg: str | None = None,
    title: str | None = None,
    top_n: int | None = None,
    sort: str | None = None,
) -> ToolResult:
    notes: list[str] = []
    if chart_type not in CHART_TYPES:
        raise ToolError(f"chart_type must be one of: {', '.join(CHART_TYPES)}.")
    if agg is not None and agg not in CHART_AGGS:
        raise ToolError(f"agg must be one of: {', '.join(CHART_AGGS)}.")
    if sort is not None and sort not in ("asc", "desc", "none"):
        raise ToolError("sort must be 'asc', 'desc' or 'none'.")
    df = get_frame(store, dataset)
    xcol = resolve_column(df, x, notes)
    ycol = resolve_column(df, y, notes) if y else None
    ccol = resolve_column(df, color, notes) if color else None
    if df.empty:
        raise ToolError(f"Dataset '{dataset}' has no rows to chart.")

    builder = {
        "bar": _bar,
        "line": _line,
        "scatter": _scatter,
        "histogram": _histogram,
        "box": _box,
        "heatmap": _heatmap,
    }[chart_type]
    fig, plotted, desc, n_points = builder(df, xcol, ycol, ccol, agg, top_n, sort, notes)
    fig.update_layout(
        template=TEMPLATE,
        autosize=True,
        title=title or desc,
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
        legend_title_text=ccol or "",
    )
    data = {
        "chart_type": chart_type,
        "x": xcol,
        "y": ycol,
        "color": ccol,
        "n_points": int(n_points),
        "note": "; ".join(notes) if notes else None,
        "dataset": dataset,
    }
    return ToolResult("create_chart", True, f"Created a {chart_type} chart: {desc}.", table=plotted, data=data,
                      figure=fig, notes=notes)


# ---------------------------------------------------------------- builders


def _bar(df, x, y, color, agg, top_n, sort, notes):
    fn = agg or ("sum" if y else "count")
    if y:
        require_numeric(df, y)
    keys = [x] + ([color] if color else [])
    needs_agg = agg is not None or df.duplicated(subset=keys).any() or not y
    if needs_agg:
        plotted = _group(df, keys, y, fn)
        value = f"{fn}_{y}" if y else "count"
    else:
        plotted = df[keys + [y]].copy()
        value = y
    plotted[x] = plotted[x].astype(str)
    if color:
        plotted[color] = plotted[color].astype(str)

    limit = int(top_n) if top_n else MAX_CATEGORIES
    totals = plotted.groupby(x, sort=False)[value].sum()
    order = _order(totals, sort, period_like=_is_period_like(plotted[x]))
    if len(order) > limit:
        keep = order[:limit]
        if fn in ("sum", "count"):
            other = plotted[~plotted[x].isin(keep)]
            other = other.groupby([color], sort=False)[value].sum().reset_index() if color else pd.DataFrame(
                {value: [other[value].sum()]}
            )
            other[x] = "Other"
            plotted = pd.concat([plotted[plotted[x].isin(keep)], other], ignore_index=True)
            notes.append(f"Showing the top {limit} of {len(order)} categories; the rest are grouped as 'Other'.")
            keep = keep + ["Other"]
        else:
            plotted = plotted[plotted[x].isin(keep)]
            notes.append(f"Showing the top {limit} of {len(order)} categories.")
        order = [o for o in order if o in keep] + (["Other"] if "Other" in keep else [])
    fig = px.bar(plotted, x=x, y=value, color=color, category_orders={x: order})
    top = totals.loc[order[0]] if order and order[0] in totals.index else None
    desc = f"{value} by {x}" + (f" and {color}" if color else "") + f" ({len(order)} bars"
    desc += f"; first {order[0]} = {top:,.2f})" if top is not None else ")"
    return fig, plotted.reset_index(drop=True), desc, len(plotted)


def _line(df, x, y, color, agg, top_n, sort, notes):
    if not y:
        raise ToolError("A line chart needs a numeric 'y' column.")
    require_numeric(df, y)
    s = df[x]
    ordered = (
        pd.api.types.is_datetime64_any_dtype(s)
        or (pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))
        or _is_period_like(s)
    )
    if not ordered:
        raise ToolError(
            f"A line chart needs an ordered x axis (dates, period labels like '2025-07' or numbers); "
            f"'{x}' is categorical. Use a bar chart, or aggregate by a time_grain first."
        )
    keys = [x] + ([color] if color else [])
    fn = agg or "sum"
    if agg is not None or df.duplicated(subset=keys).any():
        plotted = _group(df, keys, y, fn)
        value = f"{fn}_{y}"
        if agg is None:
            notes.append(f"Several rows share each '{x}' value; plotted their {fn}.")
    else:
        plotted, value = df[keys + [y]].copy(), y
    if color:
        groups = plotted.groupby(color, observed=True)[value].sum().abs().sort_values(ascending=False)
        if len(groups) > 10:
            plotted = plotted[plotted[color].isin(groups.index[:10])]
            notes.append(f"Showing the 10 largest of {len(groups)} '{color}' groups.")
        plotted[color] = plotted[color].astype(str)
    plotted = plotted.sort_values(x, kind="stable")
    if _is_period_like(plotted[x]):
        plotted[x] = plotted[x].astype(str)
    fig = px.line(plotted, x=x, y=value, color=color, markers=len(plotted) <= 60)
    desc = f"{value} over {x}" + (f" by {color}" if color else "") + f" ({len(plotted)} points)"
    return fig, plotted.reset_index(drop=True), desc, len(plotted)


def _scatter(df, x, y, color, agg, top_n, sort, notes):
    if not y:
        raise ToolError("A scatter chart needs numeric 'x' and 'y' columns.")
    require_numeric(df, x)
    require_numeric(df, y)
    cols = list(dict.fromkeys([x, y] + ([color] if color else [])))
    plotted = df[cols].dropna(subset=[x, y])
    total = len(plotted)
    if total > SCATTER_MAX_POINTS:
        plotted = plotted.sample(SCATTER_MAX_POINTS, random_state=0)
        notes.append(f"Plotted a random sample of {SCATTER_MAX_POINTS:,} of {total:,} points.")
    if color and not pd.api.types.is_numeric_dtype(plotted[color]):
        plotted = plotted.assign(**{color: plotted[color].astype(str)})
    fig = px.scatter(plotted, x=x, y=y, color=color, opacity=0.6)
    desc = f"{y} vs {x}" + (f" coloured by {color}" if color else "") + f" ({len(plotted):,} points)"
    return fig, plotted.head(1000).reset_index(drop=True), desc, len(plotted)


def _histogram(df, x, y, color, agg, top_n, sort, notes):
    require_numeric(df, x)
    values = df[x].dropna().astype("float64").to_numpy()
    if values.size == 0:
        raise ToolError(f"Column '{x}' has no values.")
    bins = int(top_n) if top_n else min(HIST_BINS, max(5, int(np.unique(values).size)))
    counts, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    plotted = pd.DataFrame({"bin_start": edges[:-1], "bin_end": edges[1:], "count": counts})
    fig = go.Figure(go.Bar(x=centers, y=counts, width=np.diff(edges), name=x,
                           customdata=np.stack([edges[:-1], edges[1:]], axis=1),
                           hovertemplate="%{customdata[0]:,.4g} – %{customdata[1]:,.4g}: %{y:,}<extra></extra>"))
    fig.update_layout(xaxis_title=x, yaxis_title="count", bargap=0.02)
    peak = int(np.argmax(counts))
    desc = (f"distribution of {x} in {bins} bins over {values.size:,} values; most common range "
            f"{edges[peak]:,.4g}–{edges[peak + 1]:,.4g}")
    return fig, plotted, desc, len(plotted)


def _box(df, x, y, color, agg, top_n, sort, notes):
    # box(y) or box(y by x). The numeric column may be given as y, or as x when there is no grouping.
    if y is None:
        value, group = x, None
    else:
        value, group = y, x
    require_numeric(df, value)
    rows = []
    if group:
        counts = df[group].astype(str).value_counts()
        limit = int(top_n) if top_n else MAX_CATEGORIES
        cats = list(counts.index[:limit])
        if len(counts) > limit:
            notes.append(f"Showing the {limit} largest of {len(counts)} '{group}' groups.")
        labels = df[group].astype(str)
        for c in cats:
            rows.append(_box_stats(df.loc[labels == c, value], c))
    else:
        rows.append(_box_stats(df[value], value))
    plotted = pd.DataFrame(rows)
    fig = go.Figure(
        go.Box(
            x=plotted["group"], q1=plotted["q1"], median=plotted["median"], q3=plotted["q3"],
            lowerfence=plotted["lower_fence"], upperfence=plotted["upper_fence"], mean=plotted["mean"],
            name=value, boxpoints=False,
        )
    )
    fig.update_layout(yaxis_title=value, xaxis_title=group or "")
    desc = f"distribution of {value}" + (f" by {group} ({len(plotted)} groups)" if group else "")
    return fig, plotted, desc, len(plotted)


def _box_stats(s: pd.Series, label) -> dict:
    v = s.dropna().astype("float64")
    if v.empty:
        raise ToolError(f"Group '{label}' has no values.")
    q1, med, q3 = v.quantile([0.25, 0.5, 0.75]).tolist()
    iqr = q3 - q1
    lo = float(v[v >= q1 - 1.5 * iqr].min())
    hi = float(v[v <= q3 + 1.5 * iqr].max())
    return {"group": str(label), "n": int(v.size), "q1": q1, "median": med, "q3": q3, "mean": float(v.mean()),
            "lower_fence": lo, "upper_fence": hi}


def _heatmap(df, x, y, color, agg, top_n, sort, notes):
    cols = set(df.columns)
    if {"column_a", "column_b", "r"} <= cols and x in ("column_a", "column_b") and (y in (None, "column_a", "column_b", "r")):
        names = sorted(set(df["column_a"]) | set(df["column_b"]))
        m = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
        for r in df.itertuples():
            m.loc[r.column_a, r.column_b] = m.loc[r.column_b, r.column_a] = r.r
        fig = px.imshow(m, text_auto=".2f", color_continuous_scale="RdBu", zmin=-1, zmax=1, aspect="auto")
        plotted = m.reset_index().rename(columns={"index": "column"})
        return fig, plotted, f"correlation matrix of {len(names)} columns", m.size
    if not y or not color:
        raise ToolError(
            "A heatmap needs two categorical columns (x, y) and a numeric value column in 'color', "
            "or a correlation result dataset (x='column_a')."
        )
    require_numeric(df, color)
    for c in (x, y):
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > MAX_CATEGORIES:
            raise ToolError(f"'{c}' has too many distinct numeric values for a heatmap axis; use a categorical column.")
    fn = agg or "sum"
    plotted = _group(df, [x, y], color, fn)
    value = f"{fn}_{color}"
    pivot = plotted.pivot_table(index=y, columns=x, values=value, aggfunc="sum", observed=True)
    limit = int(top_n) if top_n else MAX_CATEGORIES
    if pivot.shape[0] > limit or pivot.shape[1] > limit:
        pivot = pivot.loc[pivot.sum(axis=1).abs().sort_values(ascending=False).index[:limit],
                          pivot.sum(axis=0).abs().sort_values(ascending=False).index[:limit]]
        notes.append(f"Showing at most {limit} × {limit} categories.")
    pivot.index = pivot.index.astype(str)
    pivot.columns = pivot.columns.astype(str)
    fig = px.imshow(pivot, text_auto=".3s", aspect="auto", color_continuous_scale="Blues")
    return fig, plotted, f"{value} by {x} and {y} ({pivot.shape[0]}×{pivot.shape[1]})", pivot.size


# ---------------------------------------------------------------- helpers


def _group(df: pd.DataFrame, keys: list[str], y: str | None, fn: str) -> pd.DataFrame:
    g = df.groupby(keys, dropna=False, observed=True, sort=True)
    if y is None or fn == "count":
        return g.size().rename(f"count_{y}" if y else "count").reset_index()
    return g[y].agg(fn).rename(f"{fn}_{y}").reset_index()


def _order(totals: pd.Series, sort: str | None, period_like: bool) -> list:
    if sort == "asc":
        return list(totals.sort_values(ascending=True, kind="stable").index)
    if sort == "none" or (sort is None and period_like):
        return sorted(totals.index) if period_like else list(totals.index)
    if (totals < 0).any():  # changes / drops: biggest movement first, whatever its sign
        return list(totals.abs().sort_values(ascending=False, kind="stable").index)
    return list(totals.sort_values(ascending=False, kind="stable").index)


def _is_period_like(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    vals = s.dropna().astype(str).unique()[:200]
    return len(vals) > 0 and all(_PERIOD_LABEL.match(v) for v in vals)
