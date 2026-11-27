"""Fact sheet: the numbered, pre-formatted facts the composer may use — built by Python only."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analyser.tools.base import ToolResult

MAX_TABLE_ROWS = 30
MAX_LINES_PER_RESULT = 80
_SKIP_DATA_KEYS = {"matrix", "issues", "datasets"}


@dataclass
class FactValue:
    value: float
    display: str
    result_id: str
    label: str


@dataclass
class FactSheet:
    lines: list[str] = field(default_factory=list)
    values: list[FactValue] = field(default_factory=list)
    result_ids: list[str] = field(default_factory=list)

    def text(self) -> str:
        return "\n".join(self.lines) if self.lines else "(no facts)"

    def numbers(self) -> list[float]:
        return [v.value for v in self.values]


def fmt_number(x: float) -> str:
    """Thousands separators; at most 4 significant decimals."""
    x = float(x)
    if not math.isfinite(x):
        return str(x)
    if x.is_integer():
        return f"{int(x):,}"
    ax = abs(x)
    if ax >= 100:
        return f"{x:,.2f}"
    if ax >= 1:
        return f"{x:.4f}".rstrip("0").rstrip(".")
    return f"{x:.4g}"


def build_facts(results: dict[str, ToolResult], ids: list[str]) -> FactSheet:
    from analyser.validation.checks import extract_numbers  # summaries contain Python-made numbers too

    sheet = FactSheet()
    for rid in ids:
        r = results.get(rid)
        if r is None or not r.ok or r.tool in ("get_result", "finish_analysis"):
            continue
        sheet.result_ids.append(rid)
        lines: list[str] = [f"[{rid}] {r.tool}: {r.summary}"]

        for n in extract_numbers(r.summary):
            sheet.values.append(FactValue(n.value, n.raw, rid, "summary"))

        for label, value in _flatten(r.data):
            disp = fmt_number(value)
            lines.append(f"[{rid}] {label} = {disp}")
            sheet.values.append(FactValue(float(value), disp, rid, label))

        if r.table is not None and r.tool != "create_chart":
            lines.extend(_table_lines(r.table, rid, sheet))
        for note in r.notes:
            lines.append(f"[{rid}] note: {note}")
        if len(lines) > MAX_LINES_PER_RESULT:
            lines = lines[:MAX_LINES_PER_RESULT] + [f"[{rid}] … (more rows omitted)"]
        sheet.lines.extend(lines)
    return sheet


def _flatten(obj: Any, prefix: str = "", in_list: bool = False) -> list[tuple[str, float]]:
    """(label, number) pairs. Items of lists are labelled by their text fields (e.g. 'Electronics')."""
    out: list[tuple[str, float]] = []
    if isinstance(obj, dict):
        named = ", ".join(f"{v}" for v in obj.values() if isinstance(v, str)) if in_list else ""
        for k, v in obj.items():
            if k in _SKIP_DATA_KEYS:
                continue
            label = f"{prefix} {named} {k}" if named else f"{prefix} {k}"
            out.extend(_flatten(v, " ".join(label.split())))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj[:MAX_TABLE_ROWS]):
            out.extend(_flatten(v, f"{prefix} {i + 1}".strip(), in_list=True))
    elif _is_num(obj):
        out.append((prefix.replace("_", " "), float(obj)))
    return out


def _is_num(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return False
    if isinstance(v, (int, float, np.integer, np.floating)):
        return math.isfinite(float(v))
    return False


def _table_lines(table: pd.DataFrame, rid: str, sheet: FactSheet) -> list[str]:
    numeric = [c for c in table.columns if pd.api.types.is_numeric_dtype(table[c]) and not pd.api.types.is_bool_dtype(table[c])]
    labels = [c for c in table.columns if c not in numeric]
    lines = []
    for _, row in table.head(MAX_TABLE_ROWS).iterrows():
        label = " / ".join(_label(row[c]) for c in labels) or f"row {_ + 1}"
        parts = []
        for c in numeric:
            v = row[c]
            if v is None or pd.isna(v):
                continue
            disp = fmt_number(v)
            parts.append(f"{c}: {disp}")
            sheet.values.append(FactValue(float(v), disp, rid, f"{label} {c}"))
        if parts:
            lines.append(f"[{rid}] {label} — " + ", ".join(parts))
    if len(table) > MAX_TABLE_ROWS:
        lines.append(f"[{rid}] ({len(table) - MAX_TABLE_ROWS} more rows not listed)")
    return lines


def _label(v: Any) -> str:
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return str(v)
