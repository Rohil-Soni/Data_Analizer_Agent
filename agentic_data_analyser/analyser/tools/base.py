"""Shared types for analysis tools: ToolResult, ToolError, Tool and helpers."""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Callable

import numpy as np
import pandas as pd

from analyser.datastore import DataStore

LLM_MAX_ROWS = 25  # rows of a result table sent back to the LLM
UI_MAX_ROWS = 1000  # rows kept for display


class ToolError(ValueError):
    """A problem the caller (usually the LLM) can fix by changing the arguments."""


@dataclass
class ToolResult:
    tool: str
    ok: bool
    summary: str = ""
    table: pd.DataFrame | None = None
    data: dict[str, Any] = field(default_factory=dict)  # key numbers, JSON-safe
    output_dataset: str | None = None
    figure: Any = None  # Plotly figure (Phase 4)
    error: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    result_id: str | None = None  # "r1", "r2", … assigned by the Session
    seconds: float = 0.0

    def to_llm(self, max_rows: int = LLM_MAX_ROWS, offset: int = 0) -> dict[str, Any]:
        """JSON-safe payload returned to the LLM as the function response."""
        head: dict[str, Any] = {"result_id": self.result_id} if self.result_id else {}
        if not self.ok:
            return {**head, "ok": False, "error": self.error}
        out: dict[str, Any] = {**head, "ok": True, "summary": self.summary}
        if self.output_dataset:
            out["output_dataset"] = self.output_dataset
        if self.data:
            out["data"] = jsonable(self.data)
        if self.table is not None:
            t = self.table
            offset = max(0, int(offset))
            out["table"] = {
                "columns": [str(c) for c in t.columns],
                "rows": jsonable(t.iloc[offset : offset + max_rows].to_dict(orient="records")),
                "total_rows": int(len(t)),
            }
            if offset:
                out["table"]["offset"] = offset
            if len(t) > offset + max_rows:
                shown = f"rows {offset + 1}-{offset + max_rows}" if offset else f"the first {max_rows}"
                out["table"]["note"] = f"Only {shown} of {len(t)} rows are shown."
        if self.figure is not None:
            out["chart"] = "A chart was created and will be shown to the user."
        if self.notes:
            out["notes"] = self.notes
        return out


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema (type, description, enum, items, properties, required)
    func: Callable[..., ToolResult]
    needs_context: bool = False  # receives the Session as `context=`
    control: bool = False  # get_result / finish_analysis: no result id, no caching


# ---------------------------------------------------------------- argument helpers


def resolve_column(df: pd.DataFrame, column: str, notes: list[str] | None = None) -> str:
    """Return the real column name; tolerate case/spacing differences; suggest on miss."""
    if not isinstance(column, str) or not column.strip():
        raise ToolError("A column name is required.")
    if column in df.columns:
        return column
    norm = {_norm(c): c for c in df.columns}
    key = _norm(column)
    if key in norm:
        if notes is not None:
            notes.append(f"Interpreted column '{column}' as '{norm[key]}'.")
        return norm[key]
    close = difflib.get_close_matches(column, [str(c) for c in df.columns], n=3, cutoff=0.5)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    raise ToolError(f"Column '{column}' not found.{hint} Available columns: {', '.join(map(str, df.columns))}.")


def resolve_columns(df: pd.DataFrame, columns: list[str] | None, notes: list[str] | None = None) -> list[str]:
    return [resolve_column(df, c, notes) for c in (columns or [])]


def get_frame(store: DataStore, name: str | None) -> pd.DataFrame:
    try:
        return store.get(name or "df")
    except KeyError as exc:
        raise ToolError(str(exc.args[0])) from exc


def require_numeric(df: pd.DataFrame, column: str) -> None:
    if not pd.api.types.is_numeric_dtype(df[column]) or pd.api.types.is_bool_dtype(df[column]):
        raise ToolError(f"Column '{column}' is not numeric (dtype {df[column].dtype}).")


def _norm(name: Any) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


# ---------------------------------------------------------------- JSON safety


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 6)
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, pd.Period):
        return str(obj)
    if obj is pd.NaT or obj is None:
        return None
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return obj if isinstance(obj, str) else str(obj)
