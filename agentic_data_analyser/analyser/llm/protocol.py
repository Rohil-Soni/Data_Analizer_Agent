"""Agent ↔ LLM payload rules (§4.3): small prompts, nothing lost.

The LLM only ever sees the dataset card, a 5-row sample and compact tool results; full
results stay in the Session (and on disk) and can be re-fetched with get_result.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from typing import Any

import pandas as pd

from analyser.llm.client import ToolCall, parse_arguments
from analyser.tools.base import ToolResult, jsonable

CARD_MAX_CHARS = 6000
LLM_RESULT_ROWS = 15
SAMPLE_MAX_COLUMNS = 40
PROTECTED_TOOL_MESSAGES = 2
ERROR_HINT = "Fix the arguments and try again (use column_values to check real values), or try another approach."


def tools_for_openai(declarations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": d["name"], "description": d["description"], "parameters": d["parameters"]},
        }
        for d in declarations
    ]


def build_dataset_card(session: Any) -> str:
    """The dataset description the LLM sees (≤ 6,000 chars), cached per dataset fingerprint."""
    key = session.store.fingerprint("df")
    card = session._card_cache.get(key)
    if card is None:
        card = session.profile.llm_context(max_chars=CARD_MAX_CHARS)
        session._card_cache[key] = card
    return card


def sample_rows_csv(df: pd.DataFrame, n: int = 5, max_cell: int = 40) -> str:
    """First n rows as compact CSV; long cells truncated; column names exact."""
    cols = list(df.columns[:SAMPLE_MAX_COLUMNS])
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([str(c) for c in cols])
    for row in df[cols].head(n).itertuples(index=False):
        writer.writerow([_cell(v, max_cell) for v in row])
    out = buf.getvalue().rstrip("\n")
    if len(df.columns) > len(cols):
        out += f"\n(+{len(df.columns) - len(cols)} more columns not shown)"
    return out


def _cell(v: Any, max_cell: int) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NaT:
        return ""
    if isinstance(v, pd.Timestamp):
        s = v.strftime("%Y-%m-%d") if v == v.normalize() else v.isoformat()
    else:
        s = str(v)
    return s if len(s) <= max_cell else s[: max_cell - 1] + "…"


def compact_tool_message(result: ToolResult, max_rows: int = LLM_RESULT_ROWS) -> str:
    """The tool message content: compact JSON, None dropped, floats at 6 significant figures."""
    if result.ok:
        payload = result.to_llm(max_rows=max_rows)
    else:
        payload = {"ok": False, "error": result.error, "hint": ERROR_HINT}
        if result.result_id:
            payload = {"result_id": result.result_id, **payload}
    payload = {"result_id": payload.pop("result_id", result.result_id), "tool": result.tool, **payload}
    return dumps(payload)


def dumps(obj: Any) -> str:
    return json.dumps(_compact(jsonable(obj)), separators=(",", ":"), ensure_ascii=False)


def _compact(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _compact(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_compact(v) for v in obj]
    if isinstance(obj, float):
        return round_sig(obj)
    return obj


def round_sig(x: float, sig: int = 6) -> float | int:
    if x == 0 or not math.isfinite(x):
        return x
    r = float(f"{x:.{sig}g}")
    return int(r) if r.is_integer() and abs(r) < 1e15 else r


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    return int(len(json.dumps(messages, default=str, separators=(",", ":"))) / 4)


def compact_history(messages: list[dict[str, Any]], budget: int) -> tuple[list[dict[str, Any]], int]:
    """Shrink the oldest tool messages (never the last 2) until the conversation fits `budget` tokens.

    Returns (new messages, number of messages compacted). The full results stay in the Session
    and the model can re-fetch them with get_result.
    """
    out = [dict(m) for m in messages]
    if estimate_tokens(out) <= budget:
        return out, 0
    tool_idx = [i for i, m in enumerate(out) if m.get("role") == "tool"]
    candidates = tool_idx[:-PROTECTED_TOOL_MESSAGES] if len(tool_idx) > PROTECTED_TOOL_MESSAGES else []
    compacted = 0
    for i in candidates:
        content = out[i].get("content") or ""
        try:
            payload = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            payload = {}
        if payload.get("compacted"):
            continue
        stub = {
            "result_id": payload.get("result_id"),
            "tool": payload.get("tool"),
            "summary": payload.get("summary") or payload.get("error"),
            "output_dataset": payload.get("output_dataset"),
            "compacted": True,
            "note": "Details removed to save space; call get_result with this result_id to see them.",
        }
        out[i]["content"] = dumps(stub)
        compacted += 1
        if estimate_tokens(out) <= budget:
            break
    return out, compacted


_FENCE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.S)


def parse_text_tool_calls(content: str | None) -> list[ToolCall]:
    """Tool calls written as text (some free models do this) — strict: JSON objects only.

    Accepts ```json {"name": ..., "arguments": {...}}``` blocks (or a list of them), or a
    reply that is exactly such a JSON object. Prose never parses.
    """
    if not content or not content.strip():
        return []
    blocks = [b.strip() for b in _FENCE.findall(content)]
    stripped = content.strip()
    if not blocks and stripped.startswith(("{", "[")):
        blocks = [stripped]
    calls: list[ToolCall] = []
    for block in blocks:
        try:
            obj = json.loads(block)
        except (json.JSONDecodeError, ValueError):
            continue
        items = obj if isinstance(obj, list) else [obj]
        for item in items:
            call = _text_call(item, len(calls))
            if call is not None:
                calls.append(call)
    return calls


def _text_call(item: Any, index: int) -> ToolCall | None:
    if not isinstance(item, dict):
        return None
    if isinstance(item.get("function"), dict):  # {"function": {"name":..., "arguments":...}}
        item = item["function"]
    name = item.get("name") or item.get("tool")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        return None
    raw = item.get("arguments", item.get("args", item.get("parameters", {})))
    raw_text = raw if isinstance(raw, str) else json.dumps(raw)
    args, err = parse_arguments(raw)
    return ToolCall(id=f"text_call_{index + 1}", name=name, arguments=args, raw_arguments=raw_text, parse_error=err)


def canonical_args(args: dict[str, Any] | None) -> str:
    """Order-independent JSON of tool arguments (for caching and duplicate detection)."""
    return json.dumps(args or {}, sort_keys=True, separators=(",", ":"), default=str)
