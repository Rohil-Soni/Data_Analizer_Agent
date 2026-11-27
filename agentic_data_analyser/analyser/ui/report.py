"""Markdown report of a chat (tables inline, charts as PNG when kaleido is installed)."""

from __future__ import annotations

import importlib.util
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

MAX_REPORT_ROWS = 30


def markdown_table(df: pd.DataFrame, max_rows: int = MAX_REPORT_ROWS) -> str:
    def cell(v: Any) -> str:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return ""
        if isinstance(v, float):
            return f"{v:,.2f}" if abs(v) >= 1 else f"{v:.4g}"
        return str(v).replace("|", "\\|")

    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.head(max_rows).itertuples(index=False):
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    if len(df) > max_rows:
        lines.append(f"\n_{len(df) - max_rows} more rows not shown._")
    return "\n".join(lines)


def chart_reference(session: Any, rid: str) -> str:
    result = session.results.get(rid)
    if result is None or result.figure is None:
        return ""
    if session.dir is not None and importlib.util.find_spec("kaleido"):
        png = Path(session.dir) / "figures" / f"{rid}.png"
        try:
            png.parent.mkdir(parents=True, exist_ok=True)
            result.figure.write_image(str(png))
            return f"![{rid}]({png.as_uri()})"
        except Exception:
            pass
    if session.dir is not None:
        return f"Chart {rid}: `{Path(session.dir) / 'figures' / f'{rid}.json'}` (Plotly JSON)"
    return f"Chart {rid}: {result.summary}"


def build_report(messages: list[dict[str, Any]], source_name: str) -> str:
    out = [f"# Analysis report — {source_name}", f"_Generated {datetime.now():%Y-%m-%d %H:%M}_", ""]
    for m in messages:
        if m["role"] == "user":
            out += [f"## Q: {m['content']}", ""]
            continue
        a, session = m["answer"], m.get("session")
        out += [f"**{a.headline}**", ""]
        if a.answer_md:
            out += [a.answer_md, ""]
        for f in a.findings:
            out.append(f"- {f['text']} _({', '.join(f.get('evidence') or [])})_")
        if a.findings:
            out.append("")
        if session is not None:
            for cid in a.chart_ids:
                ref = chart_reference(session, cid)
                if ref:
                    out += [ref, ""]
            for tid in a.table_ids:
                r = session.results.get(tid)
                if r is not None and r.table is not None:
                    out += [f"Table {tid} — {r.tool}", "", markdown_table(r.table), ""]
        for c in a.caveats:
            out.append(f"> {c}")
        if a.validation:
            v = a.validation
            out += ["", f"_Numbers verified: {v.numbers_ok}/{v.numbers_checked}_"]
        if a.steps:
            out += ["", "<details><summary>How I got this</summary>", ""]
            out += [f"{i}. `{s['tool']}` — {s['summary']}" for i, s in enumerate(a.steps, 1)]
            out += ["", "</details>"]
        out.append("")
    return "\n".join(out)
