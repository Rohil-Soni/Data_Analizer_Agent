"""Deterministic checks on the composed answer (§4.6): numbers, evidence, wording, repetition,
plus arithmetic re-checks of the tool results themselves."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

REL_TOL = 0.005
YEAR_RANGE = (1900, 2100)

# ---------------------------------------------------------------- number extraction


@dataclass
class ExtractedNumber:
    value: float  # signed, fully scaled (e.g. "$1.2M" -> 1_200_000)
    raw: str
    start: int
    end: int
    mantissa: float  # the written number before scaling (1.2)
    scale: float  # 1, 1e3, 1e6, 1e9
    decimals: int
    is_percent: bool
    plain_integer: bool  # no separators, decimals, suffix or % (candidate year / list number)


_SUFFIX = {"k": 1e3, "m": 1e6, "mn": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9, "million": 1e6, "thousand": 1e3}
_NUMBER = re.compile(
    r"""
    (?P<open>\()?                                   # (1,200) accounting negative
    (?P<sign>[-−–+])?                               # sign (hyphen, unicode minus, en dash)
    (?P<cur>[$€£₹])?
    (?P<int>\d{1,3}(?:,\d{3})+|\d+)
    (?:\.(?P<dec>\d+))?
    (?:\s?(?P<suf>billion|million|thousand|bn|mn|[kmb])(?![a-z]))?
    (?P<pct>\s?%|\s?percent\b)?
    (?P<close>\))?
    """,
    re.X | re.I,
)
# things that contain digits but are not quantities
_NOT_NUMBERS = re.compile(
    r"\b\d{4}-\d{2}(?:-\d{2})?(?:[T ]\d{2}:\d{2}(?::\d{2})?)?\b"  # dates 2025-07-01, months 2025-07
    r"|\b\d{4}\s?-?Q[1-4]\b|\bQ[1-4]\s?-?\d{4}\b"  # 2025Q3, Q3 2025
    r"|\b(?:df|r)_?\d+\b"  # dataset / result ids
    r"|\b\d{1,2}:\d{2}\b",  # times
    re.I,
)


def extract_numbers(text: str | None) -> list[ExtractedNumber]:
    if not text:
        return []
    masked = _NOT_NUMBERS.sub(lambda m: " " * len(m.group(0)), text)
    out: list[ExtractedNumber] = []
    for m in _NUMBER.finditer(masked):
        end = m.end()
        sign = m.group("sign")
        prev = masked[m.start("sign") - 1] if sign and m.start("sign") > 0 else " "
        # a hyphen/dash directly after a digit is a range ("60-120"), not a minus
        if sign and (prev.isdigit() or (sign == "–" and prev not in " (")):
            sign = None
            first = m.start("sign") + 1
        else:
            first = m.start()
        before = masked[first - 1] if first > 0 else " "
        # skip digits glued to letters/underscores (Q3, r2, x2, abc123) or to a preceding dot
        if before.isalpha() or before in "_." or (before.isdigit() and first == m.start()):
            continue
        after = masked[end] if end < len(masked) else " "
        if after.isalpha() or after == "_":
            continue
        int_part = m.group("int").replace(",", "")
        dec = m.group("dec") or ""
        mantissa = float(f"{int_part}.{dec}" if dec else int_part)
        suf = m.group("suf")
        scale = _SUFFIX.get(suf.lower(), 1.0) if suf else 1.0
        negative = (sign in ("-", "−", "–")) or bool(m.group("open") and m.group("close"))
        value = (-1 if negative else 1) * mantissa * scale
        is_pct = bool(m.group("pct"))
        raw_start = m.start("sign") if sign else (m.start("cur") if m.group("cur") else m.start("int"))
        raw_end = m.end("pct") if is_pct else (m.end("suf") if suf else m.end("dec") if dec else m.end("int"))
        out.append(
            ExtractedNumber(
                value=value,
                raw=text[raw_start:raw_end].strip(),
                start=raw_start,
                end=raw_end,
                mantissa=mantissa,
                scale=scale,
                decimals=len(dec),
                is_percent=is_pct,
                plain_integer=not dec and not suf and not is_pct and "," not in m.group("int") and not m.group("cur"),
            )
        )
    return out


# ---------------------------------------------------------------- number check


@dataclass
class NumberReport:
    checked: int = 0
    ok: int = 0
    unsupported: list[ExtractedNumber] = field(default_factory=list)

    @property
    def unsupported_raw(self) -> list[str]:
        return [n.raw for n in self.unsupported]


def number_matches(n: ExtractedNumber, fact: float) -> bool:
    """Sign-insensitive (prose carries direction in words like 'fell'), 0.5% relative tolerance,
    or equal after rounding the fact to the written precision; a % may match the fact ×100."""
    written = abs(n.value)
    for f in ([fact, fact * 100] if n.is_percent else [fact]):
        target = abs(f)
        if target == written:
            return True
        if target and abs(written - target) <= REL_TOL * target:
            return True
        unit = target / n.scale
        if round(unit, n.decimals) == n.mantissa and unit >= 0.5 * 10 ** (-n.decimals):
            # "1 million" must not pass for 1.4M: scaled shorthand still needs to be close
            if n.scale == 1 or abs(written - target) <= 0.05 * target:
                return True
    return False


def _is_list_number(text: str, n: ExtractedNumber) -> bool:
    line_start = text.rfind("\n", 0, n.start) + 1
    prefix = text[line_start : n.start].strip()
    after = text[n.end : n.end + 2]
    return n.plain_integer and prefix in ("", "-", "*", "#") and after[:1] in (".", ")") and (after[1:2] in (" ", "") )


def check_numbers(text: str, facts: Any, question: str = "") -> NumberReport:
    """Every number in `text` must match a fact value (§4.6.4)."""
    fact_values = [v.value for v in getattr(facts, "values", facts)]
    question_values = [q.value for q in extract_numbers(question)]
    report = NumberReport()
    for n in extract_numbers(text):
        if n.plain_integer and YEAR_RANGE[0] <= n.mantissa <= YEAR_RANGE[1]:
            continue  # a year
        if _is_list_number(text, n):
            continue
        report.checked += 1
        if any(abs(abs(q) - abs(n.value)) < 1e-9 for q in question_values) or any(
            number_matches(n, f) for f in fact_values
        ):
            report.ok += 1
        else:
            report.unsupported.append(n)
    return report


# ---------------------------------------------------------------- evidence / wording / repetition


def check_evidence(findings: list[dict[str, Any]], results: dict[str, Any]) -> list[str]:
    problems = []
    for i, f in enumerate(findings, 1):
        ev = f.get("evidence") or []
        if not ev:
            problems.append(f"Finding {i} cites no result id.")
            continue
        bad = [e for e in ev if e not in results or not getattr(results[e], "ok", False)]
        if len(bad) == len(ev):
            problems.append(f"Finding {i} cites unknown or failed result(s): {', '.join(map(str, bad))}.")
    return problems


CAUSAL = re.compile(r"\b(because( of)?|caused( by)?|causes|due to|led to|leads to|resulted in|results in|as a result of)\b", re.I)
CAUSAL_CAVEAT = "Statements about why something happened describe an association in the data, not a proven cause."


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9*\-•(\"'])|\n+", text or "")
    return [p.strip() for p in parts if p and p.strip()]


def check_causal_language(text: str, has_driver_result: bool) -> list[str]:
    """Sentences with causal wording; only flagged when no driver (breakdown) result backs them."""
    if has_driver_result:
        return []
    return [s for s in split_sentences(text) if CAUSAL.search(s)]


def check_repetition(text: str) -> tuple[str, bool]:
    """Drop repeated sentences and sentences that repeat an 8-word run seen ≥ 3 times. Returns (text, changed)."""
    if not text:
        return text, False
    paragraphs = text.split("\n")
    seen_sentences: set[str] = set()
    ngram_counts: dict[tuple[str, ...], int] = {}
    changed = False
    out_paragraphs = []
    for para in paragraphs:
        kept = []
        for sent in split_sentences(para) if para.strip() else []:
            key = re.sub(r"\W+", " ", sent.lower()).strip()
            words = key.split()
            grams = [tuple(words[i : i + 8]) for i in range(max(0, len(words) - 7))]
            over = any(ngram_counts.get(g, 0) >= 2 for g in grams)
            if key in seen_sentences or over:
                changed = True
                continue
            seen_sentences.add(key)
            for g in set(grams):
                ngram_counts[g] = ngram_counts.get(g, 0) + 1
            kept.append(sent)
        if kept or not para.strip():
            out_paragraphs.append(" ".join(kept) if para.strip() else para)
    result = "\n".join(out_paragraphs).strip()
    return result, changed


def remove_sentences_with(text: str, raws: Iterable[str]) -> tuple[str, list[str]]:
    """Remove sentences containing any of the unsupported number strings."""
    raws = [r for r in raws if r]
    removed = []
    out_lines = []
    for line in (text or "").split("\n"):
        kept = []
        for sent in split_sentences(line) if line.strip() else []:
            if any(r in sent for r in raws):
                removed.append(sent)
            else:
                kept.append(sent)
        if kept or not line.strip():
            out_lines.append(" ".join(kept) if line.strip() else line)
    return "\n".join(out_lines).strip(), removed


# ---------------------------------------------------------------- arithmetic re-checks


@dataclass
class Recheck:
    result_id: str
    tool: str
    ok: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"result_id": self.result_id, "tool": self.tool, "ok": self.ok, "message": self.message}


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b)) + 0.01


def recheck(result: Any, session: Any = None) -> Recheck | None:
    """Re-verify a result's arithmetic in Python. None when nothing applies to this tool."""
    import pandas as pd

    rid, tool, args, t, data = result.result_id or "?", result.tool, result.args or {}, result.table, result.data or {}
    if not result.ok or t is None:
        return None
    problems: list[str] = []
    if tool == "aggregate":
        metrics = args.get("metrics") or []
        first = metrics[0] if metrics else {}
        fn, col = str(first.get("function", "sum")).lower(), first.get("column")
        out_col = f"{fn}_{col}" if col not in (None, "", "*") else "row_count"
        total_key = f"total_{out_col}"
        if total_key in data and session is not None:
            try:
                src = session.store.get(args.get("dataset") or "df")
                expected = float(len(src)) if out_col == "row_count" else float(src[col].agg(fn))
                if not _close(expected, data[total_key]):
                    problems.append(f"{total_key} {data[total_key]} ≠ source {expected}")
            except Exception as exc:  # column renamed etc.: cannot re-check
                problems.append(f"could not recompute from source ({exc})")
        if not args.get("top_n") and total_key in data and out_col in t.columns and fn in ("sum", "count"):
            if not _close(float(pd.to_numeric(t[out_col]).sum()), data[total_key]):
                problems.append(f"group {out_col} values do not add up to {total_key}")
        if "pct_of_total" in t.columns and not args.get("top_n"):
            s = float(t["pct_of_total"].sum())
            if abs(s - 100) > 0.01:
                problems.append(f"pct_of_total adds up to {s:.4f}, not 100")
    elif tool == "compare_periods":
        a, b, change = data.get("total_a"), data.get("total_b"), data.get("total_change")
        if None not in (a, b, change) and not _close(b - a, change):
            problems.append("total_b − total_a ≠ total_change")
        additive = "share_of_total_change_pct" in t.columns
        if additive and "change" in t.columns and not args.get("top_n") and change is not None:
            if not _close(float(t["change"].sum()), change):
                problems.append("per-group changes do not add up to total_change")
            if change and abs(float(t["share_of_total_change_pct"].sum()) - 100) > 0.01:
                problems.append("shares of the change do not add up to 100%")
    else:
        return None
    if problems:
        return Recheck(rid, tool, False, "; ".join(problems))
    return Recheck(rid, tool, True, "arithmetic re-checked")
