"""Deterministic texts (§5.5) and suggested questions (§8.1) — no LLM involved."""

from __future__ import annotations

import re
from typing import Any

from analyser.profiling import CATEGORICAL, DATETIME, NUMERIC, DatasetProfile

NO_DATASET = "Upload a CSV, Excel or Parquet file (or attach one to your message) and ask a question about it."
UNREACHABLE = (
    "The AI service isn't reachable at {base_url}. Start freellmapi (see docs/FREELLMAPI_SETUP.md). "
    "You can still explore your data in the Data and Tools tabs."
)
FALLBACK_CAVEAT = "This answer was assembled automatically from the tool results."
GREETING_INTRO = "Hi! I analyse the dataset you've loaded — **{source_name}** ({rows:,} rows). Ask me anything about it, for example:"

_GREETING = re.compile(
    r"^\s*(hi+|hello+|hey+|hiya|yo|good (morning|afternoon|evening)|thanks?( you)?|thank you|thx|cheers|ok(ay)?|"
    r"howdy|greetings)\b[\s!.,?🙂😊👋]*$",
    re.I,
)


def is_greeting(text: str) -> bool:
    return bool(_GREETING.match(text or ""))


def suggested_questions(profile: DatasetProfile | None) -> list[str]:
    """4 deterministic suggestions from the profile."""
    if profile is None:
        return []
    numeric = _top_numeric(profile)
    cats = [c for c in profile.columns if c.role == CATEGORICAL]
    cat = min(cats, key=lambda c: (c.unique, c.name)).name if cats else None
    out = []
    if numeric and profile.columns_by_role(DATETIME):
        out.append(f"How has {numeric} changed over time?")
    if numeric and cat:
        out.append(f"Which {cat} has the highest {numeric}?")
    out.append("Are there any unusual values or data-quality problems?")
    if numeric and len(profile.columns_by_role(NUMERIC)) > 1:
        out.append(f"What is most related to {numeric}?")
    return out[:4]


def _top_numeric(profile: DatasetProfile) -> str | None:
    """The 'headline' numeric column: one named like a money/volume metric, else the largest sum."""
    nums = [c for c in profile.columns if c.role == NUMERIC]
    if not nums:
        return None
    for hint in ("revenue", "sales", "amount", "profit", "total", "price", "value", "cost", "quantity", "units"):
        for c in nums:
            if hint in c.name.lower():
                return c.name
    return max(nums, key=lambda c: abs(c.stats.get("sum") or 0)).name


def refusal_text(profile: DatasetProfile, short_reason: str | None) -> str:
    cols = ", ".join(c.name for c in profile.columns[:4])
    reason = _short_reason(short_reason)
    return (
        f"I can only analyse the dataset you've loaded — **{profile.source_name}** ({profile.n_rows:,} rows; "
        f"columns like {cols}). I can't help with {reason}. Try asking:"
    )


def _short_reason(reason: str | None) -> str:
    r = (reason or "").strip().rstrip(".")
    r = re.sub(r"^(the )?(user|question|message|request)( is| asks| wants)?( about| for| to)?\s*", "", r, flags=re.I)
    r = re.sub(r"^(this|it) (is|asks)( about| for)?\s*", "", r, flags=re.I)
    if not r or len(r) > 120:
        return "that"
    return r[0].lower() + r[1:]


def greeting_text(profile: DatasetProfile) -> str:
    return GREETING_INTRO.format(source_name=profile.source_name, rows=profile.n_rows)


def unreachable_text(base_url: str) -> str:
    return UNREACHABLE.format(base_url=base_url)


def format_preferences(prefs: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in prefs.items())
