"""Data understanding layer: schema detection, statistics and a data-quality report.

`profile_dataframe(df)` returns a `DatasetProfile` that the UI renders and that
`DatasetProfile.llm_context()` turns into a compact, size-bounded description of the
dataset for the LLM (the LLM never sees raw rows, only this summary).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# Column roles
NUMERIC = "numeric"
CATEGORICAL = "categorical"
DATETIME = "datetime"
BOOLEAN = "boolean"
IDENTIFIER = "identifier"
TEXT = "text"
ROLES = (NUMERIC, CATEGORICAL, DATETIME, BOOLEAN, IDENTIFIER, TEXT)

_BOOL_WORDS = {"true", "false", "yes", "no", "y", "n", "t", "f"}
_ID_HINTS = ("id", "code", "key", "uuid", "number", "no", "sku")
IDENTIFIER_UNIQUE_RATIO = 0.9
LONG_TEXT_CHARS = 50
HIGH_CARDINALITY = 50
MISSING_WARN_PCT = 20.0


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    role: str
    non_null: int
    missing: int
    missing_pct: float
    unique: int
    sample_values: list[Any]
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class QualityIssue:
    severity: str  # "warning" | "info"
    kind: str  # missing_values, duplicate_rows, constant_column, outliers, ...
    message: str
    column: str | None = None


@dataclass
class DatasetProfile:
    n_rows: int
    n_cols: int
    duplicate_rows: int
    memory_mb: float
    columns: list[ColumnProfile]
    issues: list[QualityIssue]
    source_name: str = ""

    def column(self, name: str) -> ColumnProfile:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)

    def columns_by_role(self, role: str) -> list[str]:
        return [c.name for c in self.columns if c.role == role]

    @property
    def roles(self) -> dict[str, str]:
        return {c.name: c.role for c in self.columns}

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))

    def llm_context(self, max_chars: int = 6000) -> str:
        """Compact plain-text description for the LLM, guaranteed <= max_chars."""
        for top_k in (6, 3, 0):
            text = self._render_context(top_k)
            if len(text) <= max_chars:
                return text
        # Still too long (very wide table): truncate column list, keep the header + note
        lines = text.splitlines()
        out, used = [], 0
        for line in lines:
            if used + len(line) + 1 > max_chars - 80:
                out.append(f"... ({self.n_cols} columns total; list truncated)")
                break
            out.append(line)
            used += len(line) + 1
        return "\n".join(out)

    def _render_context(self, top_k: int) -> str:
        head = f"Dataset: {self.source_name} — " if self.source_name else "Dataset: "
        lines = [f"{head}{self.n_rows:,} rows × {self.n_cols} columns", "Columns:"]
        for c in self.columns:
            lines.append("- " + describe_column(c, top_k))
        if self.issues:
            lines.append("Data quality notes:")
            lines.extend(f"- {i.message}" for i in self.issues)
        return "\n".join(lines)


# ---------------------------------------------------------------- public API


def profile_dataframe(df: pd.DataFrame, source_name: str = "") -> DatasetProfile:
    n = len(df)
    columns = [_profile_column(df[col], str(col), n) for col in df.columns]
    duplicate_rows = count_duplicate_rows(df) if n else 0
    profile = DatasetProfile(
        n_rows=n,
        n_cols=df.shape[1],
        duplicate_rows=duplicate_rows,
        memory_mb=round(df.memory_usage(deep=True).sum() / 1_048_576, 2),
        columns=columns,
        issues=[],
        source_name=source_name,
    )
    profile.issues = _quality_issues(df, profile)
    return profile


def count_duplicate_rows(df: pd.DataFrame) -> int:
    """Exact duplicate rows, via row hashes (fast and memory-light on millions of rows)."""
    try:
        return int(pd.util.hash_pandas_object(df, index=False).duplicated().sum())
    except TypeError:  # unhashable cells (lists, dicts)
        return int(df.astype(str).duplicated().sum())


def detect_role(s: pd.Series, name: str = "") -> str:
    """Classify a column as numeric / categorical / datetime / boolean / identifier / text."""
    non_null = s.dropna()
    if pd.api.types.is_bool_dtype(s):
        return BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(s):
        return DATETIME
    if non_null.empty:
        return TEXT
    nunique = non_null.nunique()
    unique_ratio = nunique / len(non_null)
    name_l = name.lower()
    id_hint = any(name_l == h or name_l.endswith(("_" + h, " " + h)) or name_l.startswith(h + "_") for h in _ID_HINTS)

    if pd.api.types.is_numeric_dtype(s):
        if nunique <= 2 and set(non_null.unique()).issubset({0, 1}):
            return BOOLEAN
        is_int = pd.api.types.is_integer_dtype(s) or bool((non_null % 1 == 0).all())
        if is_int and id_hint and unique_ratio >= IDENTIFIER_UNIQUE_RATIO:
            return IDENTIFIER
        return NUMERIC

    as_str = non_null.astype(str).str.strip()
    if nunique <= 2 and set(as_str.str.lower().unique()).issubset(_BOOL_WORDS):
        return BOOLEAN
    if len(non_null) > 20 and unique_ratio >= IDENTIFIER_UNIQUE_RATIO:
        return TEXT if as_str.str.len().mean() > LONG_TEXT_CHARS else IDENTIFIER
    if as_str.str.len().mean() > LONG_TEXT_CHARS:
        return TEXT
    return CATEGORICAL


# ---------------------------------------------------------------- column profiling


def _profile_column(s: pd.Series, name: str, n_rows: int) -> ColumnProfile:
    role = detect_role(s, name)
    non_null = s.dropna()
    missing = int(s.isna().sum())
    samples = [_py(v) for v in non_null.drop_duplicates().head(3).tolist()]
    return ColumnProfile(
        name=name,
        dtype=str(s.dtype),
        role=role,
        non_null=int(len(non_null)),
        missing=missing,
        missing_pct=round(100 * missing / n_rows, 2) if n_rows else 0.0,
        unique=int(non_null.nunique()),
        sample_values=samples,
        stats=_column_stats(non_null, role),
    )


def _column_stats(non_null: pd.Series, role: str) -> dict[str, Any]:
    if non_null.empty:
        return {}
    if role == NUMERIC:
        x = non_null.astype("float64")
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        iqr = q3 - q1
        outliers = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        extreme, log_scale = _extreme_outliers(x)
        return _jsonable(
            {
                "mean": x.mean(),
                "std": x.std(ddof=1) if len(x) > 1 else 0.0,
                "min": x.min(),
                "p25": q1,
                "median": x.median(),
                "p75": q3,
                "max": x.max(),
                "sum": x.sum(),
                "zeros": int((x == 0).sum()),
                "negatives": int((x < 0).sum()),
                "skew": x.skew() if len(x) > 2 else 0.0,
                "outliers_iqr": outliers,
                "extreme_outliers": extreme,
                "outlier_scale": "log" if log_scale else "linear",
            }
        )
    if role in (CATEGORICAL, BOOLEAN):
        vc = non_null.astype(str).value_counts()
        return {
            "top_values": [[str(k), int(v)] for k, v in vc.head(10).items()],
            "top_share_pct": round(100 * vc.iloc[0] / len(non_null), 2),
        }
    if role == DATETIME:
        mn, mx = non_null.min(), non_null.max()
        return {
            "min": mn.isoformat(),
            "max": mx.isoformat(),
            "span_days": int((mx - mn).days),
            "distinct_dates": int(non_null.dt.normalize().nunique()),
            "granularity": _date_granularity(non_null),
        }
    # identifier / text
    lengths = non_null.astype(str).str.len()
    return {"avg_length": round(float(lengths.mean()), 1), "max_length": int(lengths.max())}


def _extreme_outliers(x: pd.Series) -> tuple[int, bool]:
    """Count values beyond 3×IQR. Strictly positive, right-skewed columns (prices,
    revenue) are judged on a log scale so normal long tails are not flagged."""
    log_scale = bool((x > 0).all() and len(x) > 2 and x.skew() > 1)
    y = np.log(x) if log_scale else x
    q1, q3 = y.quantile(0.25), y.quantile(0.75)
    iqr = q3 - q1
    if iqr <= 0:
        return 0, log_scale
    return int(((y < q1 - 3 * iqr) | (y > q3 + 3 * iqr)).sum()), log_scale


def _date_granularity(s: pd.Series) -> str:
    uniq = pd.Series(s.drop_duplicates().sort_values().values)
    if len(uniq) < 3:
        return "unknown"
    if (uniq.dt.normalize() != uniq).any():
        return "sub-daily"
    step = uniq.diff().dt.days.dropna().median()
    if step <= 1:
        return "daily"
    if step <= 7:
        return "weekly"
    if step <= 31:
        return "monthly"
    if step <= 92:
        return "quarterly"
    return "yearly"


# ---------------------------------------------------------------- data quality


def _quality_issues(df: pd.DataFrame, profile: DatasetProfile) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    if profile.duplicate_rows:
        issues.append(
            QualityIssue("warning", "duplicate_rows", f"{profile.duplicate_rows} exact duplicate row(s).")
        )
    for c in profile.columns:
        if c.missing:
            sev = "warning" if c.missing_pct >= MISSING_WARN_PCT else "info"
            issues.append(
                QualityIssue(sev, "missing_values", f"'{c.name}': {c.missing:,} missing ({c.missing_pct}%).", c.name)
            )
        if c.non_null and c.unique == 1:
            issues.append(
                QualityIssue("info", "constant_column", f"'{c.name}' has a single value ({c.sample_values[0]!r}).", c.name)
            )
        if c.non_null == 0:
            issues.append(QualityIssue("warning", "empty_column", f"'{c.name}' is entirely empty.", c.name))
        if c.role == NUMERIC and c.stats.get("extreme_outliers"):
            issues.append(
                QualityIssue(
                    "info",
                    "outliers",
                    f"'{c.name}': {c.stats['extreme_outliers']} extreme value(s) beyond 3×IQR"
                    f"{' (log scale)' if c.stats.get('outlier_scale') == 'log' else ''} "
                    f"(median {_fmt(c.stats['median'])}, max {_fmt(c.stats['max'])}).",
                    c.name,
                )
            )
        if c.role == CATEGORICAL and c.unique > HIGH_CARDINALITY:
            issues.append(
                QualityIssue("info", "high_cardinality", f"'{c.name}' has {c.unique:,} distinct values.", c.name)
            )
        if c.role == CATEGORICAL:
            clashes = _inconsistent_labels(df[c.name])
            if clashes:
                shown = "; ".join(" / ".join(repr(v) for v in grp) for grp in clashes[:3])
                issues.append(
                    QualityIssue(
                        "warning",
                        "inconsistent_labels",
                        f"'{c.name}' has labels differing only by case/spacing: {shown}.",
                        c.name,
                    )
                )
    return issues


def _inconsistent_labels(s: pd.Series) -> list[list[str]]:
    values = pd.Series(s.dropna().astype(str).unique())
    if values.empty:
        return []
    keys = values.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    groups = values.groupby(keys).agg(list)
    return [sorted(g) for g in groups if len(g) > 1]


# ---------------------------------------------------------------- formatting helpers


def describe_column(c: ColumnProfile, top_k: int) -> str:
    miss = f"; {c.missing:,} missing" if c.missing else ""
    st = c.stats
    if c.role == NUMERIC and st:
        return (
            f"{c.name} [numeric] min {_fmt(st['min'])}, median {_fmt(st['median'])}, "
            f"mean {_fmt(st['mean'])}, max {_fmt(st['max'])}, sum {_fmt(st['sum'])}{miss}"
        )
    if c.role in (CATEGORICAL, BOOLEAN) and st:
        vals = ", ".join(f"{v} ({n:,})" for v, n in st["top_values"][:top_k]) if top_k else ""
        more = f" …+{c.unique - top_k} more" if top_k and c.unique > top_k else ""
        return f"{c.name} [{c.role}, {c.unique:,} values]" + (f" {vals}{more}" if vals else "") + miss
    if c.role == DATETIME and st:
        return f"{c.name} [datetime] {st['min'][:10]} → {st['max'][:10]}, {st['granularity']}{miss}"
    example = f" e.g. {c.sample_values[0]!r}" if c.sample_values else ""
    return f"{c.name} [{c.role}, {c.unique:,} distinct]{example}{miss}"


def _fmt(x: Any) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if isinstance(x, (int, np.integer)) or float(x).is_integer():
        return f"{int(x):,}"
    ax = abs(float(x))
    return f"{x:,.2f}" if ax >= 1 else f"{x:.4g}"


def _py(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.isoformat()
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) or isinstance(obj, np.floating):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else round(f, 6)
    return _py(obj)
