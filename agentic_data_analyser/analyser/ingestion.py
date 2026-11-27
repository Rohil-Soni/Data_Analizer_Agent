"""Data ingestion layer: load CSV/XLSX/Parquet into a clean pandas DataFrame.

Responsibilities:
  * accept raw bytes (Streamlit upload) or a path (`load_path`, which reads straight from disk)
  * validate size, extension, emptiness and available memory
  * clean headers (blank -> column_N, duplicates -> name_2, whitespace stripped)
  * drop fully-empty rows/columns
  * coerce text columns that are really numbers ("$1,200", "15%") or dates
  * for large files: pyarrow CSV engine, dtype downcasting, category conversion, Parquet cache

All user-facing problems raise IngestionError with a readable message.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import logging
import re
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xlsm", ".parquet"}
CSV_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")
COERCE_THRESHOLD = 0.9  # share of non-null values that must parse for a column to be converted
COERCE_SAMPLE = 50_000  # type detection looks at up to this many non-null values
DEFAULT_MAX_BYTES = 1024 * 1024 * 1024
FAST_CSV_BYTES = 20 * 1024 * 1024  # CSVs at least this big use the pyarrow engine
OPTIMIZE_MIN_ROWS = 100_000  # downcast / categorise only tables at least this long
MAX_ROWS = 10_000_000
MAX_RAM_SHARE = 0.5  # refuse files whose estimated in-memory size exceeds this share of free RAM
BIG_XLSX_BYTES = 100 * 1024 * 1024
CATEGORY_MAX_DISTINCT = 50_000
CACHE_VERSION = "1"
# rough in-memory size per byte on disk, used by the memory guard
_MEMORY_FACTOR = {".csv": 2.5, ".xlsx": 8.0, ".xlsm": 8.0, ".parquet": 6.0}

_NUMERIC_JUNK = re.compile(r"[,\s$€£₹%]")
_PERCENT = re.compile(r"%\s*$")


class IngestionError(ValueError):
    """Raised when a file cannot be turned into a usable DataFrame."""


@dataclass
class LoadResult:
    df: pd.DataFrame
    source_name: str
    sheet_name: str | None = None
    sheet_names: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    load_seconds: float = 0.0
    file_bytes: int = 0
    cache_path: str | None = None
    source_path: str | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.df.shape


# ---------------------------------------------------------------- public API


def load_file(
    source: bytes | str | Path,
    filename: str | None = None,
    sheet_name: str | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> LoadResult:
    """Load a CSV, Excel or Parquet file into a cleaned DataFrame.

    `source` is raw bytes (then `filename` is required, for the extension) or a path.
    For Excel files, `sheet_name=None` picks the first non-empty sheet.
    """
    if not isinstance(source, (bytes, bytearray)):
        return load_path(source, sheet_name=sheet_name, max_bytes=max_bytes, cache_dir=None, filename=filename)
    if not filename:
        raise IngestionError("A filename is required when loading from bytes.")
    data = bytes(source)
    return _load(data, filename, len(data), sheet_name, max_bytes)


def load_path(
    path: str | Path,
    sheet_name: str | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    cache_dir: str | Path | None = None,
    filename: str | None = None,
) -> LoadResult:
    """Load a file straight from disk (no browser upload, no second copy in memory).

    With `cache_dir`, the cleaned table is saved as `<cache_dir>/<sha1>.parquet` and
    reloading the same file (same bytes, same sheet) reads that cache instead.
    """
    path = Path(str(path).strip().strip('"').strip("'")).expanduser()
    if not path.is_file():
        raise IngestionError(f"File not found: {path}")
    name = filename or path.name
    size = path.stat().st_size
    _check_extension(name)
    cache_file = None
    if cache_dir is not None and size:
        cache_file = Path(cache_dir) / f"{_file_digest(path, sheet_name)}.parquet"
        if cache_file.is_file():
            started = time.perf_counter()
            try:
                df = pd.read_parquet(cache_file)
                return LoadResult(
                    df=df,
                    source_name=name,
                    sheet_name=sheet_name,
                    warnings=["Loaded from the Parquet cache (same file as before)."],
                    load_seconds=time.perf_counter() - started,
                    file_bytes=size,
                    cache_path=str(cache_file),
                    source_path=str(path),
                )
            except Exception as exc:  # a broken cache file is not the user's problem
                log.warning("Ignoring unreadable cache %s: %s", cache_file, exc)
    result = _load(path, name, size, sheet_name, max_bytes)
    result.source_path = str(path)
    if cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            result.df.to_parquet(cache_file, index=False)
            result.cache_path = str(cache_file)
        except Exception as exc:  # caching is best-effort
            log.warning("Could not write cache %s: %s", cache_file, exc)
    return result


def _load(src: bytes | Path, name: str, size: int, sheet_name: str | None, max_bytes: int) -> LoadResult:
    started = time.perf_counter()
    ext = _check_extension(name)
    if size == 0:
        raise IngestionError("The file is empty.")
    if size > max_bytes:
        raise IngestionError(
            f"The file is {size / 1_048_576:.1f} MB; the limit is {max_bytes / 1_048_576:.0f} MB."
        )
    check_memory(size, ext)

    notes: list[str] = []
    sheets: list[str] = []
    chosen_sheet: str | None = None
    if ext == ".csv":
        raw = _read_csv(src, size, notes)
    elif ext == ".parquet":
        raw = _read_parquet(src)
    else:
        if size > BIG_XLSX_BYTES:
            notes.append("Large Excel files load slowly; CSV or Parquet is much faster for this size.")
        raw, chosen_sheet, sheets = _read_excel(src, sheet_name, notes)

    if len(raw) > MAX_ROWS:
        raise IngestionError(
            f"The file has {len(raw):,} rows; the limit is {MAX_ROWS:,}. "
            "Please sample or filter it before loading (e.g. one year or one region)."
        )
    df = clean_dataframe(raw, notes)
    if len(df) >= OPTIMIZE_MIN_ROWS:
        df, opt_notes = optimize_dtypes(df)
        notes.extend(opt_notes)
    return LoadResult(
        df=df,
        source_name=name,
        sheet_name=chosen_sheet,
        sheet_names=sheets,
        warnings=notes,
        load_seconds=time.perf_counter() - started,
        file_bytes=size,
    )


def check_memory(size_bytes: int, ext: str, available: int | None = None) -> None:
    """Refuse files that would not fit comfortably in free RAM."""
    if available is None:
        try:
            import psutil

            available = int(psutil.virtual_memory().available)
        except Exception:  # psutil missing or unsupported platform: skip the guard
            return
    needed = size_bytes * _MEMORY_FACTOR.get(ext, 3.0)
    if needed > MAX_RAM_SHARE * available:
        raise IngestionError(
            f"This file needs about {needed / 1_073_741_824:.1f} GB of memory but only "
            f"{available / 1_073_741_824:.1f} GB is free. Please sample or filter it upstream, "
            "or close other programs."
        )


def optimize_dtypes(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Downcast integer columns and turn repetitive text columns into `category`.

    Floats stay float64 so sums stay exact enough for validation.
    """
    out = df.copy()
    ints = cats = 0
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_integer_dtype(s) and not pd.api.types.is_bool_dtype(s):
            down = pd.to_numeric(s, downcast="integer")
            if down.dtype != s.dtype:
                out[col] = down
                ints += 1
        elif _is_text(s):
            n = int(s.notna().sum())
            if not n:
                continue
            distinct = int(s.nunique(dropna=True))
            if distinct < 0.5 * n and distinct < CATEGORY_MAX_DISTINCT:
                out[col] = s.astype("category")
                cats += 1
    notes = []
    if ints or cats:
        notes.append(
            f"Optimised memory: {ints} integer column(s) downcast, {cats} text column(s) stored as categories."
        )
    return out, notes


def clean_dataframe(raw: pd.DataFrame, notes: list[str] | None = None) -> pd.DataFrame:
    """Header cleanup, empty row/column removal and type coercion."""
    notes = notes if notes is not None else []
    df = raw.copy()
    df.columns = _clean_headers([str(c) if not _is_blank_header(c) else "" for c in df.columns], notes)

    before_rows, before_cols = df.shape
    df = df.dropna(how="all")
    if df.shape[0] == 0:
        raise IngestionError("The file has a header but no data rows.")
    df = df.dropna(axis=1, how="all")
    dropped_rows, dropped_cols = before_rows - df.shape[0], before_cols - df.shape[1]
    if dropped_rows:
        notes.append(f"Dropped {dropped_rows} completely empty row(s).")
    if dropped_cols:
        notes.append(f"Dropped {dropped_cols} completely empty column(s).")

    if df.shape[1] == 0:
        raise IngestionError("No columns with data were found.")
    if df.shape[0] == 0:
        raise IngestionError("The file has a header but no data rows.")

    for col in df.columns:
        converted, kind, noteworthy = _coerce_column(df[col])
        if kind:
            df[col] = converted
            if noteworthy:
                notes.append(f"Converted column '{col}' to {kind}.")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- readers


def _check_extension(name: str) -> str:
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestionError(
            f"Unsupported file type '{ext or '(none)'}'. Please upload a CSV, Excel (.xlsx) or Parquet file."
        )
    return ext


def _file_digest(path: Path, sheet_name: str | None) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    h.update(f"|sheet={sheet_name}|v={CACHE_VERSION}".encode())
    return h.hexdigest()


def _as_bytes(src: bytes | Path) -> bytes:
    return src if isinstance(src, bytes) else Path(src).read_bytes()


def _as_buffer(src: bytes | Path):
    return io.BytesIO(src) if isinstance(src, bytes) else src


def _read_parquet(src: bytes | Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(_as_buffer(src))
    except Exception as exc:
        raise IngestionError(f"Could not read the Parquet file: {exc}") from exc


def _read_csv(src: bytes | Path, size: int, notes: list[str]) -> pd.DataFrame:
    if size >= FAST_CSV_BYTES:
        try:
            return _read_csv_fast(src, notes)
        except IngestionError:
            raise
        except Exception as exc:  # odd separator / encoding / ragged rows: use the careful reader
            log.info("pyarrow CSV reader failed (%s); falling back to the python engine", exc)
            notes.append("The fast CSV reader could not parse this file; used the standard reader.")
    return _read_csv_text(_as_bytes(src), notes)


def _read_csv_fast(src: bytes | Path, notes: list[str]) -> pd.DataFrame:
    """pyarrow engine with the header read by the csv module (keeps blank/duplicate handling)."""
    if isinstance(src, bytes):
        head = src[: 1 << 20]
    else:
        with Path(src).open("rb") as fh:
            head = fh.read(1 << 20)
    cut = head.rfind(b"\n")
    head = head[: cut + 1] if cut > 0 else head
    enc, text = _decode(head)
    if not text.strip():
        raise IngestionError("The file is empty or could not be decoded as text.")
    sep = _sniff_separator(text, notes)
    first_line = text.lstrip("\ufeff").splitlines()[0]
    header = next(csv.reader([first_line], delimiter=sep))
    names = _clean_headers(["" if _is_blank_header(h) else str(h).strip() for h in header], notes)
    if enc not in ("utf-8", "utf-8-sig"):
        notes.append(f"File was not UTF-8; decoded as {enc}.")
    df = pd.read_csv(
        _as_buffer(src),
        engine="pyarrow",
        sep=sep,
        header=None,
        names=names,
        skiprows=1,
        encoding="utf-8" if enc == "utf-8-sig" else enc,
    )
    if df.empty:
        raise IngestionError("The file has a header but no data rows.")
    return df


def _decode(data: bytes) -> tuple[str, str]:
    for enc in CSV_ENCODINGS:
        try:
            return enc, data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise IngestionError("The file could not be decoded as text.")


def _sniff_separator(text: str, notes: list[str]) -> str:
    sep = ","
    try:
        sep = csv.Sniffer().sniff(text[:65536], delimiters=",;\t|").delimiter
    except csv.Error:
        pass
    if sep != ",":
        shown = "tab" if sep == "\t" else repr(sep)
        notes.append(f"Detected {shown} as the column separator.")
    return sep


def _read_csv_text(data: bytes, notes: list[str]) -> pd.DataFrame:
    text = None
    for enc in CSV_ENCODINGS:
        try:
            text = data.decode(enc)
            if enc not in ("utf-8", "utf-8-sig"):
                notes.append(f"File was not UTF-8; decoded as {enc}.")
            break
        except UnicodeDecodeError:
            continue
    if text is None or not text.strip():
        raise IngestionError("The file is empty or could not be decoded as text.")

    sep = _sniff_separator(text, notes)

    # header=None + dtype=str: duplicate/blank headers reach our own cleaner untouched,
    # and clean_dataframe() does all type inference in one place.
    try:
        body = pd.read_csv(io.StringIO(text), sep=sep, header=None, dtype=str, skipinitialspace=True)
    except pd.errors.EmptyDataError as exc:
        raise IngestionError("The file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise IngestionError(f"Could not parse the CSV: {exc}") from exc
    if body.empty:
        raise IngestionError("The file is empty.")
    header = body.iloc[0].tolist()
    df = body.iloc[1:].reset_index(drop=True)
    df.columns = ["" if _is_blank_header(h) else str(h) for h in header]
    return df


def _excel_engine() -> str:
    return "calamine" if importlib.util.find_spec("python_calamine") else "openpyxl"


def _read_excel(src: bytes | Path, sheet_name: str | None, notes: list[str]) -> tuple[pd.DataFrame, str, list[str]]:
    try:
        book = pd.ExcelFile(_as_buffer(src), engine=_excel_engine())
    except Exception as exc:  # openpyxl raises several unrelated types for corrupt files
        raise IngestionError(f"Could not open the Excel file: {exc}") from exc
    sheets = list(book.sheet_names)
    if not sheets:
        raise IngestionError("The workbook has no sheets.")
    if sheet_name is not None and sheet_name not in sheets:
        raise IngestionError(f"Sheet '{sheet_name}' not found. Available: {', '.join(sheets)}")

    candidates = [sheet_name] if sheet_name else sheets
    for name in candidates:
        raw = pd.read_excel(book, sheet_name=name, header=None)
        raw = raw.dropna(how="all").dropna(axis=1, how="all")
        if raw.empty:
            continue
        header = raw.iloc[0].tolist()
        df = raw.iloc[1:].reset_index(drop=True)
        df.columns = ["" if _is_blank_header(h) else str(h) for h in header]
        df = df.infer_objects()
        if len(sheets) > 1 and sheet_name is None:
            notes.append(f"Workbook has {len(sheets)} sheets; loaded '{name}'. Pick another sheet to change.")
        return df, name, sheets
    raise IngestionError("The file is empty." if sheet_name is None else f"Sheet '{sheet_name}' is empty.")


# ---------------------------------------------------------------- cleaning helpers


def _is_blank_header(h) -> bool:
    if h is None:
        return True
    try:
        if pd.isna(h):
            return True
    except (TypeError, ValueError):
        pass
    s = str(h).strip()
    return s == "" or s.lower().startswith("unnamed:")


def _clean_headers(headers: list[str], notes: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: dict[str, int] = {}
    blanks = dupes = 0
    for i, h in enumerate(headers):
        name = re.sub(r"\s+", " ", str(h)).strip()
        if not name:
            name = f"column_{i + 1}"
            blanks += 1
        base = name
        if base in seen:
            seen[base] += 1
            name = f"{base}_{seen[base]}"
            while name in seen:
                seen[base] += 1
                name = f"{base}_{seen[base]}"
            dupes += 1
        seen.setdefault(name, 1)
        cleaned.append(name)
    if blanks:
        notes.append(f"Named {blanks} blank header(s) as column_N.")
    if dupes:
        notes.append(f"Renamed {dupes} duplicate header(s) with a numeric suffix.")
    return cleaned


def _is_text(s: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def _coerce_column(s: pd.Series) -> tuple[pd.Series, str | None, bool]:
    """If a text column is really numeric or datetime, convert it.

    The target type is decided from up to COERCE_SAMPLE non-null values; only then is the
    full column converted once (so 5M obvious text values are never regex-parsed).

    Returns (series, kind, noteworthy). kind is None when nothing changed. noteworthy is
    True when the conversion did something a user should know about (stripped symbols,
    rescaled percentages, or turned unparseable values into blanks).
    """
    if not _is_text(s):
        return s, None, False
    non_null = s.dropna()
    sampled = len(non_null) > COERCE_SAMPLE
    sample = non_null.sample(COERCE_SAMPLE, random_state=0) if sampled else non_null
    as_str = _stripped(sample)
    if as_str.empty:
        return s, None, False

    # Numeric (allow currency symbols, thousands separators, trailing %, (1,200) negatives)
    nums, cleaned = _parse_numbers(as_str)
    if nums.notna().mean() >= COERCE_THRESHOLD:
        if sampled:
            as_str = _stripped(non_null)
            nums, cleaned = _parse_numbers(as_str)
        lost = int(nums.isna().sum())
        stripped = bool((cleaned != as_str).any())
        full = pd.Series(float("nan"), index=s.index, dtype="float64")
        full.loc[nums.index] = nums.astype("float64")
        if as_str.str.contains(_PERCENT).mean() >= COERCE_THRESHOLD:
            return full / 100.0, "numeric (percent -> fraction)", True
        kind = "numeric"
        if lost:
            kind += f" ({lost} unparseable value(s) set to blank)"
        if full.notna().all() and (full % 1 == 0).all():
            return full.astype("int64"), kind.replace("numeric", "integer", 1), stripped or bool(lost)
        return full, kind, stripped or bool(lost)

    # Datetime: only try if values look date-like (contain a digit and a separator)
    looks_datey = (
        as_str.str.contains(r"\d").mean() >= COERCE_THRESHOLD
        and as_str.str.contains(r"[-/:. ]").mean() >= COERCE_THRESHOLD
    )
    if looks_datey:
        dates = _parse_dates(as_str)
        if dates.notna().mean() >= COERCE_THRESHOLD:
            if sampled:
                as_str = _stripped(non_null)
                dates = _parse_dates(as_str)
            try:
                full = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
                full.loc[dates.index] = dates.astype("datetime64[ns]")
            except (TypeError, ValueError):  # e.g. mixed time zones: leave as text
                return s, None, False
            lost = int(dates.isna().sum())
            kind = "datetime" + (f" ({lost} unparseable value(s) set to blank)" if lost else "")
            return full, kind, bool(lost)
    return s, None, False


def _stripped(values: pd.Series) -> pd.Series:
    out = values.astype(str).str.strip()
    return out[out != ""]


def _parse_numbers(as_str: pd.Series) -> tuple[pd.Series, pd.Series]:
    cleaned = as_str.str.replace(_NUMERIC_JUNK, "", regex=True)
    cleaned = cleaned.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    return pd.to_numeric(cleaned, errors="coerce"), cleaned


def _parse_dates(as_str: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(as_str, errors="coerce", format="mixed")
