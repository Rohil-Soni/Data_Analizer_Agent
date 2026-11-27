"""One analysis session: the loaded dataset, every derived table and tool result, saved to disk.

Layout under `<workspace>/<session_id>/` (writing is best-effort; a failed write is logged
and never breaks the run):

    session.json                    source file, sheet, created_at, settings snapshot
    datasets/df.parquet, df_1...    every DataStore frame, written on add()
    results/r1.json (+ r1.parquet)  ToolResult.to_llm(max_rows=1000) + args + timing (+ full table)
    figures/r4.json                 plotly fig.to_json()
    questions/<n>/trace.jsonl       written by agent.trace.RunTrace
    questions/<n>/answer.json
"""

from __future__ import annotations

import json
import logging
import secrets
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from analyser.config import Settings, get_settings
from analyser.datastore import DataStore, StoredFrame
from analyser.ingestion import LoadResult
from analyser.profiling import DatasetProfile, profile_dataframe
from analyser.tools.base import ToolResult, jsonable
from analyser.tools.registry import TOOLS, run_tool

log = logging.getLogger(__name__)

PERSIST_ROOT_MAX_ROWS = 1_000_000  # bigger uploads are referenced (cache file) instead of copied
RESULT_JSON_ROWS = 1000


def new_session_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)


class Session:
    def __init__(
        self,
        df: pd.DataFrame,
        source_name: str,
        settings: Settings | None = None,
        workspace: str | Path | None = None,
        profile: DatasetProfile | None = None,
        sheet_name: str | None = None,
        source_path: str | None = None,
        cache_path: str | None = None,
        load_notes: list[str] | None = None,
        persist: bool = True,
    ):
        self.settings = settings or get_settings()
        self.source_name = source_name
        self.sheet_name = sheet_name
        self.source_path = source_path
        self.cache_path = cache_path
        self.load_notes = list(load_notes or [])
        self.session_id = new_session_id()
        self.created_at = datetime.now(timezone.utc).isoformat()
        root = Path(workspace) if workspace is not None else Path(self.settings.workspace_dir)
        self.dir: Path | None = root / self.session_id if persist else None
        self.store = DataStore(df)
        self._profile = profile
        self.profile_seconds: float | None = None
        self.results: dict[str, ToolResult] = {}
        self._result_counter = 0
        self._question_counter = 0
        self._cache: dict[tuple[str, str, str], str] = {}  # (tool, canonical args, fingerprint) -> result id
        self._card_cache: dict[str, str] = {}  # dataset fingerprint -> dataset card
        self.store.on_add = self._persist_dataset
        self._write_session_json()
        self._persist_dataset(self.store.entry("df"))

    # ------------------------------------------------------------ construction

    @classmethod
    def from_load_result(
        cls,
        result: LoadResult,
        settings: Settings | None = None,
        workspace: str | Path | None = None,
        profile: DatasetProfile | None = None,
        persist: bool = True,
    ) -> "Session":
        label = result.source_name + (f" › {result.sheet_name}" if result.sheet_name else "")
        return cls(
            result.df,
            label,
            settings=settings,
            workspace=workspace,
            profile=profile,
            sheet_name=result.sheet_name,
            source_path=result.source_path,
            cache_path=result.cache_path,
            load_notes=result.warnings,
            persist=persist,
        )

    # ------------------------------------------------------------ data

    @property
    def df(self) -> pd.DataFrame:
        return self.store.get("df")

    @property
    def profile(self) -> DatasetProfile:
        if self._profile is None:
            started = time.perf_counter()
            self._profile = profile_dataframe(self.df, self.source_name)
            self.profile_seconds = time.perf_counter() - started
        return self._profile

    # ------------------------------------------------------------ results

    def next_result_id(self) -> str:
        """Session-wide ids r1, r2, … (never reused, so workspace files never collide)."""
        self._result_counter += 1
        return f"r{self._result_counter}"

    def new_question(self) -> int:
        self._question_counter += 1
        return self._question_counter

    def question_dir(self, n: int) -> Path | None:
        return self.dir / "questions" / str(n) if self.dir else None

    def run_tool(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        """Run a registry tool on this session's data: assigns a result id, caches, persists. Never raises."""
        from analyser.llm.protocol import canonical_args  # local import: protocol imports session types

        args = dict(args or {})
        tool = TOOLS.get(name)
        if tool is not None and tool.control:
            return run_tool(name, args, self.store, context=self)

        dataset = args.get("dataset") or "df"
        try:
            fingerprint = self.store.fingerprint(dataset)
        except KeyError:
            fingerprint = f"{dataset}:missing"
        key = (name, canonical_args({k: v for k, v in args.items() if v is not None}), fingerprint)
        cached_id = self._cache.get(key)
        if cached_id is not None:
            cached = self.results[cached_id]
            return replace(cached, notes=list(cached.notes) + [f"Same call as {cached_id}; reused its result."])

        started = time.perf_counter()
        result = run_tool(name, args, self.store, context=self)
        result.seconds = time.perf_counter() - started
        result.result_id = self.next_result_id()
        self.results[result.result_id] = result
        if result.ok:
            self._cache[key] = result.result_id
        self._persist_result(result)
        return result

    def ok_results(self, ids: list[str] | None = None) -> list[ToolResult]:
        ids = list(self.results) if ids is None else ids
        return [self.results[i] for i in ids if i in self.results and self.results[i].ok]

    # ------------------------------------------------------------ persistence (best-effort)

    def _write(self, rel: str, writer) -> None:
        if self.dir is None:
            return
        path = self.dir / rel
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            writer(path)
        except Exception as exc:
            log.warning("Workspace write failed for %s: %s", path, exc)

    def _write_session_json(self) -> None:
        info = {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "source_name": self.source_name,
            "sheet_name": self.sheet_name,
            "source_path": self.source_path,
            "cache_path": self.cache_path,
            "rows": int(len(self.df)),
            "columns": [str(c) for c in self.df.columns],
            "load_notes": self.load_notes,
            "settings": self.settings.snapshot(),
        }
        self._write("session.json", lambda p: p.write_text(json.dumps(info, indent=2, default=str)))

    def _persist_dataset(self, frame: StoredFrame) -> None:
        if frame.name == "df" and len(frame.df) > PERSIST_ROOT_MAX_ROWS and self.cache_path:
            ref = {"name": "df", "cache_path": self.cache_path, "rows": int(len(frame.df))}
            self._write("datasets/df.ref.json", lambda p: p.write_text(json.dumps(ref)))
            return
        self._write(f"datasets/{frame.name}.parquet", lambda p: _to_parquet(frame.df, p))

    def _persist_result(self, result: ToolResult) -> None:
        rid = result.result_id
        payload = {
            "result_id": rid,
            "tool": result.tool,
            "args": jsonable(result.args),
            "seconds": round(result.seconds, 4),
            "payload": result.to_llm(max_rows=RESULT_JSON_ROWS),
            "notes": result.notes,
        }
        self._write(f"results/{rid}.json", lambda p: p.write_text(json.dumps(payload, default=str, indent=1)))
        if result.table is not None:
            self._write(f"results/{rid}.parquet", lambda p: _to_parquet(result.table, p))
        if result.figure is not None:
            self._write(f"figures/{rid}.json", lambda p: p.write_text(result.figure.to_json()))

    def save_answer(self, n: int, answer: dict) -> None:
        self._write(f"questions/{n}/answer.json", lambda p: p.write_text(json.dumps(answer, default=str, indent=1)))


def _to_parquet(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    out.columns = [str(c) for c in out.columns]
    for c in out.columns:  # mixed-type object columns cannot be written as-is
        if out[c].dtype == object:
            out[c] = out[c].map(lambda v: v if v is None or isinstance(v, str) or v != v else str(v))
    out.to_parquet(path, index=False)
