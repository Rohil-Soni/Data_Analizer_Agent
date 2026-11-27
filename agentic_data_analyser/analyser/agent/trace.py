"""Live events for the UI and a JSONL trace of everything that happened for one question."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from analyser.tools.base import jsonable

log = logging.getLogger(__name__)

EVENT_KINDS = (
    "triage", "refusal", "clarify", "plan", "llm_call", "tool_call", "tool_result", "guard",
    "compaction", "validation", "compose", "final", "error",
)


@dataclass
class AgentEvent:
    kind: str
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def __post_init__(self):
        if self.kind not in EVENT_KINDS:
            raise ValueError(f"Unknown event kind '{self.kind}'")

    def to_dict(self) -> dict[str, Any]:
        data = {k: v for k, v in self.data.items() if k != "answer"}
        if "answer" in self.data and hasattr(self.data["answer"], "to_dict"):
            data["answer"] = self.data["answer"].to_dict()
        return {"type": "event", "kind": self.kind, "message": self.message, "data": jsonable(data), "ts": self.ts}


class RunTrace:
    """Collects events and LLM calls; appends each to `<question dir>/trace.jsonl` (best-effort)."""

    def __init__(self, directory: Path | None = None):
        self.directory = Path(directory) if directory else None
        self.path = self.directory / "trace.jsonl" if self.directory else None
        self.events: list[AgentEvent] = []
        self.llm_calls: list[dict[str, Any]] = []
        self.models: list[str] = []
        self.started = time.monotonic()

    def event(self, kind: str, message: str = "", **data: Any) -> AgentEvent:
        ev = AgentEvent(kind, message, data)
        self.events.append(ev)
        self._append(ev.to_dict())
        return ev

    def chat(self, llm: Any, purpose: str, messages: list[dict[str, Any]], **kwargs: Any):
        """Call the LLM and log the request/response (raises whatever the client raises)."""
        started = time.perf_counter()
        record: dict[str, Any] = {
            "type": "llm",
            "purpose": purpose,
            "model_requested": getattr(llm, "model", None),
            "request": {"messages": messages, **{k: v for k, v in kwargs.items() if k != "tools"}},
            "n_tools": len(kwargs.get("tools") or []),
            "request_chars": len(json.dumps(messages, default=str)),
        }
        try:
            resp = llm.chat(messages, **kwargs)
        except Exception as exc:
            record.update(error=f"{type(exc).__name__}: {exc}", latency_ms=(time.perf_counter() - started) * 1000)
            self.llm_calls.append(record)
            self._append(record)
            raise
        body = resp.to_dict()
        record.update(
            response=body,
            x_routed_via=resp.routed_via,
            latency_ms=resp.latency_ms or (time.perf_counter() - started) * 1000,
            usage=resp.usage,
            response_chars=len(json.dumps(body, default=str)),
        )
        self.llm_calls.append(record)
        model = resp.routed_via or resp.model
        if model and model not in self.models:
            self.models.append(model)
        self._append(record)
        return resp

    @property
    def seconds(self) -> float:
        return time.monotonic() - self.started

    def _append(self, record: dict[str, Any]) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(jsonable(record), default=str, ensure_ascii=False) + "\n")
        except Exception as exc:
            log.warning("Trace write failed for %s: %s", self.path, exc)


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
