"""The final answer object shown by the UI and saved as answer.json."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ValidationReport:
    numbers_checked: int = 0
    numbers_ok: int = 0
    problems: list[str] = field(default_factory=list)  # what was found (before repair/stripping)
    removed: list[str] = field(default_factory=list)  # sentences/findings removed from the answer
    rechecks: list[dict[str, Any]] = field(default_factory=list)
    repaired: bool = False
    fallback: bool = False

    @property
    def all_verified(self) -> bool:
        return self.numbers_ok == self.numbers_checked

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentAnswer:
    headline: str
    answer_md: str = ""
    findings: list[dict[str, Any]] = field(default_factory=list)  # {"text", "evidence": ["r2"]}
    chart_ids: list[str] = field(default_factory=list)
    table_ids: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    follow_ups: list[str] = field(default_factory=list)
    validation: ValidationReport | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)  # tool, args, summary, rows, seconds, ok
    stats: dict[str, Any] = field(default_factory=dict)  # llm_calls, tool_calls, seconds, models
    kind: str = "answer"  # answer | refusal | clarify | greeting | no_dataset | error
    suggestions: list[str] = field(default_factory=list)
    trace_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["validation"] = self.validation.to_dict() if self.validation else None
        return d
