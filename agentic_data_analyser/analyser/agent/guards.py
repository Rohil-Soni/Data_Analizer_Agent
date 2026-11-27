"""Loop guards (§4.5): the tool loop can never get stuck."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

STEP_CAP = "step_cap"
NO_PROGRESS = "no_progress"
ERROR_STREAK = "error_streak"
WALL_CLOCK = "wall_clock"
EMPTY_TURNS = "empty_turns"

MAX_ERROR_STREAK = 3
MAX_NO_PROGRESS_TURNS = 2
MAX_EMPTY_TURNS = 2

STOP_NOTES = {
    STEP_CAP: "analysis stopped at the step limit",
    NO_PROGRESS: "analysis stopped: two turns in a row made no progress",
    ERROR_STREAK: "analysis stopped after 3 failed tool calls in a row",
    WALL_CLOCK: "analysis stopped at the time limit",
    EMPTY_TURNS: "analysis stopped: the model returned empty replies",
}


@dataclass
class Guards:
    max_steps: int
    max_seconds: float
    clock: Callable[[], float] = time.monotonic
    steps: int = 0
    error_streak: int = 0
    no_progress_turns: int = 0
    empty_turns: int = 0
    seen: dict[tuple[str, str], str] = field(default_factory=dict)  # (tool, canonical args) -> result id
    started: float = 0.0

    def __post_init__(self):
        self.started = self.clock()

    @property
    def elapsed(self) -> float:
        return self.clock() - self.started

    def out_of_time(self) -> bool:
        return self.elapsed > self.max_seconds

    def steps_left(self) -> bool:
        return self.steps < self.max_steps

    def duplicate_of(self, key: tuple[str, str]) -> str | None:
        return self.seen.get(key)

    def record_result(self, key: tuple[str, str] | None, result_id: str | None, ok: bool, counts_as_step: bool) -> None:
        if counts_as_step:
            self.steps += 1
        if ok:
            self.error_streak = 0
            if key is not None and result_id:
                self.seen[key] = result_id
        else:
            self.error_streak += 1

    def record_failure(self) -> None:
        self.error_streak += 1

    def too_many_errors(self) -> bool:
        return self.error_streak >= MAX_ERROR_STREAK

    def end_turn(self, made_progress: bool) -> bool:
        """Returns True when the no-progress guard trips."""
        self.no_progress_turns = 0 if made_progress else self.no_progress_turns + 1
        return self.no_progress_turns >= MAX_NO_PROGRESS_TURNS

    def empty_turn(self) -> bool:
        """Returns True when the empty-turn guard trips."""
        self.empty_turns += 1
        return self.empty_turns >= MAX_EMPTY_TURNS
