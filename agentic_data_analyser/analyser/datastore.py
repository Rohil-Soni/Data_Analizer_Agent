"""Named DataFrame store shared by the tools.

The original upload is always called "df". Tools that produce a new table (filter,
aggregate, compare) save it under a new name ("df_1", "df_2", ...) so later tools — and
the LLM — can refer to it. This is how multi-step analyses chain together.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

import pandas as pd

ROOT = "df"


@dataclass
class StoredFrame:
    name: str
    df: pd.DataFrame
    description: str
    parent: str | None = None


class DataStore:
    def __init__(self, df: pd.DataFrame, description: str = "original dataset"):
        self._frames: dict[str, StoredFrame] = {}
        self._counter = 0
        self._frames[ROOT] = StoredFrame(ROOT, df, description)
        self.on_add: Callable[[StoredFrame], None] | None = None  # e.g. persist to the workspace

    def get(self, name: str = ROOT) -> pd.DataFrame:
        return self.entry(name).df

    def entry(self, name: str = ROOT) -> StoredFrame:
        if name not in self._frames:
            available = ", ".join(self._frames)
            raise KeyError(f"Dataset '{name}' does not exist. Available datasets: {available}.")
        return self._frames[name]

    def add(self, df: pd.DataFrame, description: str, parent: str | None = None) -> str:
        self._counter += 1
        name = f"{ROOT}_{self._counter}"
        self._frames[name] = StoredFrame(name, df, description, parent)
        if self.on_add is not None:
            self.on_add(self._frames[name])
        return name

    def fingerprint(self, name: str = ROOT) -> str:
        """Cheap identity of a stored table (shape + column names/dtypes), for cache keys."""
        df = self.get(name)
        sig = "|".join(f"{c}:{t}" for c, t in df.dtypes.items())
        return f"{name}:{df.shape[0]}x{df.shape[1]}:{hashlib.sha1(sig.encode()).hexdigest()[:12]}"

    def names(self) -> list[str]:
        return list(self._frames)

    def __contains__(self, name: str) -> bool:
        return name in self._frames

    def summary(self) -> list[dict]:
        """Short listing for the LLM: name, shape, description."""
        return [
            {
                "name": f.name,
                "rows": int(len(f.df)),
                "columns": [str(c) for c in f.df.columns][:30],
                "description": f.description,
            }
            for f in self._frames.values()
        ]
