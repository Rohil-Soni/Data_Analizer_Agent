"""Central settings, read from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DATASET = DATA_DIR / "sales_data.xlsx"

DEFAULT_BASE_URL = "http://localhost:3001/v1"
DEFAULT_MODEL = "auto:smart"

load_dotenv(PROJECT_ROOT / ".env")


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = DEFAULT_BASE_URL
    llm_api_key: str | None = None
    llm_model: str = DEFAULT_MODEL
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 2
    llm_context_budget_tokens: int = 24000
    agent_max_steps: int = 8
    agent_max_seconds: float = 180.0
    max_upload_mb: int = 1024
    workspace_dir: Path = PROJECT_ROOT / "workspace"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cache_dir(self) -> Path:
        return self.workspace_dir / "cache"

    def with_overrides(self, **kwargs) -> "Settings":
        return replace(self, **kwargs)

    def snapshot(self) -> dict:
        """Settings without secrets, for session.json."""
        return {
            "llm_base_url": self.llm_base_url,
            "llm_model": self.llm_model,
            "llm_timeout_s": self.llm_timeout_s,
            "llm_max_retries": self.llm_max_retries,
            "llm_context_budget_tokens": self.llm_context_budget_tokens,
            "agent_max_steps": self.agent_max_steps,
            "agent_max_seconds": self.agent_max_seconds,
            "max_upload_mb": self.max_upload_mb,
        }


def get_settings() -> Settings:
    workspace = Path(os.getenv("WORKSPACE_DIR", "workspace").strip() or "workspace")
    if not workspace.is_absolute():
        workspace = PROJECT_ROOT / workspace
    return Settings(
        llm_base_url=(os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL).rstrip("/"),
        llm_api_key=os.getenv("LLM_API_KEY") or None,
        llm_model=os.getenv("LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        llm_timeout_s=_float_env("LLM_TIMEOUT_S", 60.0),
        llm_max_retries=_int_env("LLM_MAX_RETRIES", 2),
        llm_context_budget_tokens=_int_env("LLM_CONTEXT_BUDGET_TOKENS", 24000),
        agent_max_steps=_int_env("AGENT_MAX_STEPS", 8),
        agent_max_seconds=_float_env("AGENT_MAX_SECONDS", 180.0),
        max_upload_mb=_int_env("MAX_UPLOAD_MB", 1024),
        workspace_dir=workspace,
    )
