"""Central configuration, loaded from environment / .env.

Nothing here requires an LLM key: data loading, embedding and indexing all work
with the provider left blank. The baseline agent and eval runner check for a
provider at call time and fail with a clear message if one is needed but absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root = two levels up from this file (src/analyst/config.py).
ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM provider: empty string means "no LLM configured".
    llm_provider: Literal["", "anthropic", "openai"] = ""
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    anthropic_model: str = "claude-haiku-4-5"
    openai_model: str = "gpt-4o-mini"

    # Retrieval / storage.
    embed_model: str = "BAAI/bge-small-en-v1.5"
    qdrant_url: str = "http://localhost:6333"
    # If set, use Qdrant's embedded (in-process) mode with files at this path instead of
    # the server at qdrant_url. Same client API and collection layout either way.
    qdrant_path: str = ""
    warehouse_path: Path = Field(default=ROOT / "data" / "warehouse" / "tpcds.duckdb")

    llm_cache_dir: Path = Field(default=ROOT / ".cache" / "llm")

    def resolved_warehouse_path(self) -> Path:
        p = Path(self.warehouse_path)
        return p if p.is_absolute() else ROOT / p

    def resolved_qdrant_path(self) -> Path | None:
        if not self.qdrant_path:
            return None
        p = Path(self.qdrant_path)
        return p if p.is_absolute() else ROOT / p

    def resolved_cache_dir(self) -> Path:
        p = Path(self.llm_cache_dir)
        return p if p.is_absolute() else ROOT / p

    @property
    def has_llm(self) -> bool:
        if self.llm_provider == "anthropic":
            return bool(self.anthropic_api_key)
        if self.llm_provider == "openai":
            return bool(self.openai_api_key)
        return False


settings = Settings()
