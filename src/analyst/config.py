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

    # LLM provider: empty string means "no LLM configured". Both providers are open-weight
    # models reached through the OpenAI-compatible chat API.
    llm_provider: Literal["", "ollama", "groq", "vllm"] = ""
    # Local: Ollama on this machine (no key, no cost).
    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    ollama_model: str = "qwen2.5-coder:7b"
    # Hosted: Groq free tier.
    vllm_api_key: str | None = None  # the key the vLLM server on Modal requires
    # vLLM (training/modal_app.py): the base model for every role, the fine-tuned adapter
    # for the SQL analyst.
    vllm_base_url: str = ""
    vllm_model: str = "base"
    vllm_sql_model: str = "sql"
    # Hosted demo switches: no review search (the review data is for research use), and
    # a cap on questions per UTC day so public visitors cannot run up GPU cost (0: none).
    reviews_enabled: bool = True
    demo_daily_questions: int = 0
    demo_counter_dict: str = ""  # a Modal Dict name to keep the count across restarts
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    # Client-side cap on uncached requests per minute (0 = no cap). Free tiers are tight.
    llm_requests_per_minute: int = 0

    # Retrieval / storage.
    embed_model: str = "BAAI/bge-small-en-v1.5"
    qdrant_url: str = "http://localhost:6333"
    # If set, use Qdrant's embedded (in-process) mode with files at this path instead of
    # the server at qdrant_url. Same client API and collection layout either way.
    qdrant_path: str = ""
    warehouse_path: Path = Field(default=ROOT / "data" / "warehouse" / "tpcds.duckdb")

    llm_cache_dir: Path = Field(default=ROOT / ".cache" / "llm")

    # Tracing: send spans to a Phoenix UI at this address (empty = tracing off).
    phoenix_collector_endpoint: str = ""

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
        if self.llm_provider == "ollama":
            return True
        if self.llm_provider == "vllm":
            return bool(self.vllm_base_url)
        if self.llm_provider == "groq":
            return bool(self.groq_api_key)
        return False

    def llm_endpoint(self) -> tuple[str, str, str]:
        """(base_url, api_key, model) for the configured provider."""
        if self.llm_provider == "ollama":
            return self.ollama_base_url, "ollama", self.ollama_model
        if self.llm_provider == "vllm":
            if not self.vllm_base_url:
                raise RuntimeError("LLM_PROVIDER=vllm needs VLLM_BASE_URL")
            return self.vllm_base_url, self.vllm_api_key or "not-needed", self.vllm_model
        if self.llm_provider == "groq":
            if not self.groq_api_key:
                raise RuntimeError("LLM_PROVIDER=groq needs GROQ_API_KEY in .env")
            return self.groq_base_url, self.groq_api_key, self.groq_model
        raise RuntimeError("No LLM configured: set LLM_PROVIDER=ollama or groq in .env")


settings = Settings()
