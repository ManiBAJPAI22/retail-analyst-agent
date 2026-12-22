"""Scaffold smoke tests: the package imports and config loads with safe defaults."""

from __future__ import annotations

import analyst
from analyst.config import Settings


def test_package_version() -> None:
    assert analyst.__version__


def test_settings_default_to_no_llm() -> None:
    # With no provider configured, the app is in no-LLM mode and never claims a key.
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.llm_provider == ""
    assert s.has_llm is False


def test_warehouse_and_cache_paths_resolve_absolute() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.resolved_warehouse_path().is_absolute()
    assert s.resolved_cache_dir().is_absolute()


def test_vllm_provider_endpoint() -> None:
    from analyst.config import Settings

    s = Settings(llm_provider="vllm", vllm_base_url="https://x.modal.run/v1", vllm_api_key="k")
    assert s.llm_endpoint() == ("https://x.modal.run/v1", "k", "base") and s.has_llm
    assert not Settings(llm_provider="vllm", vllm_base_url="").has_llm
