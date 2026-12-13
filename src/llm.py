"""
LLM initialisation. Supports OpenAI (default) and Anthropic.
Model is chosen via LLM_PROVIDER env var ("openai" or "anthropic").
Falls back to gpt-4o-mini if the env var is unset.
"""

from __future__ import annotations
import os
from functools import lru_cache

from langchain_core.language_models import BaseChatModel


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    provider = os.environ.get("LLM_PROVIDER", "openai").lower()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic  # type: ignore
        model = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")
        return ChatAnthropic(model=model, temperature=0)  # type: ignore

    # Default: OpenAI
    from langchain_openai import ChatOpenAI
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model, temperature=0)
