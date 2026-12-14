"""
LLM initialisation. Uses Groq (default) with llama-3.3-70b-versatile,
which supports tool-calling and structured output.

Override via environment variables:
  LLM_PROVIDER   = "groq" (default) | "openai" | "anthropic"
  GROQ_MODEL     = model name (default: llama-3.3-70b-versatile)
  OPENAI_MODEL   = model name (default: gpt-4o-mini)
  ANTHROPIC_MODEL= model name (default: claude-3-5-haiku-20241022)
"""

from __future__ import annotations
import os

from langchain_core.language_models import BaseChatModel

# Token budgets.
# Analysis batches are small and compact; the brief is a large JSON object
# that needs enough room to complete without being cut mid-response.
_ANALYSIS_MAX_TOKENS = 1024
_BRIEF_MAX_TOKENS = 4096


def get_llm(max_tokens: int = _ANALYSIS_MAX_TOKENS) -> BaseChatModel:
    """
    Return an LLM instance for the requested token budget.

    A new instance is returned for each call so that callers can pass
    different max_tokens values (e.g. larger for the brief node).
    The underlying HTTP connection pool is reused by the HTTP library.
    """
    provider = os.environ.get("LLM_PROVIDER", "groq").lower()

    if provider == "groq":
        from langchain_groq import ChatGroq  # type: ignore
        model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
        return ChatGroq(model=model, temperature=0, max_tokens=max_tokens)  # type: ignore

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic  # type: ignore
        model = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")
        return ChatAnthropic(model=model, temperature=0, max_tokens=max_tokens)  # type: ignore

    # Fallback: OpenAI
    from langchain_openai import ChatOpenAI
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model, temperature=0, max_tokens=max_tokens)


def get_brief_llm() -> BaseChatModel:
    """Return an LLM instance with a larger token budget for brief generation."""
    return get_llm(max_tokens=_BRIEF_MAX_TOKENS)
