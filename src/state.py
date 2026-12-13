"""
Typed graph state for the Talent Market Scout Agent.
Every field is documented so it can be explained field-by-field.
"""

from __future__ import annotations

from typing import Any, Optional
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    # ── Intake ────────────────────────────────────────────────────────────────
    role: str               # Raw role string from the user, e.g. "Data Analyst"
    location: str           # Raw location string, e.g. "Bangalore"
    seniority: str          # Optional seniority level, e.g. "senior", "entry"
    remote: str             # "remote", "on-site", "hybrid", or empty
    currency: str           # Preferred salary currency, e.g. "USD", "INR"
    raw_request: str        # Full original text the user typed

    # ── Clarification ─────────────────────────────────────────────────────────
    is_clear: bool          # True when intake is unambiguous
    clarifying_questions: list[str]   # 1-3 questions posed to the user
    clarification_answers: str        # User's free-text answers

    # ── Search plan ───────────────────────────────────────────────────────────
    search_plan: dict[str, Any]       # title_variants, location, date_range, target_count
    retry_count: int                  # How many broadening retries have been done (max 2)

    # ── Fetched postings ──────────────────────────────────────────────────────
    postings: list[dict[str, Any]]    # Deduplicated list of raw posting dicts
    postings_count: int               # len(postings) for quick routing checks

    # ── Analysis ──────────────────────────────────────────────────────────────
    analysis: dict[str, Any]          # Merged batch-analysis output

    # ── Final brief ───────────────────────────────────────────────────────────
    brief_json: str         # JSON-serialised MarketBrief
    brief_markdown: str     # Human-readable Markdown version

    # ── Run metadata ──────────────────────────────────────────────────────────
    error_log: list[str]    # Non-fatal warnings accumulated during the run
