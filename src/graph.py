"""
LangGraph StateGraph definition.
All routing decisions live here, keeping node logic separate.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from .nodes import (
    MIN_POSTINGS,
    node_analyse,
    node_broaden,
    node_check_clarity,
    node_clarify,
    node_fetch,
    node_intake,
    node_plan,
    node_write_brief,
)
from .state import AgentState

MAX_RETRIES = 2


# ─── Routing functions ────────────────────────────────────────────────────────

def route_after_clarity_check(state: AgentState) -> str:
    """
    If the request is ambiguous, go to clarify (human-in-the-loop pause).
    Otherwise skip straight to planning.
    """
    if state.get("is_clear", False):
        return "plan"
    return "clarify"


def route_after_fetch(state: AgentState) -> str:
    """
    If we have enough postings, proceed to analysis.
    If not, and we haven't exhausted retries, broaden and fetch again.
    """
    postings_count = state.get("postings_count", 0)
    retry_count = state.get("retry_count", 0)

    if postings_count >= MIN_POSTINGS or retry_count >= MAX_RETRIES:
        return "analyse"
    return "broaden"


# ─── Build the graph ──────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("intake", node_intake)
    builder.add_node("check_clarity", node_check_clarity)
    builder.add_node("clarify", node_clarify)       # human-in-the-loop pause
    builder.add_node("plan", node_plan)
    builder.add_node("fetch", node_fetch)
    builder.add_node("broaden", node_broaden)
    builder.add_node("analyse", node_analyse)
    builder.add_node("write_brief", node_write_brief)

    # Edges
    builder.add_edge(START, "intake")
    builder.add_edge("intake", "check_clarity")

    # Conditional: clarify or skip to plan
    builder.add_conditional_edges(
        "check_clarity",
        route_after_clarity_check,
        {"clarify": "clarify", "plan": "plan"},
    )

    # After clarification the user resumes here → go to plan
    builder.add_edge("clarify", "plan")

    builder.add_edge("plan", "fetch")

    # Conditional: enough postings or broaden
    builder.add_conditional_edges(
        "fetch",
        route_after_fetch,
        {"analyse": "analyse", "broaden": "broaden"},
    )

    # After broadening, fetch again
    builder.add_edge("broaden", "fetch")

    builder.add_edge("analyse", "write_brief")
    builder.add_edge("write_brief", END)

    return builder


def compile_graph(checkpointer=None):
    """Return a compiled graph, optionally with a custom checkpointer."""
    builder = build_graph()
    cp = checkpointer or MemorySaver()
    return builder.compile(checkpointer=cp, interrupt_before=["clarify"])
