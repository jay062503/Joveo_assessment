"""
All LangGraph node functions.
Each node takes AgentState and returns a partial state update dict.
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
from langchain_core.tools import BaseTool
from langgraph.types import interrupt

from .llm import get_llm
from .prompts import (
    ANALYSE_SYSTEM,
    ANALYSE_USER,
    BRIEF_SYSTEM,
    BRIEF_USER,
    CLARIFY_SYSTEM,
    CLARIFY_USER,
    FETCH_SYSTEM,
    FETCH_USER,
    PLAN_SYSTEM,
    PLAN_USER,
)
from .schemas import MarketBrief
from .state import AgentState
from .tools import get_job_count, search_jobs

# All tools the LLM is allowed to call
ALL_TOOLS: list[BaseTool] = [search_jobs, get_job_count]

logger = logging.getLogger(__name__)

MIN_POSTINGS = 10          # Below this we broaden the search
BATCH_SIZE = 40            # Postings per analysis batch


# ─── Node 1: intake ───────────────────────────────────────────────────────────

def node_intake(state: AgentState) -> dict:
    """
    Parse the raw request into structured fields.
    Nothing fancy — just normalise what we have and flag what's missing.
    """
    raw = state.get("raw_request", "").strip()
    role = state.get("role", "").strip()
    location = state.get("location", "").strip()

    # If role/location were passed directly (e.g. from API), use them.
    # Otherwise try a heuristic split on the raw request.
    if not role and raw:
        parts = [p.strip() for p in raw.split(",", 1)]
        role = parts[0] if parts else raw
        location = parts[1] if len(parts) > 1 else ""

    return {
        "role": role,
        "location": location,
        "seniority": state.get("seniority", ""),
        "remote": state.get("remote", ""),
        "currency": state.get("currency", "USD"),
        "raw_request": raw or f"{role}, {location}",
        "retry_count": 0,
        "error_log": [],
    }


# ─── Node 2: check clarity ────────────────────────────────────────────────────

def node_check_clarity(state: AgentState) -> dict:
    """
    Ask the LLM whether the request is clear enough to search.
    Returns is_clear and (if not) clarifying_questions.
    """
    role = state.get("role", "")
    location = state.get("location", "")

    ambiguities: list[str] = []
    if not location:
        ambiguities.append("No location provided")
    if len(role.split()) == 1 and role.lower() in {
        "engineer", "manager", "analyst", "developer", "consultant",
        "director", "lead", "specialist", "coordinator",
    }:
        ambiguities.append(f'"{role}" is ambiguous — could be many disciplines')
    if not ambiguities:
        return {"is_clear": True, "clarifying_questions": []}

    llm = get_llm()
    messages = [
        SystemMessage(content=CLARIFY_SYSTEM),
        HumanMessage(
            content=CLARIFY_USER.format(
                raw_request=state.get("raw_request", ""),
                ambiguities="; ".join(ambiguities),
            )
        ),
    ]
    response = llm.invoke(messages)
    raw = response.content.strip()

    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        questions: list[str] = json.loads(raw)
        if not isinstance(questions, list):
            raise ValueError("Expected a list")
        questions = questions[:3]
    except Exception:
        # Fallback: treat the whole response as one question
        questions = [raw[:300]]

    return {"is_clear": False, "clarifying_questions": questions}


# ─── Node 3: human-in-the-loop clarification pause ───────────────────────────

def node_clarify(state: AgentState) -> dict:
    """
    Interrupt the graph and surface clarifying questions to the user.
    Resumes when the caller supplies Command(resume=<answers_string>).
    """
    questions = state.get("clarifying_questions", [])
    prompt_text = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions))

    # interrupt() pauses the graph and surfaces the value to the caller.
    answers: str = interrupt(
        {
            "type": "clarification",
            "questions": questions,
            "prompt": f"Please answer the following questions:\n{prompt_text}",
        }
    )

    # Merge answers back into role/location if they clarify them
    role = state.get("role", "")
    location = state.get("location", "")

    # Simple heuristic: if no location was set and answers look like a city/state, use it
    if not location and answers:
        location = answers.split("\n")[0].strip()

    return {
        "clarification_answers": answers,
        "is_clear": True,
        "role": role,
        "location": location,
    }


# ─── Node 4: plan search ──────────────────────────────────────────────────────

def node_plan(state: AgentState) -> dict:
    """Draft a search plan: title variants, location, date range, target count."""
    llm = get_llm()
    messages = [
        SystemMessage(content=PLAN_SYSTEM),
        HumanMessage(
            content=PLAN_USER.format(
                role=state.get("role", ""),
                location=state.get("location", ""),
                seniority=state.get("seniority", "not specified"),
                remote=state.get("remote", "not specified"),
                currency=state.get("currency", "USD"),
                clarification_answers=state.get("clarification_answers", "none"),
            )
        ),
    ]
    response = llm.invoke(messages)
    raw = response.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        plan: dict = json.loads(raw)
    except Exception:
        # Fallback plan
        plan = {
            "title_variants": [state.get("role", "")],
            "location": state.get("location", ""),
            "date_range_days": 30,
            "target_count": 50,
            "notes": "Fallback plan; LLM returned non-JSON",
        }
        errors = state.get("error_log", [])
        errors.append("Plan node: LLM returned non-JSON; used fallback plan")
        return {"search_plan": plan, "error_log": errors}

    return {"search_plan": plan}


# ─── Node 5: fetch postings (LLM-driven tool calling) ────────────────────────

def node_fetch(state: AgentState) -> dict:
    """
    Bind the jobs tools to the LLM and let the model decide which searches to
    run, in what order, and with what arguments.  Execution loop:
      1. Send the search plan + tool schemas to the LLM.
      2. The LLM emits tool_calls (search_jobs / get_job_count).
      3. We execute each tool call and feed results back as ToolMessages.
      4. Repeat until the LLM stops calling tools (content response).
    Deduplicates by posting ID across all calls.
    """
    plan = state.get("search_plan", {})
    errors: list[str] = list(state.get("error_log", []))

    # Carry over postings from a prior (broadened) fetch attempt
    seen_ids: set[str] = set()
    postings: list[dict] = list(state.get("postings", []))
    for p in postings:
        seen_ids.add(p.get("id", ""))

    # Build a tool-bound LLM
    llm = get_llm()
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    # Seed the conversation with the search plan
    messages: list = [
        SystemMessage(content=FETCH_SYSTEM),
        HumanMessage(content=FETCH_USER.format(
            search_plan=json.dumps(plan, indent=2),
            existing_count=len(postings),
        )),
    ]

    # Agentic tool-calling loop — cap at 8 rounds to prevent runaway
    for _round in range(8):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # No tool calls → model is done
        if not getattr(response, "tool_calls", None):
            break

        # Execute every tool call the model requested
        for tc in response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            tool_id   = tc["id"]

            tool_map = {t.name: t for t in ALL_TOOLS}
            if tool_name not in tool_map:
                tool_result = f"Unknown tool: {tool_name}"
                errors.append(tool_result)
            else:
                try:
                    raw_result = tool_map[tool_name].invoke(tool_args)
                    # search_jobs returns a list of posting dicts
                    if tool_name == "search_jobs" and isinstance(raw_result, list):
                        new_count = 0
                        for p in raw_result:
                            pid = p.get("id", "")
                            if pid and pid not in seen_ids:
                                seen_ids.add(pid)
                                postings.append(p)
                                new_count += 1
                        tool_result = (
                            f"search_jobs returned {len(raw_result)} postings; "
                            f"{new_count} new after dedup. "
                            f"Total so far: {len(postings)}."
                        )
                    else:
                        # get_job_count or unexpected shape — just serialise
                        tool_result = json.dumps(raw_result, default=str)
                except Exception as exc:
                    tool_result = f"Tool error: {exc}"
                    errors.append(f"Tool '{tool_name}' error: {exc}")
                    logger.warning("Tool call error (%s): %s", tool_name, exc)

            messages.append(
                ToolMessage(content=str(tool_result), tool_call_id=tool_id)
            )

    return {
        "postings": postings,
        "postings_count": len(postings),
        "error_log": errors,
    }


# ─── Node 6: broaden search ───────────────────────────────────────────────────

def node_broaden(state: AgentState) -> dict:
    """
    Widen the search when postings are too few:
    - Extend date range to 60 days
    - Use only the broadest title variant
    - Optionally drop city to state/country level
    """
    plan = dict(state.get("search_plan", {}))
    retry_count = state.get("retry_count", 0) + 1
    errors: list[str] = list(state.get("error_log", []))

    if retry_count == 1:
        plan["date_range_days"] = 60
        errors.append("Broadening: extended date range to 60 days")
    else:
        plan["date_range_days"] = 90
        # Use only the broadest variant
        variants = plan.get("title_variants", [])
        if len(variants) > 1:
            plan["title_variants"] = variants[-1:]
        # Strip city from location, keep state/country
        loc = plan.get("location", "")
        if "," in loc:
            plan["location"] = loc.split(",")[-1].strip()
        errors.append("Broadening: extended to 90 days, using broadest title, widened location")

    return {
        "search_plan": plan,
        "retry_count": retry_count,
        "error_log": errors,
    }


# ─── Node 7: analyse ─────────────────────────────────────────────────────────

def node_analyse(state: AgentState) -> dict:
    """
    Analyse postings in batches (≤BATCH_SIZE each), then merge results.
    Handles >200 postings safely by batching.
    """
    postings = state.get("postings", [])
    errors: list[str] = list(state.get("error_log", []))

    if not postings:
        errors.append("No postings to analyse; brief will note data scarcity")
        return {
            "analysis": {
                "skills": {},
                "salary_values": [],
                "salary_period": "annual",
                "employers": {},
                "posting_dates": [],
                "total": 0,
            },
            "error_log": errors,
        }

    llm = get_llm()
    batches = _chunk(postings, BATCH_SIZE)

    merged_skills: Counter = Counter()
    merged_employers: Counter = Counter()
    all_salary_values: list[float] = []
    all_dates: list[str] = []
    salary_period = "annual"

    for i, batch in enumerate(batches):
        try:
            batch_json = json.dumps(batch, default=str)
            messages = [
                SystemMessage(content=ANALYSE_SYSTEM),
                HumanMessage(
                    content=ANALYSE_USER.format(n=len(batch), postings_json=batch_json)
                ),
            ]
            response = llm.invoke(messages)
            raw = response.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.strip()

            result: dict = json.loads(raw)
            merged_skills.update(result.get("skills", {}))
            merged_employers.update(result.get("employers", {}))
            all_salary_values.extend(result.get("salary_values", []))
            all_dates.extend(result.get("posting_dates", []))
            if result.get("salary_period"):
                salary_period = result["salary_period"]
        except Exception as exc:
            errors.append(f"Analysis batch {i+1} error: {exc}")
            logger.warning("Analysis batch error: %s", exc)
            # Fall back to parsing directly from posting dicts for this batch
            _fallback_parse(batch, merged_skills, merged_employers, all_salary_values, all_dates)

    # Also parse salary directly from posting fields as a supplement
    for p in postings:
        s_min = p.get("salary_min")
        s_max = p.get("salary_max")
        if s_min and isinstance(s_min, (int, float)):
            all_salary_values.append(float(s_min))
        if s_max and isinstance(s_max, (int, float)):
            all_salary_values.append(float(s_max))

    return {
        "analysis": {
            "skills": dict(merged_skills),
            "salary_values": all_salary_values,
            "salary_period": salary_period,
            "employers": dict(merged_employers),
            "posting_dates": all_dates,
            "total": len(postings),
        },
        "error_log": errors,
    }


def _fallback_parse(
    batch: list[dict],
    skills: Counter,
    employers: Counter,
    salaries: list[float],
    dates: list[str],
) -> None:
    """Best-effort extraction directly from posting dicts when LLM fails."""
    for p in batch:
        company = p.get("company", "Unknown")
        if company:
            employers[company] += 1
        created = p.get("created", "")
        if created:
            dates.append(created[:10])
        s_min = p.get("salary_min")
        s_max = p.get("salary_max")
        if s_min:
            try:
                salaries.append(float(s_min))
            except (TypeError, ValueError):
                pass
        if s_max:
            try:
                salaries.append(float(s_max))
            except (TypeError, ValueError):
                pass


def _chunk(lst: list, size: int) -> list[list]:
    return [lst[i : i + size] for i in range(0, len(lst), size)]


# ─── Node 8: write brief ──────────────────────────────────────────────────────

def node_write_brief(state: AgentState) -> dict:
    """
    Generate the final structured MarketBrief via LLM with structured output.
    Falls back to assembling the brief programmatically if the LLM fails.
    """
    llm = get_llm()
    analysis = state.get("analysis", {})
    errors: list[str] = list(state.get("error_log", []))
    postings = state.get("postings", [])

    # Compute salary stats programmatically to give the LLM clean numbers
    salary_stats = _compute_salary_stats(analysis.get("salary_values", []), len(postings))

    enriched_analysis = {
        **analysis,
        "salary_stats": salary_stats,
        "top_skills_sorted": sorted(
            analysis.get("skills", {}).items(), key=lambda x: -x[1]
        )[:20],
        "top_employers_sorted": sorted(
            analysis.get("employers", {}).items(), key=lambda x: -x[1]
        )[:10],
    }

    # Try structured output (LLM bound to MarketBrief schema)
    structured_llm = llm.with_structured_output(MarketBrief)

    messages = [
        SystemMessage(content=BRIEF_SYSTEM),
        HumanMessage(
            content=BRIEF_USER.format(
                role=state.get("role", ""),
                location=state.get("location", ""),
                currency=state.get("currency", "USD"),
                analysis_json=json.dumps(enriched_analysis, default=str),
                questions=state.get("clarifying_questions", []),
                answers=state.get("clarification_answers", "none"),
                retry_count=state.get("retry_count", 0),
                error_log=errors,
            )
        ),
    ]

    brief: MarketBrief | None = None
    for attempt in range(2):
        try:
            brief = structured_llm.invoke(messages)
            break
        except Exception as exc:
            errors.append(f"Brief generation attempt {attempt+1} failed: {exc}")
            logger.warning("Brief attempt %d failed: %s", attempt + 1, exc)

    if brief is None:
        # Hard fallback: build the brief from computed stats
        brief = _build_fallback_brief(state, enriched_analysis, salary_stats, errors)

    brief_dict = brief.model_dump()
    brief_json = json.dumps(brief_dict, indent=2, default=str)
    brief_markdown = _render_markdown(brief_dict)

    return {
        "brief_json": brief_json,
        "brief_markdown": brief_markdown,
        "error_log": errors,
    }


def _compute_salary_stats(salary_values: list[float], total_postings: int) -> dict:
    clean = [v for v in salary_values if v and v > 1000]  # filter obvious non-annual values

    if not clean:
        return {
            "min": None,
            "max": None,
            "median": None,
            "p25": None,
            "p75": None,
            "disclosure_rate": 0.0,
            "note": "No salary data found in postings",
        }

    clean.sort()
    n = len(clean)
    median = statistics.median(clean)
    p25 = clean[max(0, n // 4 - 1)]
    p75 = clean[min(n - 1, 3 * n // 4)]

    # Rough disclosure rate: number of postings that had any salary / total
    disclosure_rate = min(1.0, n / max(total_postings * 2, 1))  # *2 because we store min+max

    return {
        "min": round(min(clean)),
        "max": round(max(clean)),
        "median": round(median),
        "p25": round(p25),
        "p75": round(p75),
        "disclosure_rate": round(disclosure_rate, 2),
        "note": None,
    }


def _build_fallback_brief(
    state: AgentState,
    analysis: dict,
    salary_stats: dict,
    errors: list[str],
) -> MarketBrief:
    """Programmatic fallback when both LLM attempts fail."""
    from .schemas import (
        Compensation,
        DemandVolume,
        Insight,
        MarketBrief,
        Recommendations,
        SkillCount,
    )

    top_skills = [
        SkillCount(skill=s, count=c)
        for s, c in analysis.get("top_skills_sorted", [])[:15]
    ]
    top_employers = [e for e, _ in analysis.get("top_employers_sorted", [])[:5]]
    total = analysis.get("total", 0)

    comp = Compensation(
        salary_min=salary_stats.get("min"),
        salary_max=salary_stats.get("max"),
        salary_median=salary_stats.get("median"),
        salary_p25=salary_stats.get("p25"),
        salary_p75=salary_stats.get("p75"),
        currency=state.get("currency", "USD"),
        period="annual",
        disclosure_rate=salary_stats.get("disclosure_rate", 0.0),
        note=salary_stats.get("note"),
    )

    outlook = "Competitive" if total >= MIN_POSTINGS else "Hard to fill"

    return MarketBrief(
        role=state.get("role", ""),
        location=state.get("location", ""),
        summary=f"Found {total} postings for {state.get('role','')} in {state.get('location','')}. "
                f"Data gathered from Adzuna. Analysis produced via fallback due to LLM errors.",
        demand=DemandVolume(
            total_postings=total,
            postings_last_30_days=total,
            top_hiring_employers=top_employers,
        ),
        compensation=comp,
        top_skills=top_skills,
        insights=[
            Insight(
                finding=f"Found {total} postings. Brief generated via fallback.",
                confidence="Low",
                postings_behind=total,
            )
        ],
        recommendations=Recommendations(
            suggested_title=state.get("role", ""),
            salary_band=f"{comp.salary_p25}–{comp.salary_p75} {comp.currency}/yr"
                        if comp.salary_p25 else "Insufficient salary data",
            top_skills=[s.skill for s in top_skills[:5]],
        ),
        hiring_outlook=outlook,
        hiring_outlook_reason="Based on posting count only; full analysis unavailable.",
        run_notes=f"Errors: {'; '.join(errors)}. Retry count: {state.get('retry_count', 0)}.",
    )


def _render_markdown(brief: dict) -> str:
    """Convert a MarketBrief dict to readable Markdown."""
    role = brief.get("role", "")
    location = brief.get("location", "")
    lines = [
        f"# Talent Market Brief: {role} · {location}",
        "",
        f"## Summary",
        brief.get("summary", ""),
        "",
        f"## Hiring Outlook",
        f"**{brief.get('hiring_outlook', '')}** — {brief.get('hiring_outlook_reason', '')}",
        "",
        "## Demand & Volume",
    ]
    demand = brief.get("demand", {})
    lines += [
        f"- Total postings found: **{demand.get('total_postings', 0)}**",
        f"- Postings (last 30 days): **{demand.get('postings_last_30_days', 0)}**",
        f"- Top hiring employers: {', '.join(demand.get('top_hiring_employers', []) or ['—'])}",
        "",
        "## Compensation",
    ]
    comp = brief.get("compensation", {})
    currency = comp.get("currency", "USD")
    period = comp.get("period", "annual")
    if comp.get("salary_median"):
        lines += [
            f"- Median: **{currency} {comp['salary_median']:,.0f}/{period[:2]}**",
            f"- Middle 50%: {currency} {comp.get('salary_p25',0):,.0f} – {currency} {comp.get('salary_p75',0):,.0f}",
            f"- Range: {currency} {comp.get('salary_min',0):,.0f} – {currency} {comp.get('salary_max',0):,.0f}",
            f"- Salary disclosure rate: {comp.get('disclosure_rate', 0)*100:.0f}% of postings",
        ]
        if comp.get("note"):
            lines.append(f"- ⚠️ Note: {comp['note']}")
    else:
        lines.append("- No salary data available in postings")
    lines += ["", "## Top Skills"]
    for s in brief.get("top_skills", [])[:15]:
        lines.append(f"- {s.get('skill', '')} ({s.get('count', 0)} postings)")

    lines += ["", "## Insights"]
    for ins in brief.get("insights", []):
        badge = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(ins.get("confidence", ""), "⚪")
        lines.append(
            f"- {badge} **[{ins.get('confidence','')}]** {ins.get('finding','')} "
            f"*(n={ins.get('postings_behind',0)})*"
        )

    rec = brief.get("recommendations", {})
    lines += [
        "",
        "## Recommendations",
        f"- **Suggested title:** {rec.get('suggested_title', '')}",
        f"- **Salary band:** {rec.get('salary_band', '')}",
        f"- **Lead skills:** {', '.join(rec.get('top_skills', []))}",
        "",
        "## Run Notes",
        brief.get("run_notes", ""),
    ]
    return "\n".join(lines)
