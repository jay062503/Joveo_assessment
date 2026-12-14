
"""
All LangGraph node functions.
Each node takes AgentState and returns a partial state update dict.
"""

from __future__ import annotations

import os
import json
import logging
import re
import statistics
from collections import Counter
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import interrupt

from .llm import get_brief_llm, get_llm
from .prompts import (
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

MIN_POSTINGS = 10

# Batch size for the analysis node.  With purely deterministic analysis
# (no LLM calls per batch) the size only affects how much work _fallback_parse
# does per iteration — keep it large so we iterate fewer times.
BATCH_SIZE = 10

# No inter-batch delay needed — there are no LLM calls during analysis.
BATCH_DELAY_SECONDS = 0


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _response_text(response: Any) -> str:
    """Extract text from a LangChain response, including list-based content."""
    content = getattr(response, "content", response)

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(str(text))
        return "\n".join(parts).strip()

    return str(content).strip()


def _strip_fences(raw: str) -> str:
    """Remove Markdown code fences and surrounding explanatory text."""
    raw = str(raw).strip()

    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)

    return raw.strip()


def _parse_json_response(response: Any) -> dict | list:
    """
    Parse JSON from an LLM response.

    Handles:
    - Plain JSON
    - Markdown fenced JSON
    - JSON surrounded by explanatory text
    - Object or array responses
    - Responses truncated mid-object by token limits (raises a clear error)
    """
    raw = _strip_fences(_response_text(response))

    if not raw:
        raise ValueError("LLM returned an empty response")

    # Strip BOM and non-breaking spaces that can trip up json.loads.
    raw = raw.lstrip("\ufeff").strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Try extracting a JSON object.
    object_start = raw.find("{")
    object_end = raw.rfind("}")

    if object_start != -1 and object_end > object_start:
        candidate = raw[object_start:object_end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            # The object is present but incomplete — likely truncated by the
            # model's token limit.  Report the tail so it's diagnosable.
            tail = candidate[-120:] if len(candidate) > 120 else candidate
            raise ValueError(
                f"Could not parse JSON from LLM response "
                f"(object found but malformed near end): …{tail}"
            )

    # Try extracting a JSON array.
    array_start = raw.find("[")
    array_end = raw.rfind("]")

    if array_start != -1 and array_end > array_start:
        candidate = raw[array_start:array_end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            tail = candidate[-120:] if len(candidate) > 120 else candidate
            raise ValueError(
                f"Could not parse JSON from LLM response "
                f"(array found but malformed near end): …{tail}"
            )

    raise ValueError(
        f"Could not parse JSON from LLM response: {raw[:300]}"
    )


def _invoke_json(messages: list, llm=None) -> dict | list:
    """Call the LLM and parse its response as JSON."""
    if llm is None:
        llm = get_llm()

    response = llm.invoke(messages)
    return _parse_json_response(response)


def _safe_counter_update(counter: Counter, value: Any) -> None:
    """Safely merge a dictionary of counts into a Counter."""
    if not isinstance(value, dict):
        return

    for key, count in value.items():
        try:
            count = int(count)
        except (TypeError, ValueError):
            continue

        if count > 0:
            counter[str(key)] += count


def _safe_float_list(values: Any) -> list[float]:
    """Convert a list of values into valid floats."""
    if not isinstance(values, list):
        return []

    result = []

    for value in values:
        try:
            number = float(value)
            if number > 0:
                result.append(number)
        except (TypeError, ValueError):
            continue

    return result


# ─── Node 1: intake ───────────────────────────────────────────────────────────

def node_intake(state: AgentState) -> dict:
    """
    Parse the raw request into structured fields.
    Normalises what we have and initialises run metadata.
    """
    raw = state.get("raw_request", "").strip()
    role = state.get("role", "").strip()
    location = state.get("location", "").strip()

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
        "director", "lead", "specialist", "coordinator", "pm", "designer",
        "architect", "scientist", "researcher", "technician",
    }:
        ambiguities.append(
            f'"{role}" is ambiguous — could be many disciplines'
        )

    if not ambiguities:
        return {
            "is_clear": True,
            "clarifying_questions": [],
        }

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

    try:
        questions = _invoke_json(messages, llm)

        if not isinstance(questions, list):
            raise ValueError("Expected a JSON array")

        questions = [str(q) for q in questions[:3]]

    except Exception as exc:
        logger.warning("Clarify node JSON parse error: %s", exc)

        # Fallback to the original ambiguity descriptions.
        questions = ambiguities[:3]

    return {
        "is_clear": False,
        "clarifying_questions": questions,
    }


# ─── Node 3: human-in-the-loop clarification pause ────────────────────────────

def node_clarify(state: AgentState) -> dict:
    """
    Interrupt the graph and surface clarifying questions to the user.
    Resumes when the caller supplies Command(resume=<answers_string>).
    """
    questions = state.get("clarifying_questions", [])
    prompt_text = "\n".join(
        f"{i + 1}. {q}" for i, q in enumerate(questions)
    )

    answers: str = interrupt(
        {
            "type": "clarification",
            "questions": questions,
            "prompt": (
                f"Please answer the following questions:\n{prompt_text}"
            ),
        }
    )

    role = state.get("role", "")
    location = state.get("location", "")

    # If no location was set and the answer looks like a location,
    # use the first answer line as the location.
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
                seniority=state.get("seniority", "") or "not specified",
                remote=state.get("remote", "") or "not specified",
                currency=state.get("currency", "USD"),
                clarification_answers=(
                    state.get("clarification_answers", "") or "none"
                ),
            )
        ),
    ]

    errors: list[str] = list(state.get("error_log", []))

    try:
        plan = _invoke_json(messages, llm)

        if not isinstance(plan, dict):
            raise ValueError("Expected a JSON object for the search plan")

    except Exception as exc:
        errors.append(
            f"Plan node: LLM returned invalid JSON ({exc}); "
            "used fallback plan"
        )

        logger.warning("Plan node failed: %s", exc)

        plan = {
            "title_variants": [state.get("role", "")],
            "location": state.get("location", ""),
            "date_range_days": 30,
            "target_count": 50,
            "notes": "Fallback plan; LLM returned invalid JSON",
        }

    return {
        "search_plan": plan,
        "error_log": errors,
    }


# ─── Node 5: fetch postings (LLM-driven tool calling) ─────────────────────────

def node_fetch(state: AgentState) -> dict:
    """
    Bind the jobs tools to the LLM and let the model decide which searches
    to run, in what order, and with what arguments.

    Execution loop:
      1. Send the search plan + tool schemas to the LLM.
      2. The LLM emits tool_calls (search_jobs / get_job_count).
      3. Execute each tool call and feed results back as ToolMessages.
      4. Repeat until the LLM stops calling tools.

    Deduplicates by posting ID across all calls.
    """
    plan = state.get("search_plan", {})
    errors: list[str] = list(state.get("error_log", []))

    seen_ids: set[str] = set()
    postings: list[dict] = list(state.get("postings", []))

    for posting in postings:
        posting_id = str(posting.get("id", ""))
        if posting_id:
            seen_ids.add(posting_id)

    llm = get_llm()
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    messages: list = [
        SystemMessage(content=FETCH_SYSTEM),
        HumanMessage(
            content=FETCH_USER.format(
                search_plan=json.dumps(plan, indent=2, default=str),
                existing_count=len(postings),
            )
        ),
    ]

    tool_map = {tool.name: tool for tool in ALL_TOOLS}

    # Cap at 8 rounds to prevent runaway tool calling.
    for _round in range(8):
        try:
            response = llm_with_tools.invoke(messages)
        except Exception as exc:
            errors.append(f"Fetch LLM error: {exc}")
            logger.warning("Fetch LLM error: %s", exc)
            break

        messages.append(response)

        tool_calls = getattr(response, "tool_calls", None)

        if not tool_calls:
            break

        for tool_call in tool_calls:
            tool_name = tool_call.get("name")
            tool_args = tool_call.get("args", {})
            tool_id = tool_call.get("id")

            if tool_name not in tool_map:
                tool_result = f"Unknown tool: {tool_name}"
                errors.append(tool_result)

            else:
                try:
                    raw_result = tool_map[tool_name].invoke(tool_args)

                    if (
                        tool_name == "search_jobs"
                        and isinstance(raw_result, list)
                    ):
                        new_count = 0

                        for posting in raw_result:
                            posting_id = str(posting.get("id", ""))

                            if posting_id and posting_id not in seen_ids:
                                seen_ids.add(posting_id)
                                postings.append(posting)
                                new_count += 1

                        tool_result = (
                            f"search_jobs returned {len(raw_result)} postings; "
                            f"{new_count} new after dedup. "
                            f"Total so far: {len(postings)}."
                        )

                    else:
                        tool_result = json.dumps(
                            raw_result,
                            default=str,
                        )

                except Exception as exc:
                    tool_result = f"Tool error: {exc}"

                    errors.append(
                        f"Tool '{tool_name}' error: {exc}"
                    )

                    logger.warning(
                        "Tool call error (%s): %s",
                        tool_name,
                        exc,
                    )

            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_id,
                )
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
    - Extend date range to 60 / 90 days
    - Use only the broadest title variant
    - Optionally drop city to state/country level
    """
    plan = dict(state.get("search_plan", {}))
    retry_count = state.get("retry_count", 0) + 1

    errors: list[str] = list(state.get("error_log", []))

    if retry_count == 1:
        plan["date_range_days"] = 60
        errors.append(
            "Broadening: extended date range to 60 days"
        )

    else:
        plan["date_range_days"] = 90

        variants = plan.get("title_variants", [])

        if len(variants) > 1:
            plan["title_variants"] = variants[-1:]

        location = plan.get("location", "")

        if "," in location:
            plan["location"] = location.split(",")[-1].strip()

        errors.append(
            "Broadening: extended to 90 days, using broadest title, "
            "widened location"
        )

    return {
        "search_plan": plan,
        "retry_count": retry_count,
        "error_log": errors,
    }


# ─── Skill extraction helpers ────────────────────────────────────────────────

SKILL_ALIASES = {
    # ── Languages ──────────────────────────────────────────────────────────
    "Python":           ["python"],
    "SQL":              ["sql"],
    "R":                ["r programming", "r language"],
    "Java":             ["java"],
    "JavaScript":       ["javascript", "node.js", "nodejs"],
    "TypeScript":       ["typescript"],
    "Scala":            ["scala"],
    "Go":               ["golang", " go "],
    "C++":              ["c++", "c/c++"],
    "C#":               ["c#", ".net"],
    "Shell":            ["bash", "shell script", "powershell"],

    # ── Data & Analytics ───────────────────────────────────────────────────
    "SQL":              ["sql", "t-sql", "pl/sql"],
    "Excel":            ["excel", "microsoft excel"],
    "Power BI":         ["power bi", "powerbi"],
    "Tableau":          ["tableau"],
    "Looker":           ["looker"],
    "Statistics":       ["statistics", "statistical analysis", "statistical modelling"],
    "Data Analysis":    ["data analysis", "data analytics", "business analytics"],
    "Data Visualization": ["data visualization", "data visualisation", "dataviz"],
    "Data Pipelines":   ["data pipeline", "data pipelines", "pipeline development"],
    "Data Engineering": ["data engineering", "data engineer"],
    "Data Modelling":   ["data modelling", "data modeling"],
    "ETL":              ["etl", "extract transform load", "elt"],
    "dbt":              ["dbt", "data build tool"],
    "Apache Iceberg":   ["apache iceberg", "iceberg"],
    "Apache Kafka":     ["apache kafka", "kafka"],
    "Apache Airflow":   ["apache airflow", "airflow"],
    "Apache Spark":     ["apache spark", "pyspark", "spark"],
    "Hadoop":           ["hadoop", "hdfs", "hive", "hbase"],
    "Databricks":       ["databricks"],
    "Snowflake":        ["snowflake"],
    "BigQuery":         ["bigquery", "google bigquery"],
    "Redshift":         ["redshift", "amazon redshift"],

    # ── ML / AI ────────────────────────────────────────────────────────────
    "Machine Learning": ["machine learning", "scikit-learn", "sklearn"],
    "Deep Learning":    ["deep learning", "neural network", "neural networks"],
    "NLP":              ["nlp", "natural language processing"],
    "Computer Vision":  ["computer vision", "opencv", "image recognition"],
    "GenAI":            ["genai", "generative ai", "llm", "large language model",
                         "chatgpt", "gpt-4", "claude", "gemini"],
    "MLOps":            ["mlops", "ml ops", "model deployment", "model serving"],
    "TensorFlow":       ["tensorflow"],
    "PyTorch":          ["pytorch"],
    "LangChain":        ["langchain"],

    # ── Python libraries ───────────────────────────────────────────────────
    "Pandas":           ["pandas"],
    "NumPy":            ["numpy"],

    # ── Cloud ──────────────────────────────────────────────────────────────
    "AWS":              ["aws", "amazon web services"],
    "Azure":            ["azure", "microsoft azure"],
    "Google Cloud":     ["google cloud", "gcp", "google cloud platform"],
    "Oracle Cloud":     ["oracle cloud", "oracle cloud infrastructure", "oci"],

    # ── Databases ──────────────────────────────────────────────────────────
    "PostgreSQL":       ["postgresql", "postgres"],
    "MySQL":            ["mysql"],
    "MongoDB":          ["mongodb"],
    "Oracle DB":        ["oracle database", "oracle db", "pl/sql"],
    "Redis":            ["redis"],
    "Elasticsearch":    ["elasticsearch", "elastic search"],

    # ── DevOps / Infra ─────────────────────────────────────────────────────
    "Git":              ["git", "github", "gitlab", "bitbucket"],
    "Docker":           ["docker", "containerization", "containers"],
    "Kubernetes":       ["kubernetes", "k8s"],
    "CI/CD":            ["ci/cd", "jenkins", "github actions", "gitlab ci"],
    "Terraform":        ["terraform", "infrastructure as code"],

    # ── Web / APIs ─────────────────────────────────────────────────────────
    "HTML/CSS":         ["html", "css"],
    "REST APIs":        ["rest api", "restful", "api development", "openapi"],
    "GraphQL":          ["graphql"],

    # ── Product / Domain ───────────────────────────────────────────────────
    "Product Management": ["product management", "product manager", "product owner"],
    "Agile":            ["agile", "scrum", "kanban", "jira"],
    "Finance":          ["finance", "financial analysis", "financial modelling"],
    "Digital":          ["digital transformation", "digital strategy"],
    "Migration":        ["migration", "data migration", "cloud migration"],

    # ── Soft skills ────────────────────────────────────────────────────────
    "Communication":    ["communication skills", "verbal communication",
                         "written communication", "stakeholder communication"],
    "Problem Solving":  ["problem solving", "problem-solving", "analytical thinking"],
}


def _extract_skills_from_posting(posting: dict) -> list[str]:
    """
    Extract known skills from the available posting text deterministically.
    Uses word-boundary guards for short / ambiguous aliases.
    """
    searchable_fields = [
        posting.get("title", ""),
        posting.get("description", ""),
        posting.get("category", ""),
    ]

    text = " ".join(str(value) for value in searchable_fields)
    text = f" {text.lower()} "

    # Single-word aliases that need word boundaries to avoid false matches.
    SHORT = {"r", "go", "ml", "sql", "aws", "git", "java", "scala",
             "redis", "kafka", "spark", "dbt", "hive"}

    found = []

    for skill, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            alias_lower = alias.lower().strip()

            if alias_lower in SHORT:
                pattern = r"(?<![a-z0-9+#\-])" + re.escape(alias_lower) + r"(?![a-z0-9+#\-])"
                if re.search(pattern, text):
                    found.append(skill)
                    break
            elif alias_lower in text:
                found.append(skill)
                break

    return found


def _fallback_parse(
    batch: list[dict],
    skills: Counter,
    employers: Counter,
    salaries: list[float],
    dates: list[str],
) -> None:
    """
    Best-effort extraction directly from posting dictionaries when the LLM
    fails to analyse a batch.
    """
    for posting in batch:
        company = posting.get("company", "Unknown")

        if isinstance(company, dict):
            company = company.get("display_name", "Unknown")

        if company:
            employers[str(company)] += 1

        created = posting.get("created", "")

        if created:
            dates.append(str(created)[:10])

        for key in ("salary_min", "salary_max"):
            value = posting.get(key)

            if value is not None:
                try:
                    salary = float(value)

                    if salary > 0:
                        salaries.append(salary)

                except (TypeError, ValueError):
                    pass

        for skill in _extract_skills_from_posting(posting):
            skills[skill] += 1


def _compact_posting(posting: dict) -> dict:
    """
    Reduce the amount of data sent to the LLM.

    Large descriptions cause Groq token-per-minute errors.
    200 chars is enough to identify skills and employer from the snippet.
    """
    company = posting.get("company", "Unknown")

    if isinstance(company, dict):
        company = company.get("display_name", "Unknown")

    description = str(posting.get("description", ""))

    return {
        "id": posting.get("id"),
        "title": posting.get("title", ""),
        "company": company,
        "location": posting.get("location", ""),
        "category": posting.get("category", ""),
        "description": description[:200],
        "salary_min": posting.get("salary_min"),
        "salary_max": posting.get("salary_max"),
        "created": posting.get("created", ""),
    }


def _chunk(lst: list, size: int) -> list[list]:
    """Split a list into fixed-size batches."""
    return [
        lst[i:i + size]
        for i in range(0, len(lst), size)
    ]


# ─── Node 7: analyse ──────────────────────────────────────────────────────────

def node_analyse(state: AgentState) -> dict:
    """
    Extract skills, employers, salaries and dates from postings
    using the deterministic fallback parser — no LLM calls.

    Why: The LLM added ~17 minutes of rate-limit sleep (17 batches × 62 s)
    for work that regex + a lookup table does accurately in milliseconds.
    The LLM's value is in writing the brief narrative, not in parsing JSON
    it was just handed.  All LLM analysis calls are therefore removed here;
    the brief node still uses the LLM for the final write-up.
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

    merged_skills: Counter = Counter()
    merged_employers: Counter = Counter()
    all_salary_values: list[float] = []
    all_dates: list[str] = []

    # Single deterministic pass — no network calls, no sleeping.
    _fallback_parse(
        postings,
        merged_skills,
        merged_employers,
        all_salary_values,
        all_dates,
    )

    # Pull salary figures directly from posting fields in case the
    # description text didn't contain them.
    if not all_salary_values:
        for posting in postings:
            for key in ("salary_min", "salary_max"):
                value = posting.get(key)
                if value is not None:
                    try:
                        salary = float(value)
                        if salary > 0:
                            all_salary_values.append(salary)
                    except (TypeError, ValueError):
                        pass

    analysis = {
        "skills": dict(merged_skills),
        "salary_values": all_salary_values,
        "salary_period": "annual",
        "employers": dict(merged_employers),
        "posting_dates": all_dates,
        "total": len(postings),
    }

    logger.info(
        "Analysis completed (deterministic): %s postings, "
        "%s skills, %s employers, %s salary values",
        len(postings),
        len(merged_skills),
        len(merged_employers),
        len(all_salary_values),
    )

    return {
        "analysis": analysis,
        "error_log": errors,
    }


# ─── Node 8: write brief ──────────────────────────────────────────────────────

def node_write_brief(state: AgentState) -> dict:
    """
    Generate the final structured MarketBrief.

    Strategy:
      1. For Groq, request JSON and validate it with Pydantic.
      2. For other providers, try structured output.
      3. If generation or validation fails, build a programmatic fallback.
    """
    # Use a larger token budget for the brief — it's a large JSON object.
    llm = get_brief_llm()

    analysis = state.get("analysis", {})
    errors: list[str] = list(state.get("error_log", []))
    postings = state.get("postings", [])

    salary_stats = _compute_salary_stats(
        analysis.get("salary_values", []),
        len(postings),
    )

    enriched_analysis = {
        **analysis,
        "salary_stats": salary_stats,
        "top_skills_sorted": sorted(
            analysis.get("skills", {}).items(),
            key=lambda item: -item[1],
        )[:20],
        "top_employers_sorted": sorted(
            analysis.get("employers", {}).items(),
            key=lambda item: -item[1],
        )[:10],
    }

    messages = [
        SystemMessage(content=BRIEF_SYSTEM),
        HumanMessage(
            content=BRIEF_USER.format(
                role=state.get("role", ""),
                location=state.get("location", ""),
                currency=state.get("currency", "USD"),
                analysis_json=json.dumps(
                    enriched_analysis,
                    default=str,
                ),
                questions=json.dumps(state.get("clarifying_questions", [])),
                answers=(
                    state.get("clarification_answers", "") or "none"
                ),
                retry_count=state.get("retry_count", 0),
                error_log="; ".join(errors) if errors else "none",
            )
        ),
    ]

    brief: MarketBrief | None = None

    provider = os.environ.get(
        "LLM_PROVIDER",
        "groq",
    ).lower()

    if provider == "groq":
        # Groq: avoid forced tool calling for the final brief.
        try:
            response = llm.invoke(messages)
            brief_dict = _parse_json_response(response)

            if not isinstance(brief_dict, dict):
                raise ValueError(
                    "Expected a JSON object for MarketBrief"
                )

            brief = MarketBrief.model_validate(brief_dict)

        except Exception as exc:
            errors.append(
                f"Groq JSON output failed: {exc}"
            )

            logger.warning(
                "Groq JSON output failed: %s",
                exc,
            )

    else:
        try:
            structured_llm = llm.with_structured_output(
                MarketBrief
            )

            brief = structured_llm.invoke(messages)

            if isinstance(brief, dict):
                brief = MarketBrief.model_validate(brief)

        except Exception as exc:
            errors.append(
                f"Structured output attempt failed: {exc}"
            )

            logger.warning(
                "Structured output failed: %s",
                exc,
            )

    # Programmatic fallback if the LLM output is invalid or unavailable.
    if brief is None:
        brief = _build_fallback_brief(
            state,
            enriched_analysis,
            salary_stats,
            errors,
        )

    brief_dict = brief.model_dump()

    brief_json = json.dumps(
        brief_dict,
        indent=2,
        default=str,
    )

    brief_markdown = _render_markdown(brief_dict)

    return {
        "brief_json": brief_json,
        "brief_markdown": brief_markdown,
        "error_log": errors,
    }


# ─── Salary statistics ────────────────────────────────────────────────────────

def _compute_salary_stats(
    salary_values: list[float],
    total_postings: int,
) -> dict:
    """Calculate salary statistics from available salary values."""
    clean = []

    for value in salary_values:
        try:
            number = float(value)

            if number > 1000:
                clean.append(number)

        except (TypeError, ValueError):
            continue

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

    disclosure_rate = min(
        1.0,
        n / max(total_postings * 2, 1),
    )

    return {
        "min": round(min(clean)),
        "max": round(max(clean)),
        "median": round(median),
        "p25": round(p25),
        "p75": round(p75),
        "disclosure_rate": round(disclosure_rate, 2),
        "note": None,
    }


# ─── Programmatic fallback brief ─────────────────────────────────────────────

def _build_fallback_brief(
    state: AgentState,
    analysis: dict,
    salary_stats: dict,
    errors: list[str],
) -> MarketBrief:
    """Programmatic fallback when LLM brief generation fails."""
    from .schemas import (
        Compensation,
        DemandVolume,
        Insight,
        MarketBrief,
        Recommendations,
        SkillCount,
    )

    top_skills = [
        SkillCount(skill=skill, count=count)
        for skill, count in analysis.get(
            "top_skills_sorted",
            [],
        )[:15]
    ]

    top_employers = [
        employer
        for employer, _ in analysis.get(
            "top_employers_sorted",
            [],
        )[:5]
    ]

    total = analysis.get("total", 0)

    comp = Compensation(
        salary_min=salary_stats.get("min"),
        salary_max=salary_stats.get("max"),
        salary_median=salary_stats.get("median"),
        salary_p25=salary_stats.get("p25"),
        salary_p75=salary_stats.get("p75"),
        currency=state.get("currency", "USD"),
        period=analysis.get("salary_period", "annual"),
        disclosure_rate=salary_stats.get(
            "disclosure_rate",
            0.0,
        ),
        note=salary_stats.get("note"),
    )

    outlook = (
        "Competitive"
        if total >= MIN_POSTINGS
        else "Hard to fill"
    )

    return MarketBrief(
        role=state.get("role", ""),
        location=state.get("location", ""),
        summary=(
            f"Found {total} postings for "
            f"{state.get('role', '')} in "
            f"{state.get('location', '')}. "
            "Data gathered from Adzuna. "
            "Analysis produced via programmatic fallback "
            "because LLM brief generation failed."
        ),
        demand=DemandVolume(
            total_postings=total,
            postings_last_30_days=total,
            top_hiring_employers=top_employers,
        ),
        compensation=comp,
        top_skills=top_skills,
        insights=[
            Insight(
                finding=(
                    f"Found {total} postings. "
                    "Brief generated via fallback."
                ),
                confidence="Low",
                postings_behind=total,
            )
        ],
        recommendations=Recommendations(
            suggested_title=state.get("role", ""),
            salary_band=(
                f"{comp.salary_p25}–{comp.salary_p75} "
                f"{comp.currency}/yr"
                if comp.salary_p25
                else "Insufficient salary data"
            ),
            top_skills=[
                skill.skill
                for skill in top_skills[:5]
            ],
        ),
        hiring_outlook=outlook,
        hiring_outlook_reason=(
            "Based on posting count only; "
            "full analysis unavailable."
        ),
        run_notes=(
            f"Errors: {'; '.join(errors)}. "
            f"Retry count: {state.get('retry_count', 0)}."
        ),
    )


# ─── Markdown renderer ────────────────────────────────────────────────────────

def _render_markdown(brief: dict) -> str:
    """Convert a MarketBrief dictionary to readable Markdown."""
    role = brief.get("role", "")
    location = brief.get("location", "")

    lines = [
        f"# Talent Market Brief: {role} · {location}",
        "",
        "## Summary",
        brief.get("summary", ""),
        "",
        "## Hiring Outlook",
        (
            f"**{brief.get('hiring_outlook', '')}** — "
            f"{brief.get('hiring_outlook_reason', '')}"
        ),
        "",
        "## Demand & Volume",
    ]

    demand = brief.get("demand", {})

    lines += [
        (
            f"- Total postings found: "
            f"**{demand.get('total_postings', 0)}**"
        ),
        (
            f"- Postings (last 30 days): "
            f"**{demand.get('postings_last_30_days', 0)}**"
        ),
        (
            "- Top hiring employers: "
            f"{', '.join(demand.get('top_hiring_employers', []) or ['—'])}"
        ),
        "",
        "## Compensation",
    ]

    comp = brief.get("compensation", {})

    currency = comp.get("currency", "USD")
    period = comp.get("period", "annual")

    if comp.get("salary_median"):
        lines += [
            (
                f"- Median: **{currency} "
                f"{comp['salary_median']:,.0f}/{period[:2]}**"
            ),
            (
                f"- Middle 50%: {currency} "
                f"{comp.get('salary_p25', 0):,.0f} – "
                f"{currency} {comp.get('salary_p75', 0):,.0f}"
            ),
            (
                f"- Range: {currency} "
                f"{comp.get('salary_min', 0):,.0f} – "
                f"{currency} {comp.get('salary_max', 0):,.0f}"
            ),
            (
                f"- Salary disclosure rate: "
                f"{comp.get('disclosure_rate', 0) * 100:.0f}% "
                "of postings"
            ),
        ]

        if comp.get("note"):
            lines.append(f"- ⚠️ Note: {comp['note']}")

    else:
        lines.append("- No salary data available in postings")

    lines += [
        "",
        "## Top Skills",
    ]

    for skill in brief.get("top_skills", [])[:15]:
        lines.append(
            f"- {skill.get('skill', '')} "
            f"({skill.get('count', 0)} postings)"
        )

    lines += [
        "",
        "## Insights",
    ]

    for insight in brief.get("insights", []):
        badge = {
            "High": "🟢",
            "Medium": "🟡",
            "Low": "🔴",
        }.get(
            insight.get("confidence", ""),
            "⚪",
        )

        lines.append(
            f"- {badge} "
            f"**[{insight.get('confidence', '')}]** "
            f"{insight.get('finding', '')} "
            f"*(n={insight.get('postings_behind', 0)})*"
        )

    recommendations = brief.get("recommendations", {})

    lines += [
        "",
        "## Recommendations",
        (
            f"- **Suggested title:** "
            f"{recommendations.get('suggested_title', '')}"
        ),
        (
            f"- **Salary band:** "
            f"{recommendations.get('salary_band', '')}"
        ),
        (
            f"- **Lead skills:** "
            f"{', '.join(recommendations.get('top_skills', []))}"
        ),
        "",
        "## Run Notes",
        brief.get("run_notes", ""),
    ]

    return "\n".join(lines)
