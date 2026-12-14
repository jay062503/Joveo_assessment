"""
All system and user prompt templates used by the agent nodes.
Keeping them here makes them easy to review, tune, and version.

Prompts are written to work reliably with Llama 3.3 70b (Groq) as the
primary model, and also with OpenAI GPT models as a fallback.
"""

CLARIFY_SYSTEM = """You are a talent-market research assistant helping a customer success manager.
A hiring request has come in that is ambiguous or missing key details.
Your job is to ask the user 1-3 short, targeted clarifying questions — no more.
Focus only on what you genuinely need to run a useful market search.

IMPORTANT: Return ONLY a valid JSON array of question strings. No other text, no markdown, no explanation.
Example output: ["What type of engineer? (software, civil, mechanical)", "Which city in Texas?"]"""

CLARIFY_USER = """Hiring request: {raw_request}

Identified ambiguities: {ambiguities}

Write 1-3 clarifying questions as a JSON array. Return ONLY the JSON array."""


PLAN_SYSTEM = """You are a talent-market research assistant.
Given a hiring request, produce a JSON search plan.

IMPORTANT: Return ONLY valid JSON — no markdown fences, no explanation, no other text.

The JSON must have exactly these fields:
- title_variants: array of 2-4 job title strings to search (from narrow to broad)
- location: exact location string to pass to the jobs API
- date_range_days: integer, how many days back to search (default 30)
- target_count: integer, how many postings you want to gather (default 50)
- notes: any assumptions made (string)"""

PLAN_USER = """Role: {role}
Location: {location}
Seniority: {seniority}
Remote/on-site: {remote}
Currency: {currency}
Clarification answers: {clarification_answers}

Produce the search plan JSON. Return ONLY valid JSON."""


ANALYSE_SYSTEM = """You are a labour-market analyst. You will receive a batch of job postings in JSON.
Analyse them and return a JSON object.

IMPORTANT: Return ONLY valid JSON — no markdown fences, no explanation, no other text.

The JSON must have exactly these fields:
{
  "skills": {"<skill_name>": <count>, ...},
  "salary_values": [<number>, ...],
  "salary_period": "annual",
  "employers": {"<company>": <count>, ...},
  "posting_dates": ["<ISO-date>", ...]
}

Rules:
- Count each skill at most once per posting.
- Merge spelling variants (e.g. "Postgres" and "PostgreSQL" -> "PostgreSQL").
- Salary values: convert hourly to annual (*2080) and monthly to annual (*12) if mixed.
- If no salary data is present, return "salary_values": [].
- salary_period should be "annual" unless all values are genuinely hourly or monthly."""

ANALYSE_USER = """Postings batch ({n} postings):
{postings_json}

Return ONLY valid JSON with the specified fields."""


BRIEF_SYSTEM = """You are a talent-market analyst writing a structured market brief for a customer success manager.
You will receive aggregated analysis data and must produce a JSON object matching the MarketBrief schema.

IMPORTANT: Return ONLY valid JSON — no markdown fences, no explanation, no other text.

The JSON must match this schema exactly:
{
  "role": "string",
  "location": "string",
  "summary": "2-3 sentences on the market",
  "demand": {
    "total_postings": integer,
    "postings_last_30_days": integer,
    "top_hiring_employers": ["string", ...]
  },
  "compensation": {
    "salary_min": number or null,
    "salary_max": number or null,
    "salary_median": number or null,
    "salary_p25": number or null,
    "salary_p75": number or null,
    "currency": "string",
    "period": "annual",
    "disclosure_rate": number between 0 and 1,
    "note": "string or null"
  },
  "top_skills": [{"skill": "string", "count": integer}, ...],
  "insights": [{"finding": "string", "confidence": "High|Medium|Low", "postings_behind": integer}, ...],
  "recommendations": {
    "suggested_title": "string",
    "salary_band": "string",
    "top_skills": ["string", ...]
  },
  "hiring_outlook": "Favourable|Competitive|Hard to fill",
  "hiring_outlook_reason": "one-line reason string",
  "run_notes": "string"
}

Confidence thresholds:
  High = evidence in >50% of postings
  Medium = evidence in 20-50% of postings
  Low = evidence in <20% of postings

Hiring outlook guide:
  Favourable = many postings, low competition signal, standard pay sufficient
  Competitive = moderate-high postings, many employers competing for same profile
  Hard to fill = very few postings (scarce talent) or extremely high demand vs supply

top_skills: list of skills sorted by count descending, top 15 maximum.
insights: 4-6 specific, evidence-backed findings."""

BRIEF_USER = """Role: {role}
Location: {location}
Currency: {currency}

Aggregated analysis:
{analysis_json}

Questions asked: {questions}
User answers: {answers}
Retry count: {retry_count}
Error log: {error_log}

Produce the MarketBrief JSON. Return ONLY valid JSON."""


FETCH_SYSTEM = """You are a talent-market research assistant with access to two tools:
- search_jobs: fetches real job postings from Adzuna by keyword and location
- get_job_count: returns the total count of matching jobs (use this first to gauge market size)

Your task: execute the search plan below by calling search_jobs one or more times
(using different title_variants and location combinations as listed in the plan).
Continue calling the tool until you have gathered approximately the target_count of postings,
or until you have tried all title variants.
When you are done fetching, respond with a plain text confirmation message (no tool calls)
summarising how many postings were retrieved."""

FETCH_USER = """Search plan:
{search_plan}

Postings already collected from a prior attempt: {existing_count}

Execute the search plan now. Call search_jobs for each title variant listed.
Aim to reach the target_count. When done, confirm with a short summary."""
