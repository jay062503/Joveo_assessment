# Talent Market Scout Agent

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief — open roles, compensation ranges, in-demand skills, and hiring outlook.

---

## What it does

1. **Intake** — accepts a role and location (plus optional seniority / remote / currency).
2. **Clarify** — if the request is ambiguous (e.g. "Engineer, Texas"), the agent pauses and asks the user 1–3 targeted questions, then resumes.
3. **Plan & Fetch** — generates a search plan (title variants, date range) and fetches real job postings from the Adzuna API.
4. **Broaden** — if fewer than 10 relevant postings are found, the agent widens the search and retries (at most twice).
5. **Analyse** — passes postings to an LLM in batches (up to 40 each), extracts skills, employers and salary data, then merges results.
6. **Brief** — produces a structured `MarketBrief` via Pydantic-validated structured output, rendered as both JSON and Markdown.

---

## Project structure

```
.
├── src/
│   ├── __init__.py
│   ├── state.py          # AgentState TypedDict — every field documented
│   ├── schemas.py        # Pydantic output models (MarketBrief, Insight, etc.)
│   ├── tools.py          # LangChain @tool wrappers for the Adzuna API
│   ├── nodes.py          # All graph node functions
│   ├── graph.py          # StateGraph definition, routing functions, compile_graph()
│   ├── prompts.py        # All prompt templates
│   └── llm.py            # LLM initialisation (OpenAI default, Anthropic optional)
├── api/
│   ├── main.py           # FastAPI backend (POST /run, POST /resume/{id}, GET /status/{id})
│   └── ui.html           # Minimal web UI with clarification panel
├── samples/
│   ├── Data_Analyst_Bangalore.json        # Sample 1 — clear request, no pause
│   ├── Data_Analyst_Bangalore.md
│   ├── Data_Analyst_Bangalore_transcript.json
│   ├── Engineer_Texas.json                # Sample 2 — ambiguous, clarification triggered
│   ├── Engineer_Texas.md
│   └── Engineer_Texas_transcript.json
├── run_agent.py          # CLI entry-point
├── WRITEUP.md            # Architecture & design write-up
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd talent-market-scout
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and fill in:

| Variable | Where to get it |
|---|---|
| `OPENAI_API_KEY` | [platform.openai.com](https://platform.openai.com) |
| `ADZUNA_APP_ID` | [developer.adzuna.com](https://developer.adzuna.com) (free) |
| `ADZUNA_APP_KEY` | Same as above |

> **Never commit your `.env` file.** It is in `.gitignore`.

### 3. (Optional) Use Anthropic instead of OpenAI

```env
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-3-5-haiku-20241022
```

---

## Running

### CLI (recommended for demos)

```bash
# Clear request — goes straight through, no pause
python run_agent.py --role "Data Analyst" --location "Bangalore" --currency INR --save

# Ambiguous request — triggers clarification pause
python run_agent.py --role "Engineer" --location "Texas" --save

# Interactive mode (prompts for input)
python run_agent.py
```

The `--save` flag writes JSON, Markdown and a transcript to `samples/`.

### Web UI

```bash
uvicorn api.main:app --reload --port 8000
```

Then open [http://localhost:8000](http://localhost:8000).

The web UI handles the human-in-the-loop pause: when the agent needs clarification, a panel appears with the questions and a text area for answers.

---

## Graph architecture

```
START → intake → check_clarity
                      │
              [ambiguous] ──► clarify (interrupt) ──┐
              [clear]                               │
                      └──────────────────────────► plan → fetch
                                                              │
                                               [too few] ──► broaden → fetch (max 2 retries)
                                               [enough]  ──► analyse → write_brief → END
```

Two routing decisions:
- **Request clear?** Conditional edge after `check_clarity` — go to `clarify` or skip to `plan`.
- **Enough postings?** Conditional edge after `fetch` — go to `broaden` or proceed to `analyse`.

---

## Technical requirements met

| Requirement | Implementation |
|---|---|
| `StateGraph` with typed state | `src/state.py` — `AgentState` TypedDict, all fields documented |
| `interrupt()` + `Command(resume=...)` | `src/nodes.py:node_clarify`, `run_agent.py` |
| `MemorySaver` checkpointer | `src/graph.py:compile_graph()` |
| Conditional edges for both routing decisions | `src/graph.py:route_after_clarity_check`, `route_after_fetch` |
| Jobs API as LangChain `@tool` | `src/tools.py:search_jobs`, `get_job_count` |
| Structured output via Pydantic | `src/schemas.py:MarketBrief`, `llm.with_structured_output(MarketBrief)` |
| Batch analysis for >200 postings | `src/nodes.py:node_analyse` — batches of 40, results merged |
| Edge case handling | Retry loop, fallback brief, salary normalisation notes, API error retry |
| Web UI | `api/main.py` + `api/ui.html` |

---

## Known limitations

- **Location mapping** defaults to US for unrecognised locations (noted in run_notes).
- **Adzuna coverage** is thinner for some countries and niche roles — the agent notes this in the brief.
- **Salary disclosure** is typically 40–60%; compensation figures are directional, not definitive.
- **Skill extraction** depends on LLM quality; rare spelling variants may not always be merged.
- See `WRITEUP.md` for a full honest assessment of failure modes.

---

## Sample runs

| Run | Request | Clarification triggered? | Output |
|---|---|---|---|
| 1 | `Data Analyst, Bangalore` | No | `samples/Data_Analyst_Bangalore.*` |
| 2 | `Engineer, Texas` | Yes — 2 questions | `samples/Engineer_Texas.*` |
