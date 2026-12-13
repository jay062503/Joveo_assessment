# Talent Market Scout Agent — Design Write-up

## Architecture

### Graph and State

The agent is a `StateGraph` with eight nodes and two conditional edges. The state is a single `TypedDict` (`AgentState`) with every field typed and documented. I chose a flat TypedDict rather than nested models for state because LangGraph's reducer machinery works most reliably with flat dicts, and it keeps state mutations easy to trace.

```
START
  └─► intake
        └─► check_clarity
              ├─► [ambiguous] clarify  ──┐
              └─► [clear]    plan     ◄──┘
                                └─► fetch
                                      ├─► [too few] broaden ──► fetch (max 2 retries)
                                      └─► [enough]  analyse
                                                       └─► write_brief
                                                                 └─► END
```

**Why this structure:**  
- Each node does exactly one thing. `check_clarity` decides, `clarify` pauses, `plan` builds the search plan. Keeping decision logic in routing functions (not inside nodes) makes the graph readable from the edge definitions alone.
- `broaden → fetch` forms the retry loop. `retry_count` in state caps it at two iterations. The loop terminates whether we find enough postings or exhaust retries — the brief notes the shortfall either way.

### Key design choices

| Decision | Alternative considered | Why I chose this |
|---|---|---|
| Flat TypedDict state | Nested Pydantic state | Simpler reducer compatibility; fields are still typed |
| `interrupt_before=["clarify"]` | `interrupt_after` on check_clarity | Cleaner: the clarify node owns the user interaction, so the interrupt is co-located |
| `with_structured_output(MarketBrief)` | JSON parsing from free text | Pydantic validation catches schema drift at generation time, not at display time |
| Batch analysis (40 postings/batch) | Single pass | Stays within context window for >200 postings; results are merged by summing counters |
| Programmatic salary stats | LLM-computed stats | LLM is unreliable for arithmetic; compute p25/p75/median in Python, pass clean numbers to the brief prompt |

---

## Human-in-the-Loop

The clarification pause lives in `node_clarify`. The graph is compiled with `interrupt_before=["clarify"]`, so execution halts just before that node runs.

**How it works:**
1. `check_clarity` runs and sets `is_clear=False` and `clarifying_questions=[...]`.
2. The router sends execution to `"clarify"`, but the graph intercepts it at the interrupt boundary.
3. The caller (CLI or API) sees `snapshot.next = ["clarify"]` and surfaces the questions to the user.
4. The user submits answers. The caller calls `graph.invoke(Command(resume=answers), config)`.
5. `node_clarify` runs with the answers injected by `interrupt()`, merges them into state, and sets `is_clear=True`.
6. Execution continues to `plan` as normal.

The `MemorySaver` checkpointer persists state between the two `invoke` calls on the same `thread_id`. Without it, the resumed call would not see the state from the first run.

**When the pause is skipped:**  
If `check_clarity` sets `is_clear=True`, the conditional edge routes directly to `plan`. No interrupt fires. This covers unambiguous requests like "Data Analyst, Bangalore".

---

## Failure Modes (honest assessment)

**What the agent gets wrong:**

1. **Skill extraction quality depends on LLM.** The LLM sometimes misses skills buried in long job descriptions or over-counts terms that appear in company boilerplate. The fallback parser (direct dict parsing) is worse — it only extracts employer names and salaries, not skills.

2. **Salary normalisation is imperfect.** When postings mix hourly and annual figures, the LLM is instructed to convert hourly×2080, but it occasionally fails to do so consistently. The programmatic stats layer helps, but it cannot fix salary values the LLM parsed wrongly in the first place.

3. **Location-to-country mapping is a lookup table.** An unrecognised location defaults to "us". If a user types "Pune" or "Noida", the agent silently defaults to the US Adzuna index. This is noted in run_notes but not surfaced as a blocking warning.

4. **The ambiguity detector is heuristic.** It checks a fixed list of single-word ambiguous role names. A request like "PM, Seattle" would pass as clear, even though "PM" could mean Product Manager or Project Manager.

5. **Adzuna coverage varies by country.** India and some EU countries have fewer indexed postings than the US/UK. Niche roles in small markets may always trigger the retry loop and still produce thin briefs.

6. **No deduplication across retry batches for identical postings.** Dedup is by Adzuna posting ID, which is correct. But if a broadened search returns mostly the same jobs with slightly different IDs (Adzuna sometimes does this), counts can be inflated.

---

## What's Next

With more time I would build:

1. **Parallel batch analysis** using LangGraph's `Send` API — fan out all batches simultaneously and merge on completion. Currently batches run sequentially.

2. **A second human-in-the-loop pause** after `plan` where the user reviews and optionally edits the search plan (title variants, date range) before fetching.

3. **Long-term memory** via `LangGraph Store` — remember per-user preferences (preferred currency, typical seniority level) across runs so returning users don't have to repeat themselves.

4. **Richer salary normalisation** — a dedicated currency-conversion step using a live FX API so briefs for Indian roles can show both INR and USD without the user having to specify.

5. **Confidence calibration** — track over real runs whether High-confidence findings actually appear in independent data sources, and adjust the thresholds based on observed precision.
