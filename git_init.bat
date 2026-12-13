@echo off
cd /d c:\Users\HP\Desktop\joveo
git init > git_log.txt 2>&1
git add . >> git_log.txt 2>&1
git commit -m "Initial commit: Talent Market Scout Agent

- LangGraph StateGraph with 8 nodes and typed AgentState
- Human-in-the-loop clarification pause using interrupt()/Command(resume=)
- MemorySaver checkpointer for thread persistence
- Two conditional edges: clarity check and posting sufficiency
- Adzuna API wrapped as LangChain @tool (search_jobs, get_job_count)
- Pydantic structured output via MarketBrief schema
- Batch analysis (40 postings/batch) for large result sets
- Graceful fallback for API errors, sparse data, and LLM failures
- FastAPI backend with clarification-aware web UI
- Two sample runs: Data Analyst/Bangalore and Engineer/Texas
- README, WRITEUP and .env.example" >> git_log.txt 2>&1
echo Done >> git_log.txt
