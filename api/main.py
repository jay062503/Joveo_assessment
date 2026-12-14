"""
Minimal FastAPI backend that exposes the Talent Market Scout Agent
over HTTP.

Endpoints:
  POST /run          — start a run; returns thread_id immediately
  GET  /status/{id}  — poll for current state / completed output
  POST /resume/{id}  — resume after a clarification interrupt
  GET  /             — serve the HTML UI
  GET  /health       — liveness check

The agent graph is CPU/IO-bound and can take several minutes (Groq
rate-limit delays).  It runs in a ThreadPoolExecutor so it never
blocks the uvicorn event loop.
"""

from __future__ import annotations

import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

load_dotenv()

# One background worker at a time is enough — Groq is the bottleneck.
_executor = ThreadPoolExecutor(max_workers=2)

# Import graph lazily so the module can be imported for testing without keys.
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        from src.graph import compile_graph
        _graph = compile_graph()
    return _graph


app = FastAPI(title="Talent Market Scout Agent", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Thread store: thread_id → { status, config, error? }
# Actual graph state lives in the MemorySaver checkpointer.
_active_threads: dict[str, dict] = {}


# ─── Request / Response models ────────────────────────────────────────────────

class RunRequest(BaseModel):
    role: str
    location: str
    seniority: Optional[str] = ""
    remote: Optional[str] = ""
    currency: Optional[str] = "USD"


class ResumeRequest(BaseModel):
    answers: str


# ─── Background worker ────────────────────────────────────────────────────────

def _run_graph(thread_id: str, initial_state: dict) -> None:
    """
    Execute the full agent graph in a background thread.

    Updates _active_threads[thread_id] when done so /status can report it.
    """
    config = _active_threads[thread_id]["config"]
    graph = get_graph()

    try:
        graph.invoke(initial_state, config)
    except Exception as exc:
        _active_threads[thread_id]["status"] = "error"
        _active_threads[thread_id]["error"] = str(exc)
        return

    snapshot = graph.get_state(config)
    needs_clarification = bool(snapshot.next and "clarify" in snapshot.next)

    if needs_clarification:
        _active_threads[thread_id]["status"] = "awaiting_clarification"
    else:
        _active_threads[thread_id]["status"] = "complete"


def _resume_graph(thread_id: str, answers: str) -> None:
    """Resume a paused graph after the user supplies clarification answers."""
    from langgraph.types import Command

    config = _active_threads[thread_id]["config"]
    graph = get_graph()

    try:
        graph.invoke(Command(resume=answers), config)
    except Exception as exc:
        _active_threads[thread_id]["status"] = "error"
        _active_threads[thread_id]["error"] = str(exc)
        return

    _active_threads[thread_id]["status"] = "complete"


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/run")
async def start_run(req: RunRequest):
    """
    Start a new agent run.

    Returns immediately with thread_id and status="running".
    Poll GET /status/{thread_id} to track progress.
    """
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "role": req.role,
        "location": req.location,
        "seniority": req.seniority or "",
        "remote": req.remote or "",
        "currency": req.currency or "USD",
        "raw_request": f"{req.role}, {req.location}",
    }

    _active_threads[thread_id] = {"status": "running", "config": config}

    # Submit to background thread — do NOT await.
    _executor.submit(_run_graph, thread_id, initial_state)

    return {"thread_id": thread_id, "status": "running"}


@app.post("/resume/{thread_id}")
async def resume_run(thread_id: str, req: ResumeRequest):
    """
    Supply clarification answers and resume the paused graph.

    Returns immediately; poll /status to track progress.
    """
    if thread_id not in _active_threads:
        raise HTTPException(status_code=404, detail="Thread not found")

    entry = _active_threads[thread_id]
    if entry["status"] != "awaiting_clarification":
        raise HTTPException(
            status_code=400,
            detail=f"Thread is not awaiting clarification (status: {entry['status']})",
        )

    entry["status"] = "running"
    _executor.submit(_resume_graph, thread_id, req.answers)

    return {"thread_id": thread_id, "status": "running"}


@app.get("/status/{thread_id}")
async def get_status(thread_id: str):
    """
    Poll the current state of a run.

    Possible status values:
      running               — agent is still working
      awaiting_clarification — agent paused; check 'questions' field
      complete              — brief ready; check 'brief_json' / 'brief_markdown'
      error                 — unrecoverable failure; check 'error' field
    """
    if thread_id not in _active_threads:
        raise HTTPException(status_code=404, detail="Thread not found")

    entry = _active_threads[thread_id]
    status = entry["status"]

    # Base response.
    response: dict = {"thread_id": thread_id, "status": status}

    if status == "error":
        response["error"] = entry.get("error", "Unknown error")
        return response

    # Read graph state from the checkpointer.
    graph = get_graph()
    config = entry["config"]
    snapshot = graph.get_state(config)
    values = snapshot.values

    response["postings_count"] = values.get("postings_count", 0)
    response["retry_count"] = values.get("retry_count", 0)
    response["error_log"] = values.get("error_log", [])

    if status == "awaiting_clarification":
        response["questions"] = values.get("clarifying_questions", [])

    if status == "complete":
        response["brief_json"] = values.get("brief_json", "")
        response["brief_markdown"] = values.get("brief_markdown", "")

    return response


@app.get("/")
async def serve_ui():
    ui_path = Path(__file__).parent / "ui.html"
    if ui_path.exists():
        return FileResponse(str(ui_path))
    return JSONResponse(
        {"message": "Talent Market Scout Agent API", "docs": "/docs"}
    )


@app.get("/health")
async def health():
    return {"status": "ok"}
