"""
Minimal FastAPI backend that exposes the Talent Market Scout Agent
over HTTP with Server-Sent Events for streaming progress updates.

Endpoints:
  POST /run          — start a run, returns thread_id
  GET  /status/{id}  — get current state/output
  POST /resume/{id}  — resume after a clarification interrupt
  GET  /             — serve the HTML UI
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

# Import graph lazily so the module can be imported for testing without keys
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

# In-memory thread store (MemorySaver handles actual state)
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


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/run")
async def start_run(req: RunRequest):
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

    graph = get_graph()
    try:
        graph.invoke(initial_state, config)
    except Exception as exc:
        _active_threads[thread_id]["status"] = "error"
        _active_threads[thread_id]["error"] = str(exc)
        raise HTTPException(status_code=500, detail=str(exc))

    snapshot = graph.get_state(config)
    needs_clarification = bool(snapshot.next and "clarify" in snapshot.next)

    if needs_clarification:
        questions = snapshot.values.get("clarifying_questions", [])
        _active_threads[thread_id]["status"] = "awaiting_clarification"
        return {
            "thread_id": thread_id,
            "status": "awaiting_clarification",
            "questions": questions,
        }

    # Completed without interrupt
    state_values = snapshot.values
    _active_threads[thread_id]["status"] = "complete"
    return {
        "thread_id": thread_id,
        "status": "complete",
        "brief_json": state_values.get("brief_json", ""),
        "brief_markdown": state_values.get("brief_markdown", ""),
        "error_log": state_values.get("error_log", []),
    }


@app.post("/resume/{thread_id}")
async def resume_run(thread_id: str, req: ResumeRequest):
    if thread_id not in _active_threads:
        raise HTTPException(status_code=404, detail="Thread not found")

    from langgraph.types import Command

    config = _active_threads[thread_id]["config"]
    graph = get_graph()

    try:
        graph.invoke(Command(resume=req.answers), config)
    except Exception as exc:
        _active_threads[thread_id]["status"] = "error"
        raise HTTPException(status_code=500, detail=str(exc))

    snapshot = graph.get_state(config)
    state_values = snapshot.values
    _active_threads[thread_id]["status"] = "complete"

    return {
        "thread_id": thread_id,
        "status": "complete",
        "brief_json": state_values.get("brief_json", ""),
        "brief_markdown": state_values.get("brief_markdown", ""),
        "error_log": state_values.get("error_log", []),
    }


@app.get("/status/{thread_id}")
async def get_status(thread_id: str):
    if thread_id not in _active_threads:
        raise HTTPException(status_code=404, detail="Thread not found")

    config = _active_threads[thread_id]["config"]
    graph = get_graph()
    snapshot = graph.get_state(config)
    values = snapshot.values

    return {
        "thread_id": thread_id,
        "status": _active_threads[thread_id]["status"],
        "postings_count": values.get("postings_count", 0),
        "retry_count": values.get("retry_count", 0),
        "brief_json": values.get("brief_json", ""),
        "brief_markdown": values.get("brief_markdown", ""),
        "error_log": values.get("error_log", []),
    }


@app.get("/")
async def serve_ui():
    ui_path = Path(__file__).parent / "ui.html"
    if ui_path.exists():
        return FileResponse(str(ui_path))
    return JSONResponse({"message": "Talent Market Scout Agent API", "docs": "/docs"})


@app.get("/health")
async def health():
    return {"status": "ok"}
