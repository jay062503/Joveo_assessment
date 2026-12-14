"""
CLI entry-point for the Talent Market Scout Agent.

Usage:
    python run_agent.py --role "Data Analyst" --location "Bangalore"
    python run_agent.py --role "Engineer" --location "Texas"
    python run_agent.py  (interactive mode — will prompt for input)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()


def _check_env() -> None:
    missing = []
    provider = os.environ.get("LLM_PROVIDER", "groq").lower()
    if provider == "groq" and not os.environ.get("GROQ_API_KEY"):
        missing.append("GROQ_API_KEY")
    elif provider == "openai" and not os.environ.get("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    elif provider == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        missing.append("ANTHROPIC_API_KEY")
    if not os.environ.get("ADZUNA_APP_ID"):
        missing.append("ADZUNA_APP_ID")
    if not os.environ.get("ADZUNA_APP_KEY"):
        missing.append("ADZUNA_APP_KEY")
    if missing:
        print(f"[ERROR] Missing environment variables: {', '.join(missing)}")
        print("Copy .env.example to .env and fill in your keys.")
        sys.exit(1)


def run(role: str, location: str, seniority: str = "", remote: str = "",
        currency: str = "USD", save_output: bool = False, output_dir: str = "samples") -> dict:
    """Run the full agent and return the brief dict."""
    from src.graph import compile_graph

    graph = compile_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "role": role,
        "location": location,
        "seniority": seniority,
        "remote": remote,
        "currency": currency,
        "raw_request": f"{role}, {location}",
    }

    print(f"\n{'='*60}")
    print(f"  Talent Market Scout Agent")
    print(f"  Role: {role}  |  Location: {location}")
    print(f"{'='*60}\n")

    # ── First run ──────────────────────────────────────────────────────────────
    print("⟳ Running agent (intake → clarity check)…")
    result = graph.invoke(initial_state, config)

    # ── Handle interrupts (clarification pause) ────────────────────────────────
    while True:
        snapshot = graph.get_state(config)
        if snapshot.next and "clarify" in snapshot.next:
            # Surface questions to the user
            interrupt_data = None
            for task in snapshot.tasks:
                if hasattr(task, 'interrupts') and task.interrupts:
                    interrupt_data = task.interrupts[0].value
                    break

            if interrupt_data:
                print("\n📋 The agent needs clarification:\n")
                for q in interrupt_data.get("questions", []):
                    print(f"   {q}")
                print()
                answers = input("Your answers: ").strip()
            else:
                # Fallback: show questions from state
                questions = snapshot.values.get("clarifying_questions", [])
                print("\n📋 The agent needs clarification:\n")
                for q in questions:
                    print(f"   {q}")
                print()
                answers = input("Your answers: ").strip()

            print("\n⟳ Resuming with your answers…")
            result = graph.invoke(Command(resume=answers), config)
        else:
            break

    # ── Extract output ─────────────────────────────────────────────────────────
    final_state = graph.get_state(config).values
    brief_json_str = final_state.get("brief_json", "")
    brief_md = final_state.get("brief_markdown", "")
    error_log = final_state.get("error_log", [])

    if error_log:
        print("\n⚠️  Warnings during run:")
        for e in error_log:
            print(f"   • {e}")

    if brief_md:
        print("\n" + brief_md)
    else:
        print("\n[No brief generated]")

    # ── Save to disk ───────────────────────────────────────────────────────────
    if save_output and brief_json_str:
        out = Path(output_dir)
        out.mkdir(exist_ok=True)
        safe_role = role.replace(" ", "_").replace("/", "-")
        safe_loc = location.replace(" ", "_").replace("/", "-")
        prefix = f"{safe_role}_{safe_loc}"
        (out / f"{prefix}.json").write_text(brief_json_str, encoding="utf-8")
        (out / f"{prefix}.md").write_text(brief_md, encoding="utf-8")
        # Save run transcript
        transcript = {
            "role": role,
            "location": location,
            "clarifying_questions": final_state.get("clarifying_questions", []),
            "clarification_answers": final_state.get("clarification_answers", ""),
            "postings_analysed": final_state.get("postings_count", 0),
            "retry_count": final_state.get("retry_count", 0),
            "error_log": error_log,
        }
        (out / f"{prefix}_transcript.json").write_text(
            json.dumps(transcript, indent=2), encoding="utf-8"
        )
        print(f"\n💾 Saved to {out}/{prefix}.[json|md|transcript.json]")

    return json.loads(brief_json_str) if brief_json_str else {}


def main():
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--role", default="", help="Job role, e.g. 'Data Analyst'")
    parser.add_argument("--location", default="", help="Location, e.g. 'Bangalore'")
    parser.add_argument("--seniority", default="", help="Seniority level, e.g. 'senior'")
    parser.add_argument("--remote", default="", help="'remote', 'on-site', or 'hybrid'")
    parser.add_argument("--currency", default="USD", help="Salary currency, e.g. 'USD', 'INR'")
    parser.add_argument("--save", action="store_true", help="Save output to samples/ folder")
    parser.add_argument("--output-dir", default="samples", help="Output folder for saved results")
    args = parser.parse_args()

    _check_env()

    role = args.role or input("Enter role (e.g. 'Data Analyst'): ").strip()
    location = args.location or input("Enter location (e.g. 'Bangalore'): ").strip()

    run(
        role=role,
        location=location,
        seniority=args.seniority,
        remote=args.remote,
        currency=args.currency,
        save_output=args.save,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
