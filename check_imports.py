"""Verify all modules import correctly without API keys."""
import os
# Provide dummy env vars so modules that read them at import time don't fail
os.environ.setdefault("OPENAI_API_KEY", "sk-test")
os.environ.setdefault("ADZUNA_APP_ID", "test")
os.environ.setdefault("ADZUNA_APP_KEY", "test")

import traceback

modules = [
    ("src.state", "AgentState"),
    ("src.schemas", "MarketBrief"),
    ("src.prompts", "CLARIFY_SYSTEM"),
    ("src.tools", "search_jobs"),
    ("src.llm", "get_llm"),
    ("src.nodes", "node_intake"),
    ("src.graph", "compile_graph"),
]

all_ok = True
for mod_name, attr in modules:
    try:
        mod = __import__(mod_name, fromlist=[attr])
        obj = getattr(mod, attr)
        print(f"OK: {mod_name}.{attr}")
    except Exception as e:
        print(f"FAIL: {mod_name}.{attr} — {e}")
        traceback.print_exc()
        all_ok = False

if all_ok:
    print("\nAll imports OK.")

    # Also test graph compilation
    try:
        from src.graph import compile_graph
        graph = compile_graph()
        print("Graph compiled successfully.")
        print("Nodes:", list(graph.nodes.keys()))
    except Exception as e:
        print(f"Graph compilation failed: {e}")
        traceback.print_exc()
