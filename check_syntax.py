import ast, os

files = [
    'src/state.py',
    'src/schemas.py',
    'src/tools.py',
    'src/prompts.py',
    'src/llm.py',
    'src/nodes.py',
    'src/graph.py',
    'run_agent.py',
    'api/main.py',
]

all_ok = True
for f in files:
    try:
        with open(f, encoding='utf-8') as fh:
            ast.parse(fh.read())
        print(f"OK: {f}")
    except SyntaxError as e:
        print(f"SYNTAX ERROR in {f}: {e}")
        all_ok = False

if all_ok:
    print("\nAll files passed syntax check.")
else:
    print("\nSome files have syntax errors.")
