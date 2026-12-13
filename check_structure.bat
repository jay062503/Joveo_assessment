@echo off
cd /d c:\Users\HP\Desktop\joveo
python -c "
import os
for root, dirs, files in os.walk('.'):
    dirs[:] = [d for d in dirs if d not in ['__pycache__', '.git', 'venv', '.venv']]
    level = root.replace('.', '').count(os.sep)
    indent = '  ' * level
    print(f'{indent}{os.path.basename(root)}/')
    sub = '  ' * (level + 1)
    for f in sorted(files):
        if not f.endswith('.pyc'):
            print(f'{sub}{f}')
" > structure.txt 2>&1
