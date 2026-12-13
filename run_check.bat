@echo off
cd /d c:\Users\HP\Desktop\joveo
python check_imports.py > import_check.txt 2>&1
echo exit code: %ERRORLEVEL% >> import_check.txt
