@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv. See docs\dataset-workbench\T1.md for setup instructions.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -E -s -B -X utf8 -m dataset_workbench %*
if errorlevel 1 pause
