@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo HRC Lab Studio environment is missing. Follow README.md installation instructions.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m hrc_studio studio configs\assembly_collaboration_adaptive_transfer.json
if errorlevel 1 pause




