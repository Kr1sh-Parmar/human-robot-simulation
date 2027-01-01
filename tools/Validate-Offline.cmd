@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Install the kit first with Install-Offline.cmd
    exit /b 1
)
".venv\Scripts\python.exe" -B tools\build_offline_release.py verify --allow-runtime-files --require-target
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip --isolated --disable-pip-version-check check
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" validation\verify_provenance.py
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m hrc_studio validate configs\foundation.json
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m hrc_studio run configs\foundation.json --steps 1000
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pytest -q tests\test_config.py tests\test_gym_adapter.py tests\test_rl_ppo.py
if errorlevel 1 exit /b 1
echo Smoke validation passed; this does not establish complete validation or safety certification.
exit /b 0
