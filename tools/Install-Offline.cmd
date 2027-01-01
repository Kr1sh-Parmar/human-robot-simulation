@echo off
setlocal
cd /d "%~dp0"
echo HRC Lab Studio private offline development kit
if exist ".venv" (
    echo Existing .venv found. No overwrite attempted.
    echo To reinstall, extract a new copy of the original kit to a new folder.
    exit /b 1
)
set "PY_CMD=python"
where py >nul 2>&1
if not errorlevel 1 (
    py -3.12 -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py -3.12"
)
%PY_CMD% -B tools\build_offline_release.py verify --require-target
if errorlevel 1 goto :fail
if not exist ".build-tmp" mkdir ".build-tmp"
if not exist ".build-tmp" goto :fail
set "TEMP=%CD%\.build-tmp"
set "TMP=%CD%\.build-tmp"
set "PYTHONNOUSERSITE=1"
%PY_CMD% -B -m venv .venv
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" -m pip --isolated --disable-pip-version-check install --no-index --find-links "%CD%\wheelhouse" --no-deps -r requirements-lock.txt -r requirements-gymnasium-lock.txt
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" -m pip --isolated --disable-pip-version-check install --no-index --find-links "%CD%\wheelhouse" --no-deps --no-build-isolation -e .
if errorlevel 1 goto :fail
call Validate-Offline.cmd
if errorlevel 1 goto :fail
echo Offline development environment and smoke checks passed. Run Launch-Studio.cmd.
exit /b 0
:fail
echo Installation or validation failed; any partial .venv is retained.
echo Do not edit the locked inputs. Extract a fresh kit to retry.
exit /b 1
