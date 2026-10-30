@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
if not defined TASK_PYTHON if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" set "TASK_PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not defined TASK_PYTHON set "TASK_PYTHON=python"
set "TASK_MODEL_ARCHIVE=%~1"
if not defined TASK_MODEL_ARCHIVE set "TASK_MODEL_ARCHIVE=D:\download\reading-models-20261017-102118-cf7c00.zip"
"%TASK_PYTHON%" -B scripts\preflight_quality.py --archive "%TASK_MODEL_ARCHIVE%" --session-root outputs\quality-eos-session-20261030 --output outputs\local-readiness\preflight.json
set "TASK_EXIT=%ERRORLEVEL%"
echo [report] outputs\local-readiness\preflight.json
echo [scope] Offline source/data/disk checks only. No installation, CUDA check, training or full archive verification.
exit /b %TASK_EXIT%
