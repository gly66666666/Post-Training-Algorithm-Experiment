@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
if not defined TASK_PYTHON set "TASK_PYTHON=python"
"%TASK_PYTHON%" scripts\run_quality_session.py --check-only
if errorlevel 1 goto failed
if "%~1"=="" goto done
"%TASK_PYTHON%" scripts\diagnose_reading.py weights --archive "%~1" --output outputs\eos-diagnosis
if errorlevel 1 goto failed
:done
echo [done] Offline checks finished. No real model inference or GPU training was run.
exit /b 0
:failed
echo [failed] Preserve the log above. No cloud training was started.
exit /b 1
