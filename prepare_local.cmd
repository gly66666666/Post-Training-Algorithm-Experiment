@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
if defined POSTTRAIN_PYTHON goto custom_python
where py >nul 2>nul
if not errorlevel 1 goto py_launcher
if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" goto bundled_python
python scripts\run_next_session.py --check-only
goto checked
:custom_python
"%POSTTRAIN_PYTHON%" scripts\run_next_session.py --check-only
goto checked
:py_launcher
py -3 scripts\run_next_session.py --check-only
goto checked
:bundled_python
"%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" scripts\run_next_session.py --check-only
:checked
set TASK_EXIT=%ERRORLEVEL%
if not "%TASK_EXIT%"=="0" echo [failed] See the output above. No GPU training was started.
if "%TASK_EXIT%"=="0" echo [passed] Local checks complete. Read docs/13-next-session.md before renting.
pause
exit /b %TASK_EXIT%
