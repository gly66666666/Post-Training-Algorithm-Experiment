@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
if defined POSTTRAIN_PYTHON goto custom_python
if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" goto bundled_python
py -3 -c "import sys; sys.exit(sys.version_info < (3,11))" >nul 2>nul
if not errorlevel 1 goto py_launcher
python -c "import sys; sys.exit(sys.version_info < (3,11))" >nul 2>nul
if errorlevel 1 goto no_python
python scripts\run_reading_session.py --check-only
goto checked
:custom_python
"%POSTTRAIN_PYTHON%" scripts\run_reading_session.py --check-only
goto checked
:py_launcher
py -3 scripts\run_reading_session.py --check-only
goto checked
:bundled_python
"%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" scripts\run_reading_session.py --check-only
:checked
set TASK_EXIT=%ERRORLEVEL%
if not "%TASK_EXIT%"=="0" echo [failed] See the output above. No GPU training was started.
if "%TASK_EXIT%"=="0" echo [passed] Legacy local checks complete. See docs/README.md for the current SFT workflow.
pause
exit /b %TASK_EXIT%
:no_python
echo [failed] Python 3.11+ was not found. Install Python or set POSTTRAIN_PYTHON to python.exe.
pause
exit /b 2
