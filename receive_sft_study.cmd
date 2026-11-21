@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
if defined POSTTRAIN_PYTHON goto custom
if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" goto bundled
py -3 -c "import sys; sys.exit(sys.version_info < (3,11))" >nul 2>nul
if not errorlevel 1 goto launcher
python -c "import sys; sys.exit(sys.version_info < (3,11))" >nul 2>nul
if errorlevel 1 goto missing
python -u receive_sft_study.py %*
goto done
:custom
"%POSTTRAIN_PYTHON%" -u receive_sft_study.py %*
goto done
:bundled
"%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -u receive_sft_study.py %*
goto done
:launcher
py -3 -u receive_sft_study.py %*
goto done
:missing
echo Python 3.11 or later is required.
pause
exit /b 2
:done
set "SFT_DOWNLOAD_EXIT=%ERRORLEVEL%"
pause
exit /b %SFT_DOWNLOAD_EXIT%
