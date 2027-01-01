@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Watch Freestyle Bot (Solo DFH Stadium)

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo The bot is not set up yet. Run setup.bat first.
    pause
    exit /b 1
)

set "RLBOT5_DIR=%LOCALAPPDATA%\RLBot5"
"%~dp0.venv\Scripts\python.exe" -u "%~dp0watch_freestyle.py" %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" (
    echo.
    echo The freestyle match could not start or stopped unexpectedly. See data\logs for details.
    pause
)
exit /b %RESULT%
