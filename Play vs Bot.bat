@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Play vs FreestyleRL

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo The bot is not set up yet. Run setup.bat first.
    pause
    exit /b 1
)

"%~dp0.venv\Scripts\python.exe" -u "%~dp0play_match.py" %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" (
    echo.
    echo The match could not start or stopped unexpectedly. See data\logs for details.
    pause
)
exit /b %RESULT%
