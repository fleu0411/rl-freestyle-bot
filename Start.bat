@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if exist "%~dp0FreestyleBot.exe" (
    start "" "%~dp0FreestyleBot.exe" %*
    exit /b 0
)

if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0launcher_gui.py" %*
    exit /b 0
)

where pyw >nul 2>&1
if not errorlevel 1 (
    start "" pyw -3 "%~dp0launcher_gui.py" %*
    exit /b 0
)

where pythonw >nul 2>&1
if not errorlevel 1 (
    start "" pythonw "%~dp0launcher_gui.py" %*
    exit /b 0
)

rem First run from source without the packaged app or Python.
call "%~dp0setup.bat" --yes
if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0launcher_gui.py" %*
    exit /b 0
)
echo Could not open the desktop app.
pause
exit /b 1
