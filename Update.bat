@echo off
setlocal EnableExtensions
set "PY=%~dp0.venv\Scripts\python.exe"
set "ARGS="
:loop
if "%~1"=="" goto run
if /I "%~1"=="--yes" (set "ARGS=%ARGS% --yes") else if /I "%~1"=="-y" (set "ARGS=%ARGS% --yes") else if /I "%~1"=="--resume" (set "ARGS=%ARGS% --resume") else (set "ARGS=%ARGS% %~1")
shift
goto loop
:run
if not exist "%PY%" (
  echo Python environment not found. See README for manual update instructions.
  exit /b 1
)
"%PY%" -u "%~dp0scripts\update.py" --root "%~dp0." %ARGS% & exit /b
