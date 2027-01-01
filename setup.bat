@echo off
setlocal
set "ARGS="
:loop
if "%~1"=="" goto run
if /I "%~1"=="--yes" (
    set "ARGS=%ARGS% -Silent"
) else if /I "%~1"=="-y" (
    set "ARGS=%ARGS% -Silent"
) else (
    set "ARGS=%ARGS% %~1"
)
shift
goto loop

:run
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %ARGS%
exit /b %ERRORLEVEL%
