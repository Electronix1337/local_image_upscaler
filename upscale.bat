@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "VENV_PY=%SCRIPT_DIR%.venv\Scripts\python.exe"

if exist "%VENV_PY%" (
    "%VENV_PY%" "%SCRIPT_DIR%upscale.py" %*
) else (
    python "%SCRIPT_DIR%upscale.py" %*
)

set "EXIT_CODE=%ERRORLEVEL%"
if "%~1"=="" pause
if /I "%~1"=="--interactive" pause
if /I "%~1"=="-i" pause
exit /b %EXIT_CODE%
