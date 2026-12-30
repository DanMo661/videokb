@echo off
setlocal
cd /d "%~dp0"
title VideoKB Knowledge Base
if not exist ".venv\Scripts\python.exe" (
    echo [VideoKB] Virtual environment ".venv" not found.
    echo [VideoKB] Please run install.ps1 first:
    echo   powershell -ExecutionPolicy Bypass -File .\install.ps1
    echo.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m videokb.server
echo.
echo Server exited. You can close this window.
pause
