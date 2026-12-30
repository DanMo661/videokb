@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [VideoKB] Virtual environment ".venv" not found. Run install.ps1 first:
    echo   powershell -ExecutionPolicy Bypass -File .\install.ps1
    pause
    exit /b 1
)
if not exist data mkdir data
:loop
".venv\Scripts\python.exe" -m videokb.server > data\server_detached.log 2>&1
timeout /t 5 /nobreak >nul
goto loop
