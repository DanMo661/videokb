@echo off
:loop
cd /d "%~dp0"
.venv\Scripts\python.exe -m videokb.server > data\server_detached.log 2>&1
timeout /t 5 /nobreak >nul
goto loop
