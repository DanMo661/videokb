@echo off
:loop
cd /d "%~dp0"
if not exist data mkdir data
.venv\Scripts\python.exe -m videokb.server > data\server_detached.log 2>&1
timeout /t 5 /nobreak >nul
goto loop
