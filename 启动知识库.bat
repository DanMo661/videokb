@echo off
cd /d "%~dp0"
title VideoKB Knowledge Base
".venv\Scripts\python.exe" -m videokb.server
echo.
echo Server exited. You can close this window.
pause
