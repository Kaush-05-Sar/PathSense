@echo off
cd /d "%~dp0"
set HF_HUB_DISABLE_XET=1
".venv\Scripts\python.exe" server.py
pause
