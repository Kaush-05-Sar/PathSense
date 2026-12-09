@echo off
title PathSense Phone Server
cd /d "%~dp0"
echo Starting PathSense phone server...
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo ERROR: The project's Python environment was not found at:
    echo   "%~dp0.venv\Scripts\python.exe"
    echo Set up the environment by following the Setup section in README.md.
    pause
    exit /b 1
)
set HF_HUB_DISABLE_XET=1
".venv\Scripts\python.exe" -u server.py
if errorlevel 1 (
    echo.
    echo PathSense stopped with an error. See the message above.
)
pause
