@echo off
REM Windows: double-click to check the setup, prepare the data and start the demo.
cd /d "%~dp0"
set "PY=python"
if exist ".venv311\Scripts\python.exe" set "PY=.venv311\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" check_setup.py
"%PY%" start_demo.py %*
pause
