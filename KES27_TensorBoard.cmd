@echo off
cd /d "%~dp0"
".venv-cuda\Scripts\python.exe" -u "virtueller_sensor\live_tensorboard.py" --open
if errorlevel 1 pause
