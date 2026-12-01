@echo off
setlocal
set "KES27_PYTHON=%~dp0.venv-cuda\Scripts\pythonw.exe"
if not exist "%KES27_PYTHON%" (
    echo Die CUDA-Python-Umgebung wurde neben dieser Datei nicht gefunden.
    pause
    exit /b 1
)
start "" "%KES27_PYTHON%" "%~dp0virtueller_sensor\run_protocol_background.py"
