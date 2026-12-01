@echo off
rem Regenerate reports\ from runs_protocol_v1\ and open the results PDF.
setlocal
cd /d "%~dp0"
if not defined KES27_PYTHON set "KES27_PYTHON=%~dp0.venv-cuda\Scripts\python.exe"
"%KES27_PYTHON%" virtueller_sensor\report.py || (pause & exit /b 1)
start "" "reports\KES27_Protocol_v1_Results.pdf"
