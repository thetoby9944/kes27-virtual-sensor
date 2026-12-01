@echo off
rem Start or resume the protocol v1 sweep in the background: two hidden training processes share the GPU.
rem Logs are written to runs_protocol_v1\console\. KES27_Bericht.cmd shows the progress.
setlocal
cd /d "%~dp0"
if not defined KES27_PYTHON set "KES27_PYTHON=%~dp0.venv-cuda\Scripts\python.exe"
if not exist "%KES27_PYTHON%" (
    echo The CUDA Python environment was not found: %KES27_PYTHON%
    pause
    exit /b 1
)
powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'virtueller_sensor.train\.py' }) { exit 1 }"
if errorlevel 1 (
    echo The sweep is already running.
    pause
    exit /b 1
)
if not exist runs_protocol_v1\console mkdir runs_protocol_v1\console
for %%S in (1 2) do powershell -NoProfile -Command "Start-Process -WindowStyle Hidden -FilePath $env:KES27_PYTHON -ArgumentList '-u','virtueller_sensor\train.py','--shard','%%S/2' -RedirectStandardOutput 'runs_protocol_v1\console\shard-%%S.log' -RedirectStandardError 'runs_protocol_v1\console\shard-%%S.err'"
echo The sweep runs in the background. Logs: runs_protocol_v1\console\
