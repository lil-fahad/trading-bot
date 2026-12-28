@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
where py >nul 2>nul || (echo Install Python 3.12 from https://www.python.org/downloads/ and run this again.& exit /b 2)
if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv || (echo Python 3.12 is required.& exit /b 2)
.venv\Scripts\python.exe scripts\local.py setup || exit /b 1
.venv\Scripts\python.exe -m pip install --disable-pip-version-check -r .app\requirements.lock -r requirements-sim.txt -r requirements-quant-api.txt -r requirements-replay.txt pytest || exit /b 1
echo Ready.
