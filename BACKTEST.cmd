@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist .venv\Scripts\python.exe (echo Run SETUP-WINDOWS.cmd first.& exit /b 2)
.venv\Scripts\python.exe scripts\local.py backtest %*
