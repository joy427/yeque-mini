@echo off
setlocal
set "MELODYMAP_ROOT=D:\MelodyMap"
set "PYTHONUTF8=1"
"D:\MelodyMap\.venv\python.exe" "%~dp0app\desktop.py"
if errorlevel 1 pause
