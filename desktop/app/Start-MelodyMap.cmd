@echo off
setlocal
set "MELODYMAP_ROOT=D:\MelodyMap"
set "TEMP=D:\MelodyMap\temp"
set "TMP=D:\MelodyMap\temp"
set "PIP_CACHE_DIR=D:\MelodyMap\cache\pip"
set "TORCH_HOME=D:\MelodyMap\cache\torch"
set "HF_HOME=D:\MelodyMap\cache\huggingface"
set "NUMBA_CACHE_DIR=D:\MelodyMap\cache\numba"
set "PYTHONUTF8=1"
if not exist "D:\MelodyMap\.venv\python.exe" (
  echo MelodyMap Python environment was not found.
  echo Expected: D:\MelodyMap\.venv\python.exe
  pause
  exit /b 1
)
cd /d D:\MelodyMap\app
echo.
echo MelodyMap is starting. Keep this window open while using the web page.
echo If analysis fails, see D:\MelodyMap\logs\server.log
echo.
"D:\MelodyMap\.venv\python.exe" "D:\MelodyMap\app\launch.py"
echo.
echo MelodyMap has stopped. Press any key to close this window.
pause >nul

