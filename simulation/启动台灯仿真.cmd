@echo off
setlocal
cd /d "%~dp0"
py -3 tools\generate_world.py
if errorlevel 1 (
  pause
  exit /b 1
)
start "" "D:\game\Webots\msys64\mingw64\bin\webotsw.exe" --mode=realtime "%~dp0worlds\companion_desk.wbt"
