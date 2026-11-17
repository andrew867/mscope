@echo off
setlocal
set "ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not exist "%ROOT%.venv\Scripts\python.exe" (
  echo MScope is not installed in this folder yet.
  echo From PowerShell:
  echo   cd /d "%ROOT%"
  echo   .\install.cmd
  exit /b 1
)
"%ROOT%.venv\Scripts\python.exe" -X utf8 -m mscope %*
exit /b %ERRORLEVEL%
