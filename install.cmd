@echo off
rem Create .venv in this checkout, install MScope, and put mscope on the user PATH.
setlocal
cd /d "%~dp0"
where py >nul 2>&1
if %ERRORLEVEL%==0 (
  py -3 -m venv .venv
) else (
  python -m venv .venv
)
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install -e ".[dev]"
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m mscope.install_command
if errorlevel 1 exit /b 1
echo.
echo In this folder, before that new window is open:
echo   .\mscope.cmd version
exit /b 0
