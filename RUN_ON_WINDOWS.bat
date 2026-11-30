@echo off
setlocal
cd /d "%~dp0"
echo ======================================================
echo    LOGIWISE - Shipping Intelligence Platform
echo    Competition Presentation Runner
echo ======================================================

set "PY_CMD="
where python >nul 2>nul
if %errorlevel% equ 0 (
  set "PY_CMD=python"
) else (
  where py >nul 2>nul
  if %errorlevel% equ 0 (
    set "PY_CMD=py"
  )
)

if "%PY_CMD%"=="" (
  echo [ERROR] Python was not found in PATH.
  echo Please install Python 3.10 or newer: https://www.python.org/downloads/
  pause
  exit /b 1
)

if not exist .venv (
  echo [1/3] Creating virtual environment (.venv)...
  %PY_CMD% -m venv .venv
  if errorlevel 1 goto error
)

call .venv\Scripts\activate.bat
if errorlevel 1 goto error

echo [2/3] Checking dependencies...
python -m pip install -r requirements.txt --quiet
if errorlevel 1 goto error

echo [3/3] Starting server on http://127.0.0.1:8000 ...
start "LOGIWISE Dashboard" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8000/judge"
python main.py --host 127.0.0.1 --port 8000
goto end

:error
echo.
echo [ERROR] Setup encountered an issue. Please verify your Python installation.
pause
:end
endlocal
