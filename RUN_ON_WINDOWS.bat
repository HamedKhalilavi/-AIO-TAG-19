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

if not exist .venv\Scripts\python.exe (
  echo Creating the project environment...
  %PY_CMD% -m venv .venv
  if errorlevel 1 goto error
)

set "PROJECT_PYTHON=.venv\Scripts\python.exe"
"%PROJECT_PYTHON%" -c "import pandas, numpy, pyarrow, sklearn, joblib, threadpoolctl, fastapi, uvicorn, python_multipart, lightgbm, xgboost" >nul 2>nul
if errorlevel 1 (
  echo Installing project dependencies...
  "%PROJECT_PYTHON%" -m pip install -r requirements.txt
  if errorlevel 1 goto error
)

"%PROJECT_PYTHON%" main.py demo --open %*
if errorlevel 1 goto error
goto end

:error
echo.
echo Review the error above and the setup instructions in README.md.
pause
exit /b 1
:end
endlocal
