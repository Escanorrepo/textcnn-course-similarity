@echo off
setlocal EnableExtensions EnableDelayedExpansion
title TxtCNN - Text Similarity System

rem ---- move to project root (parent of this launcher folder) ----
cd /d "%~dp0.."
set "ROOT=%CD%"
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
set "PORT=8000"
set "HOST=127.0.0.1"
set "OPEN_HOST=127.0.0.1"

rem ---- optional LAN mode: run this file with argument "lan" ----
if /i "%~1"=="lan" (
    set "HOST=0.0.0.0"
)

echo ==========================================================
echo   TxtCNN  Course Text Similarity Detection System
echo ----------------------------------------------------------
echo   Project : %ROOT%
if /i "%~1"=="lan" (
    echo   Mode    : LAN (other devices can access this PC:8000^)
) else (
    echo   Mode    : Local only
)
echo   Address : http://%OPEN_HOST%:%PORT%
echo ==========================================================
echo.

rem ---- 1. check virtual environment ----
if not exist "%PYTHON%" (
    echo [ERROR] Virtual environment not found:
    echo         %PYTHON%
    echo.
    echo         Fix: open a terminal in the project root and run
    echo              python -m venv .venv
    echo              .venv\Scripts\pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)
echo [1/4] Python environment OK.

rem ---- 2. check whether port 8000 is occupied ----
set "PID_ON_PORT="
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R /C:":%PORT% .*LISTENING"') do set "PID_ON_PORT=%%P"

if defined PID_ON_PORT (
    echo [WARN] Port %PORT% is already occupied by PID !PID_ON_PORT!.
    echo        This is usually an old TxtCNN instance still running.
    if "%LAUNCHER_SILENT%"=="1" (
        taskkill /F /PID !PID_ON_PORT! >nul 2>&1
        ping -n 3 127.0.0.1 >nul
    ) else (
        choice /C YN /N /M "Kill it and continue? [Y/N] "
        if errorlevel 2 (
            echo [INFO] Aborted. Run launcher\Stop_TxtCNN.bat first if needed.
            echo.
            pause
            exit /b 1
        )
        taskkill /F /PID !PID_ON_PORT! >nul 2>&1
        ping -n 3 127.0.0.1 >nul
    )
)
echo [2/4] Port %PORT% is free.

rem ---- 3. apply database migrations (safe to repeat) ----
echo [3/4] Checking database migrations...
"%PYTHON%" manage.py migrate --noinput
if errorlevel 1 (
    echo.
    echo [ERROR] Database migration failed. See messages above.
    pause
    exit /b 1
)

rem ---- 4. open browser after a short delay, then start server ----
echo [4/4] Starting Django server. Press Ctrl+C to stop.
echo.
if not "%NO_BROWSER%"=="1" (
    start "" /min powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 5; Start-Process 'http://%OPEN_HOST%:%PORT%'"
)

"%PYTHON%" manage.py runserver %HOST%:%PORT%

echo.
echo Server stopped.
pause
endlocal
