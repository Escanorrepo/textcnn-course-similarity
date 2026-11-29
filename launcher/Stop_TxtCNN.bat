@echo off
setlocal EnableExtensions
title TxtCNN - Stop Server
set "PORT=8000"
set "FOUND="

for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R /C:":%PORT% .*LISTENING"') do (
    echo Stopping process PID %%P ...
    taskkill /F /PID %%P >nul 2>&1
    set "FOUND=1"
)

if defined FOUND (
    echo [OK] The service on port %PORT% has been stopped.
) else (
    echo [INFO] Nothing is listening on port %PORT%. Nothing to stop.
)

if /i not "%~1"=="/q" (
    ping -n 4 127.0.0.1 >nul
)
endlocal
