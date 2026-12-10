@echo off
setlocal
if not exist "%~dp0runtime\python.exe" (
    echo Extrais d'abord l'archive Windows complete.
    pause
    exit /b 1
)
"%~dp0runtime\python.exe" -B -X utf8 "%~dp0generer.py" %*
if errorlevel 1 (
    pause
    exit /b 1
)
