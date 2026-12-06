@echo off
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File network_mode.ps1 -Mode office
if errorlevel 1 pause
