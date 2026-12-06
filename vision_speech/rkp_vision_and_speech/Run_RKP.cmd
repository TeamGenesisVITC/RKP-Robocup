@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -c "import cv2, requests, sounddevice, webrtcvad, numpy, vosk; from pywebrtc_audio import EchoCanceller" 2>nul
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
)
".venv\Scripts\python.exe" genesis.py %*
if errorlevel 1 goto fail
exit /b 0
:fail
pause
exit /b 1
