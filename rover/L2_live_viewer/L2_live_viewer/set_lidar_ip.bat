@echo off
rem Sets this PC's IP to 192.168.1.2 on the wired adapter the L2 is plugged into.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0set_lidar_ip.ps1"
