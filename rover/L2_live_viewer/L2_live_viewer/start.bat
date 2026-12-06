@echo off
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo.
  echo   Python 3 is required but was not found.
  echo   Install it from https://www.python.org/downloads/
  echo   and tick "Add python.exe to PATH" during setup.
  echo.
  pause
  exit /b 1
)
rem --level      : auto-level the cloud from the L2 IMU (sideways/inverted mounts)
rem --calibrate  : average stable IMU for N seconds, then FREEZE the leveling
rem                  (mast vibration can otherwise wobble the cloud)
rem --yaw        : rotate heading so +X points the way the rover drives (degrees)
rem --sensor-height : LiDAR height above the floor, puts the floor at z = 0
rem --z-min/--z-max : obstacle height band in metres (drops floor and ceiling)
rem --max-range  : ignore returns further than this (metres)
echo Starting the Unitree L2 live bridge...
start "L2 live bridge" python lidar_live.py --udp --level --calibrate 3 --yaw 90 --sensor-height 1.1 --z-min -0.2 --z-max 2.0 --max-range 12
timeout /t 2 >nul
start "" http://localhost:8098/
echo.
echo   Bridge running in its own window (close it to stop).
echo   Browser: http://localhost:8098/   3D view  ^|  http://localhost:8098/nav   2D nav view
echo.
