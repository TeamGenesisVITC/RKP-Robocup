#!/usr/bin/env bash
# Linux / macOS launcher.
#   --level           auto-level from the L2 IMU (sideways or inverted mounts)
#   --calibrate 3     average stable IMU for 3 s, then freeze the leveling
#   --level-live      keep updating after calibration (comparison mode)
#   --yaw             heading offset in degrees (+X = rover forward)
#   --sensor-height   LiDAR height above the floor (m), puts the floor at z = 0
#   --z-min/--z-max   obstacle band (m); floor and ceiling are dropped
#   --max-range       ignore returns beyond this distance (m)
cd "$(dirname "$0")" || exit 1
exec python3 lidar_live.py --udp --level --calibrate 3 --yaw 90 --sensor-height 1.1 \
    --z-min -0.2 --z-max 2.0 --max-range 12 "$@"
