# RKP rover — perception + person following

SOTA-style stack: **Intel D435 (identity + near-field metric) + Unitree L2
(360° + anti-occlusion) → fusion → deterministic policy → differential drive**.
Motors are offline; everything below can be run and verified without the rover.

## Ports

| Port | Service | Run |
|---|---|---|
| 8099 | Camera tracker (D435 color+depth, YOLO11 + BoT-SORT + OSNet-AIN x1.0) | `person_follow\run.py --source realsense --osnet` |
| 8098 | L2 bridge (UDP → points/scan, 3 s IMU calibration, frozen leveling) | `L2_live_viewer\start.bat` |
| 8096 | **Fusion dashboard** (camera + LiDAR + metric policy + RAM) | `fusion\python -u -m fusion --app http://127.0.0.1:8099 --lidar http://127.0.0.1:8098 --port 8096` |
| 8097 | Simple policy demo (POV maintain-distance, fitted gains) | `follow_demo\server.py --app ... --lidar ...` |
| 8095/8094 | Simulator mock D435 / mock L2 | started by `sim\sim.py` |
| 8093 | Simulator ground-truth dashboard | `sim\sim.py --dashboard` |
| 8092 | Simulator policy instance (the unmodified demo) | spawned by `sim\sim.py` |

## The approved move mapping

`follow_demo\policy.py` — a PI+D controller on log distance + a P bearing loop:

```
e = log(observed / desired)     v = -(Kp e + Ki∫e + Kd ė)
w = Kt x + Kt_d ẋ               l = v + w, r = v - w
```

Commands FORWARD / BACK / LEFT / RIGHT / STOP / SEARCH. Optional `/drive?l=&r=`
to the ESP32 (`dsa.ino`), gated to a valid track, with the firmware 400 ms
dead-man. Gains are fitted to the POV benchmark (`follow_demo/bench.py`), not
hard-coded per case. The fusion reuses this module unmodified for both metric
and ratio modes.

## Current integrated state

- Tracker: **BoT-SORT + OSNet-AIN x1.0** on the D435, depth `target.distance_m`,
  5–8 FPS on this laptop CPU (Orin + TensorRT is the production path).
- L2: 12 Hz, auto-leveled from its IMU at bridge start (the settled
  roll/pitch is printed by the bridge and depends on the mount), yaw offset
  `+90°` (CCW/left) in `start.bat`.
- Fusion: metric mode, camera+LiDAR association, 3 s occlusion fallback,
  LiDAR front veto; **41 MB**, whole stack **~800 MB** (limit 4 GB).
- Calibration: `calibration/bearing_calib.py` (live, 5 min) and
  `calibration/icp_calib.py` (6-DoF, needs the D435 free); writes
  `fusion/extrinsics.json` (currently identity).
- Simulator: 5 scenarios all pass; see `sim/sim_report.json`.

## Simulation results (2D kinematic, 40 Hz)

| scenario | pass | in-band | collisions | swaps | reacquire | LiDAR front min |
|---|---|---|---|---|---|---|
| maintain_distance | ✅ | 82.7% | 0 | 0 | — | 2.10 m |
| crowd_crossing | ✅ | 100% | 0 | 0 | — | 1.59 m |
| camera_occlusion | ✅ | 96.0% | 0 | 0 | 0.10 s | 2.59 m |
| obstacle_stop | ✅ | — | 0 | 0 | — | 0.51 m |
| lost_reacquire | ✅ | 83.4% | 0 | 0 | 0.10–0.15 s | 1.97 m |

Caveats: 2D world, leg-height LiDAR, per-person signature emulates ReID; the
policy integral winds up over long constant-velocity runs (1.4 m overshoot after
10 s); the lost search (0.27 rad/s) can overshoot the FOV after a 3 s dropout.

## Runbook — live

```powershell
# 1) L2 (USB-Ethernet dongle, static 192.168.1.2, 12 V)
cd L2_live_viewer\L2_live_viewer
start.bat

# 2) D435 tracker
cd ..\..\person_follow
python run.py --source realsense --port 8099 --osnet

# 3) fusion dashboard
cd ..\fusion
python -u -m fusion --app http://127.0.0.1:8099 --lidar http://127.0.0.1:8098 --port 8096
```

Open 8096, aim the D435 at the person, press **Follow nearest**. With the depth
stream the controller runs in metric mode (desired 1.5 m). Then calibrate the
camera↔LiDAR yaw:

```powershell
cd calibration
python bearing_calib.py --app http://127.0.0.1:8099 --lidar http://127.0.0.1:8098 --out ..\fusion\extrinsics.json --seconds 3
```

Full 6-DoF (stop the tracker first): `python icp_calib.py ...`
(`CALIBRATION.md` has the procedure and gates).

## Memory budget

`python tools\stack_budget.py` — sums tracker + L2 + fusion + demos and fails if
the stack exceeds 4 GB. Current: **~0.8 GB**. The simulator is dev-only, 68 MB.

## Hardware notes

- D435 and the L2's USB-Ethernet dongle share an external USB 3 hub; keep it
  plugged in. D435 must stay on USB 3.
- The L2 is on the built-in `Ethernet` port (Realtek PCIe GbE). Use
  `set_lidar_ip.bat` (auto-detects that port) or
  `network_lidar.bat` / `network_office.bat` to switch that one port between
  the L2 (`192.168.1.2/24`) and office DHCP.
- The L2 is sideways (roll −86°). Leveling is software-corrected, but the dome
  remains a half-space; dome-up gives 360°.
- The L2 is **not safety-rated**: add an E-stop, bumper, or a knee-height 2D
  scanner before driving near people.

## Folders

```
person_follow/   detector + tracker + ReID + depth + UI (8099)
L2_live_viewer/  L2 UDP bridge + 3D viewer (8098)
fusion/          camera+LiDAR fusion, metric policy, dashboard (8096)
follow_demo/     POV policy benchmark, tuner, simple demo (8097)
sim/             sensor-level closed-loop simulator (8092-8095)
calibration/     bearing + ICP extrinsics tools
rkp_head/        ESP32-S3 phone remote for the pan/tilt head
tools/           stack_budget.py
research/        @Home research, audit, recommended stack, fusion SOTA
firmware_backup/ dsa sketch backups
dsa/             rover firmware (frozen)
```
