# Maintain Distance — POV policy demo

A self-contained demo of the **"maintain distance"** behaviour for the person
follower. It runs on the existing live tracker, needs no rover, no LiDAR and no
extra hardware, and shows the command the wheels would receive:

- too close → **BACK**
- too far → **FORWARD**
- target left/right → **LEFT / RIGHT**
- in the band → **STOP**
- target lost → **STOP**

## Run (2 terminals)

```powershell
# 1) the existing tracker on the webcam (or the phone URL)
cd ..\person_follow
python run.py --source webcam --camera-index 0 --port 8099 --osnet

# 2) this demo
cd ..\follow_demo
python server.py --app http://127.0.0.1:8099 --port 8097
```

Open **http://localhost:8097/**.

1. In the live view, **click yourself** (or the person) to lock the target.
2. Walk closer → **BACK**, away → **FORWARD**, sideways → **LEFT/RIGHT**.
3. Stand where you want the stand-off → press **Set target = current distance**.
4. **Clear target** / Esc unselects.

The right panel shows the bbox ratio, the green in-band window, the wheel duties,
the estimated stand-off, and the LiDAR front clearance if `lidar_live.py` is up.

## The policy (not hardcoded)

```
e = log(ratio / desired_ratio)          # ratio = bbox height / frame height
v = -(Kp·e + Ki∫e + Kd·ė)               # distance loop
w =  Kt·x + Kt_d·ẋ                      # bearing loop
l = v + w,  r = v - w                   # differential drive duties
```

No per-case branches. The gains are **fitted** to a POV benchmark by random
search, then refined by a 1+1 evolution strategy (`rsi.py`). Only the safety
limits (max duty, stop/slow LiDAR distances, deadband) are explicit.

`gains.json` is the fitted result; `report.json` is its score.

## The POV benchmark

`bench.py` simulates a pinhole camera on the rover and a scripted person who
approaches, retreats, moves sideways and stops. The policy sees only the bbox
ratio and centre — exactly like the live tracker — and drives a differential
robot. Pass criteria over 60 s:

| criterion | target | result |
|---|---|---|
| stand-off in 1.5–2.7 m | ≥ 65 % | **93 %** |
| closest approach | ≥ 0.70 m | **1.38 m** |
| furthest | ≤ 5.5 m | 4.00 m (start) |
| target in FOV | ≥ 90 % | **100 %** |
| command flips | ≤ 60 | 12 |

```
python bench.py --trials 600          # tune + report
python bench.py --replay-only         # re-score current gains, rebuild replay
python rsi.py --iters 400             # 1+1 evolution on top of the tuner
```

The **BENCHMARK** tab plays `replay.json` on a canvas (no codec dependency) with
the same HUD the policy produced.

### Lost-target search

If the target leaves the FOV for more than 0.4 s, the policy spins slowly toward
the last seen bearing (`search_duty`), for up to 10 s, and resumes when the
tracker re-acquires. Before the first lock it stays stopped.

### Harder suite (RSI step 2)

The nominal trajectory saturates every metric, so `rsi.py` has nothing to
improve. `suite.py` adds fast, stop-go and off-axis diagonal scenarios and tunes
the mean, adopting only if the nominal still passes:

```
python suite.py --trials 500 --adopt
```

Current result: nominal **PASS**, fast 0.81 in-band / 1.0 FOV, stop-go 0.97 /
1.0, offset **0.37 / 0.40 FOV** — the off-axis fast-lateral case is the remaining
weak spot (the target outruns the yaw rate and the search sometimes spins the
wrong way). That is the next tuning target.

## Driving the real rover

```powershell
python server.py --port 8097 --rover http://rover.local:4010 --lidar http://127.0.0.1:8098
```

When `--rover` is set, every 10 Hz state update also sends
`GET /drive?l=<duty>&r=<duty>` to the ESP32 firmware in `dsa/dsa.ino`. The
firmware's 400 ms dead-man stops the rover if this page closes or the network
drops. With `--lidar` and the bridge running, forward motion is capped/stopped by
the LiDAR front clearance.

## Scaling to other tasks

The policy consumes only two numbers from *any* person tracker (`ratio`, `ex`).
It does not know about YOLO, ByteTrack, OSNet, the camera, or the rover. For the
robot, the same node becomes:

```
world_model / tracker  ->  target bbox + bearing  ->  follow_policy  ->  /cmd_vel or /drive
```

The benchmark and the live UI both consume the same interface, so swapping the
tracker for the ROS 2 world model (or swapping the differential base for an
omni base) does not touch the policy. Other behaviours (grasp approach, docking)
are separate policies over the same target stream.

## Files

| file | purpose |
|---|---|
| `policy.py` | gains, controller, command labels |
| `bench.py` | POV simulator, pass criteria, random-search tuner, replay |
| `rsi.py` | 1+1 evolution (keeps only improvements) |
| `server.py` | localhost demo, live policy, click-lock proxy, rover/LiDAR hooks |
| `demo.html` | LIVE + BENCHMARK UI |
| `gains.json` / `report.json` / `replay.json` | fitted result, score, replay |

## Known limits

- Ratio is a distance proxy; it depends on the person's height. Use **Set target**
  to calibrate at the desired stand-off, or add the L2/depth metric distance.
- The off-axis fast-lateral scenario (`suite.py`) still loses the target: the
  yaw rate is the bottleneck and the search direction can be stale. A proper
  search (sweep both ways / last velocity) is the next improvement.
- The phone camera is still a dev source; the robot should use a global-shutter
  or depth camera.
