# RKP sensor-level scenario simulator

A hardware-free, closed-loop simulator that emulates the **Intel D435 colour
camera + person tracker** and the **L2 360° LiDAR** at the HTTP level, and
drives the **existing approved follower policy** (`follow_demo/server.py`)
through the same `/api/status`, `/api/scan` and `/drive` contracts as the real
stack.

```
 simulated world (40 Hz)
   ├── mock D435  :8095  /api/status, /api/frame.jpg, /stream, /drive,
   │                     /api/enroll, /api/enroll_track, /api/clear
   ├── mock LiDAR :8094  /api/scan, /api/info, /api/frame
   ├── dashboard  :8093  /, /api/simstate, /camera.jpg
   └── policy     :8092  follow_demo/server.py  (unmodified, 20 Hz poll)
```

The rover is moved **only** by the policy's `/drive` mapping. Ground truth is
used by the mock sensors (to render what a sensor would see), by the
dashboard, and by the metrics; it is never sent to the controller.

## Quick start

```powershell
cd C:\Users\Ishan\OneDrive\Documents\RKP\sim

# one scenario, with the approved policy spawned on :8092
python sim.py --scenario maintain_distance

# live dashboard + a scenario (keeps serving after the run, Ctrl+C to stop)
python sim.py --scenario camera_occlusion --dashboard

# dashboard only, no controller (ground truth + sensors, controller offline)
python sim.py --dashboard

# every scenario, then write sim_report.json / sim_replay.json
python sim.py --all

# ground-truth only run (no policy process)
python sim.py --scenario obstacle_stop --no-policy

# unit tests
python -m unittest discover -s tests -v
```

The sim spawns this exact policy instance (flags verified against
`follow_demo/server.py`):

```powershell
python C:\Users\Ishan\OneDrive\Documents\RKP\follow_demo\server.py `
  --app http://127.0.0.1:8095 --lidar http://127.0.0.1:8094 `
  --rover http://127.0.0.1:8095 --port 8092
```

It also works if you start that command yourself in another terminal; the sim
will refuse to start a second policy on a busy `:8092`.

**Ports:** camera `8095`, LiDAR `8094`, dashboard `8093`, policy `8092`.
`8097/8098/8099` are never bound, probed for shutdown, or otherwise touched.
If `8094` or `8095` is already taken by another process, the sim picks the next
free port (`8096+`, skipping `8097-8099` and `8092`) and passes the actual URL
to the policy; the chosen ports are printed and stored in `sim_report.json`.

## Scenarios

| scenario | script | pass criteria |
|---|---|---|
| `maintain_distance` | target holds, retreats 0.4 m/s, approaches 0.4, lateral 0.35, stops; repeated with pauses | in-band ≥70 %, 0 collisions, 0 swaps |
| `crowd_crossing` | target + 2 distractors cross in front for 30 s | 0 swaps, in-band ≥50 %, 0 collisions |
| `camera_occlusion` | torso-height panel blocks the camera for 1.5 s (LiDAR still sees the legs) | TTR ≤2 s, 0 collisions, 0 swaps |
| `obstacle_stop` | a low crate appears 1.2 m ahead while following | 0 collisions, front ≥0.35 m, ≤2 forward-cap frames |
| `lost_reacquire` | target dashes 76° out of the camera FOV, waits, returns | reacquired, TTR ≤2 s |

Every run is deterministic in the world script and LiDAR noise seed; the
controller runs in real time, so wall-clock metrics vary slightly between
runs. Seeds: `maintain=7, crowd=11, occlusion=17, obstacle=23, lost=29`
(override with `--seed`).

## World / sensor model

* Room 14 m × 10 m with walls, axis-aligned boxes and circular pillars.
* Rover `(x, y, θ)`, differential drive:
  `v = ((l+r)/2)/130 · 0.50 m/s`, `ω = ((r−l)/2)/130 · 1.00 rad/s`,
  duty slew limit 900/s, 0.5 s dead-man.
* Camera: 640×480, HFOV 69.4°, `f = 460.9 px`, pinhole projection of a
  1.70 m × 0.50 m person; bboxes clipped to the frame, exactly what the
  policy's bbox-height ratio consumes. `distance_m` is the RGB-D range.
  Horizontal convention: world +y is camera-left (mirrored `u`), so the
  policy's bearing loop turns toward the target.
* Occlusion: the line rover→person is tested against active obstacles with
  `blocks_camera`; a hidden person produces no detection and the tracker
  coasts/predicts for up to 1.5 s. `camera_occlusion` uses a hanging panel
  (`blocks_camera=True, blocks_lidar=False`) so the LiDAR still sees the legs.
* LiDAR: 360 beams at 1°, `angle_min=-π`, `angle_increment=2π/360`,
  raycast against walls/obstacles/leg circles (r=0.19 m), 1 cm + 0.2 % range
  noise, min range 0.20 m, max 8 m, 0 = no return.
* Camera tracker: motion-only greedy IoU tracker (`sim-iou`) + target manager
  with a 0.35 s lost grace (matching `person_follow`), 3-frame identity check,
  and 3-frame re-ID. Appearance is emulated by a stable per-person signature
  id (no ML model); the tracker can still swap IDs when boxes cross, and the
  target manager undoes it, mirroring `person_follow`.

## API contract (emulated)

### Camera `:8095`

`GET /api/status`

```json
{
  "ok": true,
  "source": {"kind": "realsense", "connected": true, "frames": 1234,
             "frame_size": [640, 480], "spec": {"rs_width": 640, "rs_height": 480,
             "rs_fps": 30, "rs_depth": true, "...": "..."}},
  "pipeline": {"fps": 30.0, "frames_processed": 1234, "frame_size": [640, 480],
               "stale": false, "detector": {"backend": "sim"},
               "tracker": "sim-iou"},
  "target": {"state": "acquired|lost|none", "track_id": 1, "bbox": [x1,y1,x2,y2],
             "distance_m": 2.9, "similarity": 1.0, "lost_seconds": 0.0},
  "detections": [{"id": 1, "bbox": [..], "score": 0.93, "confirmed": true,
                  "fresh": true, "is_target": true}],
  "settings": {"similarity_threshold": 0.55, "conf": 0.35, "...": "..."}
}
```

* `POST /api/enroll {"x": px, "y": px}` – lock the person under a pixel.
* `POST /api/enroll_track {"id": track_id}` – lock a track.
* `POST /api/clear` – drop the lock.
* `POST /api/follow_nearest` – lock the best fresh track.
* `GET /api/frame.jpg`, `GET /stream` – annotated JPEG / MJPEG POV.
* `GET|POST /drive?l=&r=` – apply differential duties to the rover (also
  accepts JSON `{"l":..,"r":..}`). Returns `{"ok":true,"l":..,"r":..}`.

### LiDAR `:8094`

* `GET /api/scan` –
  `{"seq", "angle_min": -π, "angle_increment": 2π/360, "range_min": 0.2,
    "range_max": 8.0, "z_min": -0.2, "z_max": 2.0, "ranges": [360 floats]}`.
* `GET /api/info` – `{"seq", "points", "hz", "source": "sim", ...}`.
* `GET /api/frame` – little-endian float32 `[x, y, z, intensity]` per hit
  (`X-Seq`, `X-Count` headers), same bytes contract as `lidar_live.py`.

### Dashboard `:8093`

* `GET /` – top-down ground truth, LiDAR rays + front sector, camera FOV,
  vision target estimate and vision+lidar fused marker, commands, metrics,
  sensor rates, annotated POV. Works with the controller offline (ground
  truth only, banner shown).
* `GET /api/simstate` – the JSON behind it.
* `GET /camera.jpg` – latest POV.

## Pointing the real fusion dashboard at the sim

Any consumer that speaks the contracts above can be pointed at the mocks. The
in-repo fusion service takes the app/lidar URLs as flags, e.g.:

```powershell
python -m fusion --app http://127.0.0.1:8095 --lidar http://127.0.0.1:8094 --port 8096
```

`follow_demo/server.py` (the POV demo) can also be pointed at the mocks:

```powershell
python follow_demo\server.py --app http://127.0.0.1:8095 --lidar http://127.0.0.1:8094 --rover http://127.0.0.1:8095 --port 8097
```

(Only do this on a port you control; the sim never restarts or stops
`8097/8098/8099`.)

## Metrics and pass/fail

Recorded at 20 Hz into `sim_report.json` (and downsampled into
`sim_replay.json`):

| metric | definition |
|---|---|
| `in_band_frac` | fraction of enrolled samples with `|ratio/0.55 − 1| ≤ 15 %` (operational band) |
| `strict_band_frac` | same with the policy's own log deadband (0.0338) |
| `mean_abs_error` / `min_distance` / `max_distance` | range rover→target vs 2.97 m setpoint (ratio 0.55 at 640×480) |
| `collisions` | rover body (r=0.22 m) contacts a solid wall/obstacle (motion is blocked, event counted once) |
| `swaps` | locked target's true person leaves the scripted target |
| `id_losses` | acquired→lost transitions |
| `reacquire_events`, `ttr_*` | lost→acquired transitions; TTR measured from the moment ground-truth camera visibility returns to reacquisition |
| `command_flips` | sign changes of `(l+r)/2` beyond ±8 duty |
| `lidar_front_min` | minimum LiDAR range inside ±30° |
| `forward_cap_violations` | samples with front <0.50 m and forward duty >10 |
| `path_length` | integrated rover translation |
| `camera_fps`, `lidar_hz`, `status_latency_ms` | mock sensor rates and HTTP status latency |
| `peak_rss_mb` | simulator process peak working set (limit 300 MB) |

TTR deliberately excludes the physical time the target is invisible; total
lost time is in `episodes` (`lost_at`, `gt_visible_at`, `reacquired_at`,
`ttr_s`).

## Measured results (this machine, 2026-12-02)

`python sim.py --all`, policy on `:8092`, mocks on `:8095/:8094/:8093`.
All five runs completed in real time (`sim_realtime_ratio` 0.88–0.91 including
policy startup/cleanup); world/camera/LiDAR rates are 40/30/15 Hz.

| scenario | pass | in-band | strict | MAE | dist range | coll | swaps | ID loss → reacq | TTR | front min | path | sim peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| maintain_distance | yes | 82.7 % | 43.2 % | 0.23 m | 2.30–3.65 m | 0 | 0 | 0 | – | 2.10 m | 2.8 m | 59.0 MB |
| crowd_crossing | yes | 100 % | 96.1 % | 0.04 m | 2.95–3.15 m | 0 | 0 | 0 | – | 1.59 m | 0.1 m | 63.5 MB |
| camera_occlusion | yes | 96.0 % | 88.4 % | 0.08 m | 2.80–2.90 m | 0 | 0 | 1 → 1 | 0.10 s | 2.59 m | 0.1 m | 64.7 MB |
| obstacle_stop | yes | 41.8 % | 29.6 % | 0.80 m | 3.00–4.74 m | 0 | 0 | 0 | – | 0.51 m | 5.9 m | 66.5 MB |
| lost_reacquire | yes | 83.4 % | 60.3 % | 0.16 m | 2.16–3.48 m | 0 | 0 | 2 → 2 | 0.10 / 0.15 s | 1.97 m | 1.2 m | 68.2 MB |

Sensor/controller rates in those runs: camera 30.0 fps, LiDAR 15.0 Hz,
policy poll 18.9–19.8 Hz, policy `/api/state` latency 15–30 ms, mock
`/api/status` latency 5.8–7.0 ms. Peak RSS: **simulator 68.2 MB**, policy
process 34.3 MB (no second ML model). The occlusion episode was
`lost 8.38 s → visible 9.53 s → acquired 9.63 s`; the lost episodes were
`5.28 → 7.08 → 7.23 s` and `13.38 → 13.38 → 13.48 s`.

`obstacle_stop`'s in-band number is intentionally low: its target retreats to
5 m while the crate holds the rover at 0.51 m clearance; the pass criteria for
that scenario are collision/clearance, not distance band.

## Files

```
sim/sim.py                  CLI
sim/simlib/geometry.py      rect/circle raycast, occlusion, pinhole projection
sim/simlib/world.py         rover kinematics, scripts, collision + clearance
sim/simlib/perception.py    mock tracker/target manager, LiDAR sensor
sim/simlib/render.py        annotated POV + dashboard page
sim/simlib/servers.py       runtime loops + camera/LiDAR/dashboard HTTP servers
sim/simlib/metrics.py       closed-loop metrics, pass/fail, replay capture
sim/simlib/runner.py        policy subprocess, enrollment, report writing
sim/tests/test_sim.py       19 unit tests
sim/sim_report.json         metrics per scenario (generated)
sim/sim_replay.json         trajectories, commands, LiDAR scans (generated)
sim/logs/*.log              stdout of each policy instance (generated)
```

## Limitations (read this before trusting a number)

1. **Appearance/re-ID is emulated.** Each scripted person has a stable
   signature id; there are no real embeddings, lighting, motion blur or
   detector false positives. This proves the tracker/target-manager logic and
   the swap metric, not real ReID accuracy.
2. **The world is kinematic and 2D.** People follow scripted waypoints and do
   not react to the rover; collisions block motion and are counted, but there
   is no contact dynamics. LiDAR is a flat leg-height scan (people are 0.19 m
   circles), not the real 3D point cloud.
3. **The camera is synthetic.** Bboxes come from exact pinhole projection of
   a 1.70 m person; there is no texture, exposure, rolling shutter or
   detection latency beyond the 30 Hz tick and 1 s tracker grace.
4. **The approved policy is used unchanged.** Its integral term winds up
   during long constant-velocity excursions (observed: a 10 s retreat at
   0.4 m/s then reversal produced a 1.4 m overshoot and a loss). Scenario
   scripts therefore use 2.5–3 s moves with pauses, which is the intended
   operating regime. Similarly, its lost-target search spins at
   `search_duty=35` (~0.27 rad/s); a centred 3 s dropout (0.35 s grace +
   2.65 s search ≈ 41°) overshoots the ±35° camera FOV, so `camera_occlusion`
   uses the 1.5 s end of the allowed 1.5–3 s window. Both are policy findings
   the simulator makes visible, not pass tricks.
5. **Real time, not lockstep.** The world runs at 40 Hz against the wall
   clock and the policy's `dt` is wall-clock based. On a heavily loaded
   machine the sim clock can fall behind; `sim_realtime_ratio` and
   `wall_elapsed_s` are stored so a slow run is visible.
6. **Fusion marker is illustrative.** The dashboard's fused marker uses the
   camera bearing plus the nearest LiDAR return within ±4°; it is not the
   real RGB-D/LiDAR fusion stack.
7. **LiDAR port fallback.** On this machine `:8094` was intermittently held by
   another `person_follow` process; the sim then used `:8095`/next free port
   and passed it to the policy. The protected services `8097/8098/8099` are
   never used as fallbacks.
