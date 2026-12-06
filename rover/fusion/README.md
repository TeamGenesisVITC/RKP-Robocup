# RKP Â· Fusion Core (port 8096)

A self-contained fusion node for the rover perception stack. It polls the
RealSense D435 camera tracker and the L2 LiDAR bridge, maintains a fused target,
runs the approved maintain-distance policy, and serves a live dashboard.

**The existing apps are not modified.** `follow_demo/policy.py` is imported at
runtime (not copied, not edited); 8097/8098/8099 are read-only inputs.

Approved sensor roles:

* **D435 camera** â€” near-field identity and metric distance (`target.distance_m`,
  aligned depth). Bearings come from the bbox centre.
* **L2 LiDAR** â€” 360 obstacle / front clearance and anti-occlusion. When the
  camera target is lost, a LiDAR cluster in the predicted sector keeps the fused
  track alive for up to 3 s.

---

## Run

```powershell
cd C:\Users\Ishan\OneDrive\Documents\RKP\fusion
python -m fusion --app http://127.0.0.1:8099 --lidar http://127.0.0.1:8098 --port 8096
```

Open **http://localhost:8096/**.

Defaults are the same URLs and port, so `python -m fusion` is equivalent. The
poll + control rate is clamped to **10â€“15 Hz** (`--hz`, default 12.5).

### Simulator / alternate sources

The camera and LiDAR base URLs are configurable at startup **and at runtime**:

```powershell
# startup against the scenario simulator
python -m fusion --app http://127.0.0.1:8095 --lidar http://127.0.0.1:8094 --port 8096

# runtime switch (dashboard: SOURCES panel, or this endpoint)
curl.exe -X POST http://127.0.0.1:8096/api/sources `
  -H "Content-Type: application/json" `
  -d '{\"camera_url\":\"http://127.0.0.1:8095\",\"lidar_url\":\"http://127.0.0.1:8094\"}'
```

The dashboard has **Live 8099/8098** and **Sim 8095/8094** presets. A source
switch resets the fused track so old and new sensor data are never mixed. The
resource monitor follows the active URLs and reports the tracker/bridge/fusion
process trees for the current source ports.

### Optional rover output

```powershell
python -m fusion --rover http://rover.local:4010
```

Without `--rover` there is **no motor output at all**. With it, the node POSTs
`/drive?l=<duty>&r=<duty>` at 10 Hz **only while a fused track exists**
(`CAMERA`, `CAMERA+LIDAR`, or `LIDAR_ONLY`). On `LOST` it stops sending, so the
ESP32 400 ms dead-man stops the motors; a stale duty is never transmitted. On
shutdown it sends one zero only if a track was active. `POST` is used first and
falls back to `GET` on 404/405 for firmware that only implements GET.

---

## Data flow

```
8099 /api/status â”€â”€12.5 Hzâ”€â”€â”
  target.bbox -> bearing, ex, ratio
  target.distance_m -> metric distance (fallback bbox ratio)
                             â”‚
8098 /api/scan + /api/info â”€â”€â”¤
  ScanView -> runs (gap + radial jump) -> 20Â° chunks -> clusters
  front sector Â±30Â° -> front clearance
                             â”‚
                  extrinsics.json (yaw + translation, hot reload)
                             â”‚
                  association: |bearing| <= 25Â°, |range-depth| <= 1.2 m
                             â”‚
        CAMERA  /  CAMERA+LIDAR  /  LIDAR_ONLY (<= 3 s)  /  LOST
                             â”‚
          metric controller (log distance, desired 1.5 m default)
          ratio fallback when no depth; same policy.py gains + l/r map
                             â”‚
        l, r duties + FORWARD / BACK / LEFT / RIGHT / STOP / SEARCH
                             â”‚
        8096 dashboard + optional gated 10 Hz /drive
```

### Fused states

| state | meaning |
|---|---|
| `CAMERA` | Camera target acquired; no LiDAR cluster inside both gates. Camera depth is the metric source. |
| `CAMERA+LIDAR` | Camera acquired and a LiDAR cluster matches bearing and depth range. The camera remains the identity/metric source; LiDAR adds confirmation and front clearance. |
| `LIDAR_ONLY` | Camera target lost; a LiDAR cluster remains in the predicted sector for at most `--occlusion-timeout` (3 s). The LiDAR range is promoted to the metric source so following can continue through a brief occlusion. |
| `LOST` | No valid fused track. The approved policy SEARCHes toward the last bearing after 0.4 s (for up to 10 s), then STOPs. |

Anti-occlusion details: the predicted half-angle starts at the 25Â° association
gate and widens by 10Â°/s (capped at 55Â°); the range gate starts at 1.2 m and
widens by 0.5 m/s (capped at 3.0 m). The timeout is measured from the last
successful camera sighting, not from the last LiDAR cluster. A camera snapshot
older than 0.5 s is treated as lost, so a frozen tracker cannot keep driving.

### Metric control without copying the policy

`fusion/controller.py` feeds the real `follow_demo.policy.FollowPolicy` a
pseudo-ratio for metric mode:

```
pseudo_ratio = desired_distance_m / distance_m
e = log(pseudo_ratio / 1.0) = log(desired_distance_m / distance_m)
v = -(Kp*e + Kiâˆ«e + Kd*Ä—)
```

The metric instance is `dataclasses.replace(gains, desired_ratio=1.0)`, so the
log-distance loop, deadband, smoothing, max duty, LiDAR front clearance,
lost-target search, and differential `l/r` mapping are exactly the code in
`policy.py`. Gains are loaded from `follow_demo/gains.json` (the fitted file)
by default; `--gains` can point elsewhere. When depth is unavailable,
metric mode automatically falls back to the bbox-ratio mode. During
`LIDAR_ONLY`, the LiDAR range is metric and metric mode is allowed.

---

## Calibration / extrinsics

`fusion/extrinsics.json` is hot-reloaded on mtime change; no restart is needed.
If the file is absent, the defaults are zero. Invalid JSON keeps the last good
values and surfaces the error in `/api/state`.

```json
{
  "yaw_offset_deg": 0.0,
  "translation_m": [0.0, 0.0, 0.0],
  "updated": "2026-12-02T09:00:00+00:00"
}
```

Convention:

* `yaw_offset_deg` is the LiDAR yaw in the camera frame, **CCW positive** (ROS
  convention). A raw LiDAR angle `a` becomes camera bearing
  `-(a + yaw_offset_deg)` in the fused output (right-positive).
* `translation_m` is the LiDAR origin in the camera frame in metres. The 2D
  point is rotated by yaw and translated before bearing/range association; z is
  recorded but unused by the 2D projection.
* The dashboard **LIDAR YAW** field writes this file atomically (tmp + replace)
  and the engine picks it up on the next tick. Extra keys written by a
  calibration tool (e.g. a `source` tag) are preserved on subsequent writes.

The calibration tool should write the same schema atomically, e.g.:

```python
tmp = path + ".tmp"
json.dump({"yaw_offset_deg": yaw, "translation_m": [x, y, z],
           "updated": datetime.now(timezone.utc).isoformat(timespec="seconds")},
          open(tmp, "w"), indent=2)
os.replace(tmp, path)
```

To verify: put a known object/person at the camera centre and compare the
camera bearing (0Â°) with the matched LiDAR cluster bearing in `/api/state`
(`fusion.target_cluster.bearing_deg`). Adjust yaw until they agree; then check a
second object 20â€“30Â° off-axis. Keep the LiDAR bridge's own `--yaw` at 0 and use
this file for camera-LiDAR alignment.

---

## HTTP API

| method | path | purpose |
|---|---|---|
| GET | `/` | dashboard |
| GET | `/api/state` | fused target, sensors, control, memory, rover, sources |
| GET | `/api/config` | sources, fusion config, extrinsics, controller, limits |
| GET | `/stream` | MJPEG proxy of the camera tracker's `/stream` |
| POST | `/api/follow_nearest` | proxy 8099 `/api/follow_nearest`; if 8099 has no such route, enroll the best fresh detection via `/api/enroll_track` |
| POST | `/api/clear` | proxy 8099 `/api/clear` |
| POST | `/api/desired_distance` | `{"distance_m": 1.5}` (0.30â€“8.0 m) |
| POST | `/api/mode` | `{"mode": "metric"}` or `{"mode": "ratio"}` |
| POST | `/api/extrinsics` | `{"yaw_offset_deg": 0.0, "translation_m": [x,y,z]}` |
| POST | `/api/sources` | `{"camera_url": "...", "lidar_url": "..."}` |
| GET | `/healthz` | liveness |

Perception resources: psutil process-tree RSS is sampled once per second and
reported as `resources.fusion_rss_mb` and `resources.stack_rss_mb` (tracker +
bridge + fusion), against the 200 MB / 4 GB budgets. No second ML model is
loaded; the fusion process uses pure-Python geometry plus `requests`/`psutil`.

---

## Tests

The tests use mocked 8099/8098 JSON and ephemeral fake HTTP servers (they never
touch 8096â€“8099 and stop everything they start):

```powershell
cd C:\Users\Ishan\OneDrive\Documents\RKP\fusion
python -m unittest discover -s tests -v
```

Coverage: bearing sign/ex, scan segmentation (gap, radial jump, seam wrap,
long-wall chunking), angle/range gating, yaw-offset hot reload, camera+LiDAR
association, occlusion fallback and timeout, LOSTâ†’SEARCH, no-camera/LiDAR-only
display, metric forward/back/in-band, front-clearance veto, ratio fallback,
runtime desired-distance/mode/extrinsics/source changes, MJPEG proxy, camera
proxy endpoints, and the rover's no-track gate.

Current result: **36 tests, OK**.

---

## Measured on this machine

Live check against the running 8099 (RealSense D435) and 8098 (L2) on
2026-12-02, fusion at 12.5 Hz:

| metric | measured |
|---|---|
| fusion process RSS | **~42 MB** (limit 200 MB) |
| whole stack RSS (tracker + bridge + fusion) | **~680–810 MB** observed (limit 4096 MB) |
| camera pipeline | ~8.3 fps, 640Ã—480, depth available |
| LiDAR | 12.0 Hz, 360-bin scan, 9â€“11 clusters, front clearance 0.23â€“0.47 m |
| fused state (live 8099) | `LOST` â€” no camera target enrolled at the time |

The live 8099 camera had no enrolled target/detections during the check, so the
dashboard was exercised in its **LiDAR-only** mode. No hardware motion test was
run because no rover is online.

A runtime source switch to the already-running **simulated** D435 on 8095
(LiDAR still live on 8098) was also exercised through `POST /api/sources`:
fusion reached `CAMERA+LIDAR` with the simulated target at **1.44 m**,
**0Â°** bearing and a matched LiDAR cluster, and commanded `BACK` with duties
**-11 / -11** because 1.44 m is inside the 1.5 m stand-off (front clearance did
not veto reverse). This validates the live runtime switch and association path;
the camera image was simulated, not a real person. The source was switched back
to 8099/8098 afterwards.

---

## Files

| file | purpose |
|---|---|
| `fusion/__main__.py` | CLI, argument validation, lifecycle |
| `fusion/engine.py` | polling snapshots, fusion state machine, anti-occlusion |
| `fusion/geometry.py` | bearings, scan view, clusterer, extrinsics, gating |
| `fusion/controller.py` | metric/ratio controller reusing `follow_demo/policy.py` |
| `fusion/policy_import.py` | imports the approved policy from the repo root |
| `fusion/extrinsics.py` | atomic write + mtime hot reload |
| `fusion/poller.py` | camera and LiDAR pollers, fixed-rate ticker |
| `fusion/resources.py` | psutil process-tree RSS |
| `fusion/rover.py` | optional 10 Hz gated `/drive` output |
| `fusion/server.py` | dashboard HTTP server, MJPEG/source/proxy routes |
| `dashboard.html` | camera, LiDAR canvas, command, memory/FPS, controls |
| `extrinsics.json` | calibration file (zero defaults) |
| `tests/` | 36 unit/integration tests with fake inputs |
| `requirements.txt` | `requests`, `psutil` |

---

## Limitations / notes

* **No hardware actuation test.** No rover is online; duties and command labels
  are exposed and unit-tested, not physically validated.
* **No real-person camera target was available on 8099 during the check.**
  Association is covered by mocked JSON and by the simulated D435 on 8095 with
  the live L2; the live 8099 dashboard was verified in LiDAR-only mode.
* The live L2 scan observed here has a large sparse/empty angular sector and a
  nearby continuous wall. Long returns are deliberately cut into 20Â° chunks so
  they are usable as leg/obstacle candidates; front clearance is a conservative
  minimum over the sector and can be dominated by close structure. The yaw
  offset and front sector are configurable.
* The bbox-ratio fallback (`distance â‰ˆ --bbox-k / ratio`, default 1.1) is a
  coarse proxy. Metric mode requires `target.distance_m` (depth) or a LiDAR
  range; otherwise it falls back to ratio mode and says so in the UI.
* `translation_m` is applied in the 2D bearing/range projection only; z is not
  used by the 2D scan model.
* A runtime source switch intentionally resets the fused track; desired
  distance, mode, and source URLs are in-memory and reset on restart
  (extrinsics persist).
* The 8099 tracker currently has no `/api/follow_nearest`; the dashboard button
  falls back to enrolling the best confirmed/fresh detection
  (`/api/enroll_track`). If 8099 later adds the route, the proxy uses it first.
* The MJPEG proxy opens one upstream connection per browser client; there is no
  fan-out/caching layer.
* `--rover` expects the firmware's dead-man behaviour (400 ms in `dsa/dsa.ino`).
  If this process dies, the rover stops; no stale duty is repeated.
