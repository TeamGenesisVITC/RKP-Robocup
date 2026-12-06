# Camera <-> LiDAR calibration

This folder contains the two calibration tools that produce the extrinsics
file consumed by the fusion dashboard:

```
C:\Users\Ishan\OneDrive\Documents\RKP\fusion\extrinsics.json
```

Shared schema (do not add or rename fields):

```json
{
  "yaw_offset_deg": -7.482,
  "translation_m": [0.112, -0.043, 0.061],
  "updated": "2026-12-02T04:31:07Z",
  "source": "icp"
}
```

`source` is `"bearing"` or `"icp"`.  The file is written atomically, so a
reader never sees a half-written JSON object.  The fusion dashboard
(`fusion/README.md`) hot-reloads it on mtime change; the extra `source` key is
ignored by that reader.

> **Current file status.**  The repository ships an **identity placeholder**
> (`yaw_offset_deg: 0`, `translation_m: [0,0,0]`) so the dashboard can load a
> valid file before the first real calibration.  It is *not* a measurement.
> Run the 30-minute procedure below and confirm the new `updated` timestamp.

---

## 1. What the two tools are for

| Tool | Observes | Output | When to use |
|---|---|---|---|
| `bearing_calib.py` | LiDAR bearing + camera bbox bearing at one range | yaw only, translation `[0,0,0]` | **Now**, with the live stack; no device conflict. Good to ~1-2 deg. |
| `icp_calib.py` | Full depth cloud + full LiDAR cloud | yaw **and** translation (6-DoF internally) | Later, when the D435 is free. Needs a static, structured scene. |

Both write the same schema.  `icp_calib.py` also stores the full rotation
matrix, tilt, residuals and coarse-search diagnostics in
`calibration/icp_last_result.json` (never in `fusion/`).

The bearing tool uses only the Python standard library.  The ICP tool needs
`numpy`, optionally `scipy` (for a fast KD-tree; a brute-force fallback is
built in), and `pyrealsense2` for real hardware.  See
`calibration/requirements.txt`.

No ROS 2 is required for either tool.  The L2 is read through the live
viewer's HTTP API on 8098.

---

## 2. Coordinate conventions

This is the part that causes most "the projection is mirrored / 180 deg off"
bugs.  Both tools and the dashboard use the same convention.

### Rover / LiDAR "leveled" frame

```
        +X forward
             ^
             |
   +Y left   |
      <------+
```

* `+X` forward, `+Y` left, `+Z` up.
* A bearing is `atan2(y, x)` in degrees: `0` ahead, `+90` left, `-90` right.
* The L2 viewer (`lidar_live.py --level --calibrate ...`) rotates raw points
  with the L2 IMU so `+Z` is gravity-up.  It does **not** guarantee that the
  L2's zero-bearing axis is the rover's forward axis; that mounting yaw is
  exactly what we calibrate.
* `--yaw` in the viewer adds a fixed heading rotation.  Leave it at `0`
  during calibration unless you deliberately change the mount.

### D435 optical frame

```
        +Z into the scene
             ^
             |
  +X right --+       +Y down
```

* Colour/depth intrinsics are for a pinhole camera: `u = cx + fx * x/z`,
  `v = cy + fy * y/z`.
* Before ICP, the optical cloud is rotated into the rover frame:

  ```
  x_rover =  z_opt
  y_rover = -x_opt
  z_rover = -y_opt
  ```

  (optical forward `+Z` -> rover forward `+X`; optical right `+X` -> rover
  right `-Y`; optical down `+Y` -> rover down `-Z`).  This is verified by
  `test_optical_to_rover_convention`.

### Extrinsics semantics (the fusion dashboard contract)

The dashboard owns the schema definition
(`fusion/fusion/geometry.py`, `fusion/fusion/extrinsics.py`).  It defines:

```
yaw_offset_deg : LiDAR yaw in the camera frame, CCW positive (ROS).
                 A raw LiDAR angle a becomes camera bearing
                 -(a + yaw_offset_deg) in the fused output (right-positive).
translation_m  : LiDAR origin in the camera frame, metres.
```

Equivalently, the dashboard maps a LiDAR point into the camera frame with:

```
p_cam = Rz(yaw_offset_deg) @ p_lidar + translation_m
```

The calibration tools solve the inverse problem internally
(camera -> LiDAR: `p_lidar = R @ p_cam + t`) and convert at the boundary:

```
yaw_offset_deg = -yaw(R)
translation_m  = -R.T @ t
```

For the bearing-only tool `R = Rz(yaw_cam_to_lidar)` and `t = 0`, so only the
sign flip matters.  For ICP the full `R, t` is used, which is why the
translation is not simply `-t` when the mount has any tilt.

**Sign example.**  The camera sees the operator at `+2.0 deg` left of its
axis; the LiDAR person cluster is at `+9.5 deg` CCW.  Internally
`yaw_cam_to_lidar = +7.5 deg`.  The file must contain
`yaw_offset_deg = -7.5`, because the dashboard computes
`-(9.5 + (-7.5)) = -2.0` (right-positive camera bearing), matching the
observed `-2.0`.

Do not flip the sign by hand in the dashboard or the bridge.  The bridge's
own `--yaw` stays at 0; `extrinsics.json` is the single source of alignment.

### Camera intrinsics and `ex`

The camera intrinsics are **not** published by the 8099 app.  The bearing
tool defaults to nominal D435 colour intrinsics at 640x480
(`fx=615`, `cx=320`, `cy=240`) scaled to the processed frame size, and
accepts `--fx`, `--cx`, `--cy`.  Near the optical axis a 20% focal-length
error changes the camera bearing by about 1 deg, so the bearing result is
insensitive to this as long as the operator is centred.  The fusion
dashboard's own `ex` is scaled by `tan(hfov/2)` rather than `fx`; both agree
near the centre, which is exactly where the operator is required to stand.
This is a deliberate, documented approximation, not a hidden magic constant.

---

## 3. Thirty-minute procedure (adapted to this rig)

You need: rover/camera/L2 powered, the 8099 app running, the 8098 L2 viewer
running, a clear 3-4 m patch of floor, and one operator (plus a laptop
driver).  Do **not** run the ICP tool while the tracker owns the D435.

| Time | Step | Command / action |
|---|---|---|
| 0-3 min | Check the live stack | Open `http://127.0.0.1:8099/` and `http://127.0.0.1:8098/`; confirm video, LiDAR points, and that the device is the D435. |
| 3-5 min | Choose the spot | Rover stationary, camera roughly level, 3-4 m of open floor ahead, no bright window or mirror directly behind the operator, no second person within ~15 deg of the target bearing. |
| 5-10 min | Bearing calibration | `python bearing_calib.py --app http://127.0.0.1:8099 --lidar http://127.0.0.1:8098 --out ..\fusion\extrinsics.json --seconds 3` |
| 10-12 min | Verify bearing result | Confirm `confidence >= 0.75` (high), cluster separation > 15 deg, angular spread < 10 deg, range error < 15%. Repeat once from a second range (e.g. 2.5 m and 4 m); the two yaws should agree within ~2 deg. |
| 12-18 min | Optional: free the D435 | Stop the **8099 tracker only** (Ctrl+C in its console). Leave 8098 running. Verify `http://127.0.0.1:8099/api/status` is now unreachable. |
| 18-26 min | Optional: full ICP | `python icp_calib.py --app http://127.0.0.1:8099 --lidar http://127.0.0.1:8098 --out ..\fusion\extrinsics.json --seconds 5` |
| 26-28 min | Verify ICP result | Overlap > 500 points, median residual < 0.08 m, tilt < 5 deg, translation < 0.7 m. Read `calibration/icp_last_result.json`. |
| 28-30 min | Restore and record | Restart the tracker (`python run.py --source realsense --port 8099 --osnet`), note the result, timestamp, range used, scene, and who ran it in your lab log. |

If the ICP step is skipped (the D435 is busy and you do not want to stop the
tracker), the bearing result is still valid and is what the dashboard uses
for yaw.  Translation stays zero, which is fine for bearing-only fusion but
not for metric 3D projection.

### 3.1 Bearing tool operator script

1. Driver starts the tool.  It prints the endpoints and waits.
2. Operator stands **on the camera axis**: the detection box centre must be
   in the middle of the frame.  The tool rejects `|ex| > 0.10` (10% of the
   half-width); `ex` is printed live.  Aim for `|ex| < 0.03`.
3. Walk to 2.5-4 m.  Face the rover; keep your whole body visible; do not
   hold a reflective object.
4. Stand still for the 3 s capture.  The tool samples ~10-14 camera/scan
   pairs and prints the LiDAR cluster bearing/range live.
5. If it refuses, read the refusal line (ambiguous scene, wall-like cluster,
   range disagreement, no depth, too few points) and move/retry.  Do not
   force `--allow-ambiguous` for a production value.

### 3.2 What the bearing tool does internally

1. Poll `/api/status` until `target.state == "acquired"`, bbox centre is
   within `--max-ex`, and a metric depth exists.
2. Convert bbox centre `u` to a camera bearing:
   `atan2(cx - u, fx)` (positive left).
3. Poll `/api/scan` (360 polar bins) and group occupied bins into angular
   clusters, merging across the +/-180 deg seam.
4. Predict the radial LiDAR range as `depth / cos(camera_bearing)`.
5. Choose the cluster closest to the camera bearing and predicted range
   inside `--gate-deg` (default 25 deg) and a +/-45/+55% range window.
6. Per scan: internal `yaw_cam_to_lidar = cluster_bearing - camera_bearing`
   (both left-positive).  Aggregate the median, then write
   `yaw_offset_deg = -yaw_cam_to_lidar` for the dashboard.
7. Score confidence from centring, cluster separation, angular spread,
   range agreement, scan-to-scan stability, and depth availability.
8. Refuse on hard failures; warn on soft ones.

### 3.3 Confidence and refusal rules

| Signal | Good | Warn | Refuse |
|---|---|---|---|
| Cluster separation to nearest other cluster | > 15 deg | 5-10 deg | < 5 deg |
| Angular spread of target cluster | < 8 deg | 12-20 deg | > 20 deg |
| LiDAR vs camera range disagreement | < 15% | 25-40% | > 40% |
| Operator centre offset `|ex|` | < 0.03 | 0.05-0.10 | > 0.10 (not captured) |
| Scan-to-scan yaw MAD | < 1 deg | > 2 deg | - |
| Confidence | >= 0.75 high | 0.35-0.55 low | < 0.35 |
| Usable scan/camera pairs | >= 8 | 4-7 | < 4 |

A refusal exits with code `2` and does not write the file.  `--dry-run`
computes and prints but never writes.  `--allow-ambiguous` forces a write
only after printing every refusal; do not use it for a value you will keep.

Exit codes for `bearing_calib.py`: `0` success, `2` refused/ambiguous,
`3` endpoint or capture failure, `4` bad arguments.

---

## 4. Full 6-DoF ICP procedure (optional, later)

### 4.1 Device ownership -- read this first

The D435 is a single-owner USB device.  The tracker on **8099** currently
opens it (`python run.py --source realsense --port 8099 --osnet`).  If you
start the ICP tool while the tracker is running, RealSense will fail with a
"busy / failed to open / couldn't resolve" error.  The tool detects both
cases:

* it reads `http://127.0.0.1:8099/api/status` first and refuses with
  `DEVICE BUSY` when `source.kind == "realsense"` and `source.connected`;
* if the start call still fails, it recognises the driver's busy wording.

It **never stops the tracker**.  Correct sequence:

```
1. Stop the tracker only (Ctrl+C in the 8099 console).
2. python icp_calib.py --lidar http://127.0.0.1:8098 --out ..\fusion\extrinsics.json
3. Restart the tracker: python run.py --source realsense --port 8099 --osnet
```

Leave the L2 viewer (8098) and the dashboard (8097) alone.  They do not use
the D435.

### 4.2 Scene requirements

Static scene, no people walking, structure in **three dimensions** within
the camera view: floor plus walls/furniture/crates at different ranges.
A blank corridor or a single flat wall is degenerate and will be rejected.
Texture is not used by point-to-point ICP, but geometric variety is.

### 4.3 What the tool does

1. Preflight busy check (see above).
2. Start D435 depth + colour, deproject depth pixels to an optical cloud,
   rotate to rover frame, clip range/FOV, subsample and voxel-downsample.
3. Fetch one `/api/frame` xyz cloud from the L2, range/z filter, voxel
   downsample.
4. Coarse yaw search (-180..180 in 10 deg steps): for each yaw, select the
   LiDAR wedge in front of that hypothesis, initialise translation from the
   wedge centroid, run 6 large-gate ICP iterations, and score the trimmed
   median residual plus an overlap penalty.
5. Take the top 3 yaw seeds, run 4-stage robust point-to-point ICP
   (gates 1.20 -> 0.60 -> 0.30 -> 0.18 m), keeping the best 70% of
   correspondences and using Huber weights.  Kabsch/SVD, numpy only.
6. Compute final overlap and residual with a wider 0.30 m statistics gate so
   a bad solution cannot hide below the inlier threshold.
7. Validate plausibility (counts, ratio, residual, RMSE, translation, tilt,
   planarity, rival yaw) and write either the extrinsics or a refusal.

### 4.4 ICP validation gates

| Check | Default | Meaning |
|---|---|---|
| Overlapping points | >= 250 | too few -> degenerate/occluded |
| Overlap ratio | >= 0.20 | fraction of camera points with a LiDAR neighbour < 0.15 m |
| Median residual | <= 0.15 m | high residual -> wrong alignment |
| RMSE | <= 0.25 m | heavy tail / outliers dominating |
| Translation norm | <= 1.0 m | camera and L2 are on the same mast; > 1 m is implausible |
| Tilt (pitch/roll) | <= 12 deg | both frames are levelled |
| Camera-cloud flatness | >= 1e-3 | smallest/largest covariance eigenvalue; near-zero = single plane |
| Rival yaw | warning | a different yaw converged to a similarly good score |

All thresholds are CLI flags (`--min-inliers`, `--max-residual`, `--max-rmse`,
`--max-translation`, `--max-tilt`, ...).  Change them only with a reason and
record it in the lab log.  A failed validation exits `7` and writes only the
diagnostic report, never `fusion/extrinsics.json`.

Exit codes for `icp_calib.py`: `0` success, `2` usage, `3` endpoint/device
error, `5` device busy, `6` no device, `7` validation refusal.

### 4.5 Why ICP writes only yaw + translation

The shared schema has no rotation matrix.  The tool estimates the full
camera->LiDAR `R, t`, then converts to the dashboard contract:
* `yaw_offset_deg = -atan2(R[1,0], R[0,0])` (LiDAR yaw in the camera frame,
  CCW positive), and
* `translation_m = -R.T @ t` (LiDAR origin in the camera frame).

The full `R`, camera->LiDAR yaw and translation, roll, pitch, tilt, residuals,
and seed diagnostics are kept in `icp_last_result.json`.  If the fusion
dashboard ever needs roll/pitch, the schema must be extended deliberately; do
not smuggle extra keys into `extrinsics.json`.

---

## 5. Testing

All tests bind mock servers on **ephemeral loopback ports** (`127.0.0.1:0`).
They never touch 8096, 8097, 8098 or 8099, and they never open the D435.

```powershell
cd C:\Users\Ishan\OneDrive\Documents\RKP\calibration

# 13 tests: bearing against a fake 8099/8098, ICP synthetic, guards
python -m unittest discover -s tests -v

# ICP math only, with known transforms
python icp_calib.py --synthetic --seed 0 --verbose

# Bearing against a fake rig you can poke by hand (ephemeral ports printed)
python tests\mock_rig.py --yaw 7.5 --cam-bearing 2 --depth 3
# then, in another shell, use the URLs it printed:
python bearing_calib.py --app http://127.0.0.1:<port> --lidar http://127.0.0.1:<port> --out .\tmp.json --dry-run
```

Measured on this machine (Python 3.13, numpy 2.2, scipy 1.16):

* `test_bearing_mock`: 7 tests, all pass.  The mock scene has internal
  camera->LiDAR yaw +7.5, -12.0, +5.0 deg; the written dashboard values are
  therefore -7.5, +12.0, -5.0 deg and are recovered within 0.01 deg.
  Ambiguous/wide/off-axis scenes are refused; dry-run writes nothing;
  LiDAR-down is reported.
* `icp_calib --synthetic`: 3/3 cases (internal camera->LiDAR yaw +8, -22,
  +45 deg).  Yaw error 0.003 deg, translation error <= 0.002 m, 99% overlap,
  median residual 0.016-0.017 m, RMSE ~0.025 m, tilt <= 0.02 deg.  The
  shared-schema values are the negated yaw and `-R.T @ t`.
* `test_icp_synthetic`: 6 tests including the D435-busy guard, the
  optical->rover convention, the dashboard sign/translation contract, and
  rejection of planar / high-residual / large-translation solutions.
* Live endpoint smoke test against the real 8099/8098 (read-only, no
  calibration target present): the tool connected, read status and scan,
  and correctly reported `target state='none'`.
* Live busy guard against the running tracker: `icp_calib.py --dry-run`
  exited 5 with `DEVICE BUSY ... serial 261322073730` and did not open the
  D435; 8097/8098/8099 stayed up.
* Fusion-contract check using the dashboard's own code:
  `fusion.extrinsics.Extrinsics` loaded the file with `error=None`, and
  `fusion.geometry.to_camera_xy` mapped a LiDAR angle of 9.5 deg with
  `yaw_offset_deg=-7.5` to a camera bearing of exactly -2.0 deg
  (right-positive).

The test suite takes about 55-60 s because the ICP synthetic case runs three
full registrations.

---

## 6. Failure modes and what to do

| Symptom | Likely cause | Action |
|---|---|---|
| `cannot reach .../api/status` | 8099 app not running / wrong URL | Start the app; pass `--app http://<host>:8099`. |
| `cannot reach .../api/scan` | 8098 viewer not running / wrong IP | Start `lidar_live.py`; pass `--lidar`. |
| `target state='none'` forever | No acquired track | Click the person in the 8099 UI, or let the tracker acquire; keep still. |
| `off the optical axis (ex=...)` | Operator not centred | Step sideways until `ex` is near 0; the bbox centre, not the person's feet, is what counts. |
| `target has no metric depth` | D435 depth stream off, or operator too close/too far | Enable depth, move to 0.5-8 m, or pass `--range 3.0` (bearing still valid; range check becomes a warning). |
| `no LiDAR cluster ...` | LiDAR sees a different bearing/range; person outside scan z-band; scan empty | Check 8098 shows the person; confirm `--gate-deg`; the viewer's `z_min/z_max` may exclude the body. |
| `ambiguous scene: nearest other cluster ...` | Second person/wall within 5 deg | Move so the target is isolated by > 10 deg; do not force. |
| `target cluster is too wide` | Pointing at a wall/glass/wide object | Aim at one person only; check the bbox is a person. |
| `range disagree by NN%` | Wrong camera depth (glass, mirror, background), person partly occluded | Reposition; glass/mirrors break depth. |
| `LiDAR scan did not advance` | Viewer frozen / UDP lost | Restart the L2 viewer; check `/api/info` seq/hz. |
| Yaw result is ~180 deg off | Camera is mounted backwards relative to what you think, or L2 zero-bearing is opposite | Do not "fix" with a manual +180; verify the mount and rerun.  The schema allows any yaw in [-180, 180]. |
| Yaw differs by ~2x target angle | Wrong `fx`/principal point or the target is far off axis | Keep `ex` near 0; override `--fx` with the real intrinsics. |
| Bearing result changes between runs | Operator moving, ambiguous cluster, unstable depth | Repeat with a still operator and isolated target; require `MAD < 1 deg`. |
| ICP `DEVICE BUSY` | 8099 tracker owns the D435 | Stop 8099, run ICP, restart 8099.  Do not kill it automatically. |
| ICP `no RealSense device found` | USB unplugged / wrong serial / driver | Reconnect; check `rs-enumerate-devices`; do not run two owners. |
| ICP `could not start RealSense pipeline` | Device still busy, USB2, permission | Stop other owners; use a USB3 port; retry. |
| ICP `clouds too small` | Scene out of range, depth all invalid, L2 not streaming | Move closer / add structure; check 8098 points and 8099 depth. |
| ICP `degenerate geometry` | Blank wall / corridor / single plane | Add 3D structure in view; the math cannot recover yaw from a plane. |
| ICP `high residual` / low overlap | Wrong yaw local minimum, moving people, bad time sync | Static scene, rerun; inspect `icp_last_result.json` coarse list; try `--voxel 0.04`. |
| ICP `implausible translation` | Wrong local minimum or wrong cloud units | Inspect `/api/frame` (metres); keep camera/L2 on the same mast; do not raise the limit blindly. |
| Dashboard shows mirrored left/right | Sign convention violated downstream | The file must be LiDAR-in-camera, CCW positive: `bear_right = -(lidar_angle + yaw_offset_deg)`.  Check `+Y` is left in the LiDAR scan.  Do not flip the file by hand; rerun the tool. |
| Dashboard has no file | First run never completed | The repo ships an identity placeholder; run the bearing tool or copy the schema example. |

### Timing / synchronisation notes

* The bearing method is insensitive to a few hundred ms of latency because
  the operator stands still.
* ICP assumes a static scene.  A moving person or a panning camera produces
  a smeared cloud and a high residual.  There is no hardware time
  synchronisation between the D435 and the L2 HTTP frame; keep the scene
  static for the capture.
* The L2 viewer updates its `/api/frame` at ~12 Hz.  The D435 capture
  samples at 5 Hz by default (`--sample-hz`), which is enough for a static
  scene and keeps the cloud manageable.

---

## 7. Limitations: bearing-only vs full ICP

### Bearing-only (`source: "bearing"`)

**Good**
* Works today with the running tracker; zero device conflict; no ROS.
* Robust to modest intrinsics error when the operator is centred.
* Directly measures the quantity that matters for bearing-based fusion:
  where the camera's forward axis sits in the LiDAR frame.
* Fast (about 10 s of capture), easy to repeat, easy to explain to an
  operator.

**Limits**
* **Yaw only.**  Translation is written as `[0,0,0]`.  Any consumer that
  projects a LiDAR point into the image at close range will be biased by the
  true camera-LiDAR offset (typically 5-20 cm; at 1 m that is up to ~11 deg
  of horizontal error).  Yaw-only fusion is fine for "which direction is the
  person", not for "overlay the point cloud on the image".
* **No roll/pitch.**  Assumes both mounts are level.  A few degrees of
  camera roll/pitch biases the bearing at the frame edges and is invisible
  here.
* **One bearing observation per scan**, with a person-shaped target.  The
  operator's own width/pose biases the cluster centroid by a few degrees;
  the tool's confidence and range checks catch gross cases, not 1-2 deg of
  body asymmetry.
* **Ambiguity near clutter.**  Two people within a few degrees, a wall
  behind the target, or glass can produce a wrong cluster.  The tool refuses
  when it can see the ambiguity, but cannot see what the LiDAR cannot
  separate.
* **Nominal intrinsics.**  `fx=615` is a documented D435 640x480 nominal.
  An operator 0.1 of half-width off axis introduces ~1 deg of bearing error
  for a 20% `fx` error.  Centring is the mitigation.
* **Range is only a consistency check.**  The LiDAR range is compared with
  depth to reject the wrong cluster; it is not used to estimate translation.

### Full ICP (`source: "icp"`)

**Good**
* Full 6-DoF internally: yaw, roll, pitch, and metric translation.  Captures
  the real camera-LiDAR lever arm, so 3D projection/overlay is possible.
* Targetless, no checkerboard, no ROS 2, no Open3D.  Runs on Windows with
  numpy/scipy and pyrealsense2.
* Robust trimming + Huber weights tolerate outliers, depth edges, and
  partial overlap.
* Coarse yaw search makes it independent of the initial mounting guess.
* Validation rejects the common failure modes (planar scene, few points,
  high residual, implausible translation/tilt, rival yaw).

**Limits**
* **Requires exclusive access to the D435**, so the tracker must be stopped
  for the run.  That is a 10-15 minute window, not something to do during a
  demo.
* **Needs a static, 3D-structured scene.**  A single flat wall is
  unobservable in yaw; a blank corridor is nearly so.  Crates/furniture at
  different ranges are ideal.
* **Narrow camera FOV.**  The D435 sees only ~55 deg horizontally, while the
  L2 sees 360 deg.  The overlap is a wedge, so a repetitive scene (rows of
  identical chairs, symmetric room) can produce a wrong-but-low-residual
  local minimum.  The rival-yaw warning and residual gates help, not cure.
* **No time sync.**  Static scene assumption; a moving person or camera
  invalidates the cloud correspondence.
* **Schema truncates rotation.**  Only yaw + translation are written; roll
  and pitch live in the diagnostic report.  If the mount is visibly tilted,
  fix the mechanics rather than relying on a hidden rotation.
* **Depth quality.**  Glass, mirrors, black fabric, direct sunlight, and
  surfaces beyond ~6 m degrade the cloud.  The ICP is only as good as the
  depth.
* **Compute.**  A run is seconds to tens of seconds depending on cloud size
  and `--coarse-top`; the synthetic suite takes ~50 s.

### Recommended use

1. Run **bearing** now.  It gives an immediately usable yaw and validates the
   pipeline end-to-end with the live app.
2. When the D435 can be freed and the scene has structure, run **ICP** and
   compare its yaw with the bearing result.  Agreement within ~2 deg is a
   strong cross-check; a large disagreement means one of the assumptions
   (level mount, intrinsics, scene, device owner) is wrong.
3. Keep the last known-good `extrinsics.json` (copy it with a date) before
   overwriting.  The file is small and JSON-diffable.

---

## 8. Safety / non-interference notes

* The tools only **read** the 8099 status and 8098 scan/frame endpoints.
* The bearing tool never opens the D435 and never sends control commands.
* The ICP tool opens the D435 only after the busy check, and only when the
  tracker is stopped.  It does not stop or restart any process.
* Tests bind ephemeral loopback ports; they do not start anything on 8096,
  8097, 8098 or 8099.
* Do not run `icp_calib.py` concurrently with the 8099 tracker, another
  calibration run, or `rs-enumerate-devices` holding the device.
* The dashboard/consumers should treat `fusion/extrinsics.json` as
  read-only; the calibration tools are the only writers.

---

## 9. File map

```
calibration/
  calib_common.py        schema validation, atomic write, HTTP, angle math
  bearing_calib.py       bearing-only yaw calibration (live 8099 + 8098)
  icp_calib.py           6-DoF ICP calibration + --synthetic validation
  requirements.txt       numpy, scipy (optional), pyrealsense2 (ICP only)
  CALIBRATION.md         this document
  icp_last_result.json   written by a real ICP run (diagnostics; git-ignored
                         is fine)
  tests/
    mock_rig.py          fake 8099/8098 on ephemeral loopback ports
    test_bearing_mock.py end-to-end bearing tests without hardware
    test_icp_synthetic.py synthetic ICP + guard tests
fusion/
  extrinsics.json        shared schema, consumed by the dashboard
```
