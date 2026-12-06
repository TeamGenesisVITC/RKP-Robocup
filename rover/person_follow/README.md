# Person Follower — detection / tracking / re-ID prototype

Step 1 of a RoboCup@Home-style person follower: take a **phone camera**, detect
people, track them, let the operator **click a person to lock**, and keep that
person locked across tracker-ID loss using an appearance signature and a motion
prior.  There is deliberately **no rover control, no ROS and no LiDAR** here.

The web UI runs on **port 8099** (the L2 live viewer uses 8098 and is untouched).
`dsa/dsa.ino` and everything under `L2_live_viewer/` are not modified.

---

## 1. What it does

| Stage | Default | Fallback without torch |
|---|---|---|
| Camera input | MJPEG stream, repeated JPEG, or a JPEG snapshot URL (`http://172.20.10.1:8080/video`) | RealSense D435 colour + aligned depth, webcam, video file, synthetic test source |
| Person detection | Ultralytics **YOLO11n**, COCO class 0 | **OpenCV HOG + Dalal–Triggs SVM** |
| Tracking | Ultralytics **BoT-SORT** (default; ByteTrack and TrackTrack selectable) via `model.track(persist=True)` | built-in greedy **IoU tracker** (constant-velocity prediction, time-based expiry) |
| Target re-ID | torso **HSV histogram** + optional **OSNet** and **InsightFace** embeddings, plus a predicted-position prior | HSV + position |
| UI | annotated **MJPEG** stream, boxes with IDs, target in orange, click-to-lock, source/threshold controls, live status | same |

The detector is chosen at startup (`auto`): YOLO if `torch` + `ultralytics`
are importable, else HOG.  Nothing ever installs or downloads PyTorch by
itself.  If YOLO is requested but cannot be constructed, the pipeline records
the reason in `/api/status` and continues with HOG.

---

## 2. Install

Python 3.10+ (developed on **Windows, Python 3.13.4**, OpenCV 4.12, numpy 2.3).

### 2.1 Core (OpenCV, numpy, requests)

```powershell
cd C:\Users\Ishan\OneDrive\Documents\RKP\person_follow
python -m pip install -r requirements.txt
```

Optional but recommended: use a virtual environment.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2.2 YOLO11n + BoT-SORT (when you are ready)

Install **CPU-only PyTorch** first on Windows (this is the exact index URL):

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available())"
python -m pip install ultralytics
```

If you have an NVIDIA GPU on the dev machine, install the CUDA wheel from
`https://pytorch.org/get-started/locally/` instead of the CPU index.

The first `YOLO("yolo11n.pt")` call downloads the weights (~5 MB) into the
current directory.  To pre-fetch them:

```powershell
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
```

### 2.3 Orin NX / JetPack

Do **not** install the generic PyTorch wheel on a Jetson.  Use the
JetPack-compatible PyTorch/torchvision wheels from NVIDIA (or the matching
NGC container), then confirm CUDA works **before** adding Ultralytics:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
pip install ultralytics
```

Ultralytics will then keep the existing torch.  If pip insists on replacing it,
install with `pip install --no-deps ultralytics` and add only its light
dependencies (`pyyaml requests scipy matplotlib pandas seaborn psutil py-cpuinfo`;
check `pip show ultralytics` for the current list).

Optional TensorRT speed-up on Orin (export once, then point `--model` at it):

```bash
yolo export model=yolo11n.pt format=engine imgsz=640 half=True
python run.py --source http --url http://172.20.10.1:8080/video --model yolo11n.engine
```

The TensorRT path is untested on this dev machine (no Jetson here); `.pt`
weights are the tested/documented default.

### 2.4 Intel RealSense D435 (optional colour + depth)

```powershell
python -m pip install pyrealsense2
python run.py --source realsense
```

`pyrealsense2` is imported lazily. With no device attached the app still starts,
the UI/source status shows `no RealSense device found (0 devices)`, and the
stream shows the normal "waiting for camera" placeholder. Nothing is hard-coded
to a serial: by default the first enumerated device is used, or pass
`--rs-serial <serial>` to choose one. Depth is aligned to colour and reported in
metres; `--no-depth` requests colour only. If the depth stream fails, the source
falls back to colour and the target distance shows `no depth`.

### 2.5 Optional OSNet appearance embeddings

Requires PyTorch from 2.2/2.3.

```powershell
python -m pip install torchreid
# if that fails on Python 3.13, install from source:
python -m pip install git+https://github.com/KaiyangZhou/deep-person-reid.git
```

Run with `--osnet`.  The default model is **OSNet-AIN x1.0** trained on MSMT17.
torchreid does **not** auto-download ReID checkpoints (only ImageNet weights),
so fetch the 17.3 MB file once:

```powershell
python -m pip install gdown
python -c "import gdown, os; out=os.path.expanduser('~/.cache/torch/checkpoints/osnet_ain_x1_0_msmt17.pth'); os.makedirs(os.path.dirname(out), exist_ok=True); gdown.download(id='1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal', output=out)"
```

The file lands in `~/.cache/torch/checkpoints/osnet_ain_x1_0_msmt17.pth`
(`C:\Users\<you>\.cache\torch\checkpoints\...` on Windows).  If it is absent,
or the installed torchreid cannot build the AIN architecture, the embedder
**falls back to `osnet_x0_25` MSMT17**; if that checkpoint is absent too it uses
ImageNet features (much weaker).  The actual model and the reason are shown in
`appearance.notes` in `/api/status` and in the UI, so a silent downgrade is not
possible.  Override the model with `--osnet-model osnet_x0_25` (or another
`osnet_*` name from the torchreid zoo).

OSNet is used for every enrolled target and for up to four re-ID candidates at
2 Hz; the HSV histogram is still computed every frame.  Crops are full-body and
converted **BGR → RGB** before the torchreid transform, as its models expect.

### 2.6 Optional face embeddings

```powershell
python -m pip install insightface onnxruntime
```

Run with `--face`.  InsightFace `buffalo_s` (~300 MB) downloads to
`~/.insightface` on first use.  On Orin install the NVIDIA `onnxruntime-gpu`
wheel and make sure `CUDAExecutionProvider` is available.  **Check the
InsightFace model licence** before any non-research deployment.

Both optional embedders fail soft: if import/inference fails, the status JSON
shows a note and the pipeline keeps running with HSV only.  They are **off by
default** so a fresh run never downloads large models unexpectedly.

---

## 3. Run

```powershell
# Phone camera (default URL)
python run.py

# Synthetic scene: no camera, no torch — good first run
python run.py --source test --open

# RealSense D435 (colour 640x480@30 + aligned depth by default)
# This is the exact production command: BoT-SORT + OSNet-AIN x1.0.
python run.py --source realsense --port 8099 --osnet
# Same thing with every new default spelled out:
python run.py --source realsense --port 8099 --tracker botsort --osnet --osnet-model osnet_ain_x1_0
python run.py --source realsense --no-depth --rs-serial <serial>
python run.py --source realsense --tracker bytetrack --osnet-model osnet_x0_25

# Local webcam / recorded clip
python run.py --source webcam --camera-index 0
python run.py --source video --video C:\videos\walk.mp4
python run.py --source video --video C:\videos\walk.mp4 --no-loop

# Another phone URL
python run.py --source http --url http://192.168.1.23:8080/video

# With YOLO + OSNet once installed
python run.py --source http --osnet
```

Open **http://localhost:8099/** (or the machine's LAN IP from another device).
Status JSON: **http://localhost:8099/api/status**.

> With `--source test` and `--detector auto`, the pipeline intentionally uses
> the rendered scene's **ground-truth boxes** (backend name `synthetic`) so the
> tracker/re-ID logic can be tested without any model.  Pass
> `--detector hog` or `--detector yolo` to run a real detector on the synthetic
> scene.  No other source ever uses ground truth.

Useful flags:

```
--source http|webcam|video|test|realsense
--url URL                           --camera-index N
--video PATH [--no-loop]
--rs-width 640 --rs-height 480 --rs-fps 30
--no-depth                          --rs-serial SERIAL
--detector auto|yolo|hog|synthetic  --model yolo11n.pt
--width 640                         --fps 15
--conf 0.35                         --threshold 0.55
--tracker botsort|bytetrack|tracktrack
--osnet                             --osnet-model osnet_ain_x1_0
--face
--host 0.0.0.0                      --port 8099
--test-cycle 24                     --open -v
```

Tracker parameters are bundled in `person_follow/tracker_configs/` and passed
to Ultralytics by absolute path, so a package upgrade cannot silently change
them.  BoT-SORT uses `track_high_thresh 0.5`, `track_low_thresh 0.1`,
`new_track_thresh 0.6`, `track_buffer 45` and GMC `sparseOptFlow`.  ByteTrack
keeps the upstream defaults it had before BoT-SORT became the default.
`tracktrack` needs Ultralytics >= 8.4; on older builds the first inference
raises, the reason is reported and the pipeline switches to HOG after three
failures, exactly like any other unavailable YOLO path.  `--tracker` only affects the YOLO backend;
HOG/synthetic sources keep using the IoU tracker.

The default processing width is 640 px and the default cap is 15 processed
FPS.  Frames are resized before detection; the UI stream is the processed
frame, so click coordinates map directly to the stream.

---

## 4. Using the UI

1. Pick the source on the right, press **Apply source**.
2. **Click a person** in the video.  A click inside a box locks the smallest
   containing box; a click within 60 px of a box locks the nearest one.
   Only confirmed, current (non-stale) tracks can be locked.
3. The locked person is drawn in **orange** with `TARGET #id sim 0.93`; with a
   RealSense depth stream the metric distance is added (`2.41 m` in the Target
   card and on the overlay). If depth has no valid pixels it shows `no depth`.
4. **Esc** or **Clear target** unlocks.
5. Tune **Re-ID threshold**, **appearance floor**, **YOLO confidence**, and
   **Max processing FPS**, then **Apply tuning**.  Threshold changes take
   effect on the next re-ID attempt without restarting.
6. The *Visible people* list has a `lock` button per track (same as clicking).

If the stream is interrupted, the UI keeps serving a **SIGNAL LOST /
RECONNECTING** placeholder; the MJPEG connection recovers automatically.

---

## 5. How enrollment and re-ID work

### Enrollment

* The torso crop is taken from **16 % to 60 % of the box height** and with an
  18 % horizontal margin, so the head and legs do not pollute the descriptor.
* The mandatory descriptor is a **16×4 hue/saturation HSV histogram** of that
  crop, masked to colourful pixels, lightly Gaussian-smoothed, L1-normalized.
* The histogram is blended 50/50 with the mean histogram of the track's last
  ~6 frames (a tiny per-track ring buffer) for a more stable signature.
* With `--osnet` / `--face`, the same torso / upper-box crop also produces a
  normalized embedding.  Modalities actually active are shown in the UI and
  in `/api/status`.
* The signature also stores the target's last centre, velocity and box size.

### While locked (ACQUIRED)

* The tracker ID is followed every frame.  The HSV similarity is checked
  continuously; if it falls below the **appearance floor** for 10 consecutive
  frames (default), the lock is dropped.  This catches IoU ID switches at
  crossings instead of silently following the wrong person.
* Missing detections are tolerated for **0.35 s** (`target_lost_grace_s`)
  before the state becomes **LOST**.
* If the track remains visible and appearance is good, the histogram gets a
  slow EMA update (α = 0.03) and kinematics are refreshed.

### LOST / re-identification

* Only **fresh, confirmed** tracks are candidates; ghost/predicted boxes are
  never re-locked.  The just-lost track ID is excluded for 0.5 s.
* Every candidate's HSV histogram is compared first (cheap).  The top four
  candidates get optional OSNet/face comparison (throttled to 2 Hz).
* Score = **0.85 × appearance + 0.15 × predicted-position similarity**.
  Position is a Gaussian around `last_centre + velocity × elapsed`, with a
  tolerance that grows with lost time (0.18 → up to 0.58 of frame diagonal).
* Accept only if `score ≥ re-ID threshold` **and** `appearance ≥ appearance
  floor`.  The target ID changes to the new tracker ID; `reid_count`
  increments and the event is logged.
* The same signature is kept, so repeated losses/returns do not need a new
  click.  There is no automatic unlock timeout: the target stays LOST (and
  keeps searching) until a match is found or you clear it.

Suggested thresholds: **0.60–0.75 with HSV only**; **0.50–0.65** with OSNet
and/or face.  The UI default is 0.55 so the synthetic demo re-acquires easily.

---

## 6. Status JSON

`GET /api/status` (alias `/status.json`) returns, among other fields:

```json
{
  "ok": true,
  "source": {
    "kind": "http", "connected": true, "frames": 1234, "reconnects": 0,
    "spec": {"kind": "http", "url": "http://172.20.10.1:8080/video", "...": "..."}
  },
  "pipeline": {
    "fps": 14.6, "frames_processed": 812, "frame_size": [640, 360],
    "stale": false,
    "detector": {"backend": "yolo", "detail": "Ultralytics YOLO11 (yolo11n.pt) + BoT-SORT",
                 "native_tracking": true, "requested": "auto", "reason": ""},
    "tracker": "botsort"
  },
  "target": {
    "state": "acquired",          // none | acquired | lost
    "track_id": 4, "similarity": 0.91, "reid_count": 1,
    "lost_seconds": 0.0, "modalities": ["hsv", "osnet"],
    "threshold": 0.55, "bbox": [214.0, 96.0, 291.0, 310.0],
    "distance_m": 2.41,            // null for colour-only sources / no valid depth
    "depth": {"available": true, "roi": [214, 96, 291, 310],
              "valid_pixels": 1820, "coverage": 0.68}
  },
  "appearance": {"modalities": ["hsv", "osnet"], "notes": []},
  "detections": [
    {"id": 4, "bbox": [214.0, 96.0, 291.0, 310.0], "score": 0.87,
     "fresh": true, "stale_s": 0.0, "is_target": true, "label": "person"}
  ]
}
```

HTTP endpoints:

| Method | Path | Body | Purpose |
|---|---|---|---|
| GET | `/` | — | web UI |
| GET | `/stream` | — | MJPEG, multipart boundary `frame` |
| GET | `/api/frame.jpg` | — | latest annotated JPEG |
| GET | `/api/status`, `/status.json` | — | full status JSON |
| GET | `/healthz` | — | `{"ok": true}` |
| POST | `/api/enroll` | `{"x": 320, "y": 200}` | lock person at stream pixel |
| POST | `/api/enroll_track` | `{"id": 4}` | lock by current tracker ID |
| POST | `/api/clear` | `{}` | unlock |
| POST | `/api/source` | `{"kind":"http","url":"..."}` or `{"kind":"test","test_cycle":12}` | switch source at runtime |
| POST | `/api/settings` | `{"similarity_threshold":0.6,"conf":0.3,"max_proc_fps":12}` | live tuning |

---

## 7. Architecture

```
person_follow/
├── run.py                      CLI entry point
├── requirements.txt
├── README.md
├── scripts/
│   └── measure_rss.py          start an ephemeral instance, sample RSS with psutil
├── person_follow/
│   ├── config.py               dataclass + validation
│   ├── options.py              tracker / OSNet model choices (no heavy imports)
│   ├── types.py                Detection, IoU, FramePacket (colour + depth)
│   ├── depth.py                median depth inside the target box (metric, fail-soft)
│   ├── sources.py              MJPEG/HTTP, webcam, video, synthetic, RealSense D435
│   ├── detector.py             YOLO11n+BoT-SORT/ByteTrack/TrackTrack, HOG, synthetic
│   ├── tracker.py              SORT-lite IoU tracker, unified Track type, config paths
│   ├── tracker_configs/        bundled botsort.yaml / bytetrack.yaml / tracktrack.yaml
│   ├── reid.py                 torso HSV signature, OSNet-AIN/InsightFace, TargetManager
│   ├── pipeline.py             worker thread, bounded frame slot, commands, status
│   ├── overlay.py              boxes / target highlight / banners / placeholders
│   ├── webui.py                HTTP server + single-file web UI
│   └── app.py                  wiring + lifecycle
└── tests/
    ├── _helpers.py             wait/port/MJPEG helpers
    ├── _mjpeg_server.py        local test camera with disconnect/reconnect
    ├── test_units.py           tracker, histogram, deterministic re-ID, fallback
    ├── test_tracker_osnet_options.py tracker validation + OSNet-AIN fallback
    ├── test_depth_calibration.py depth median, missing RealSense, frozen IMU
    ├── test_http_e2e.py        full HTTP/UI/click/lost/re-ID flow on 8099
    └── test_source_reconnect.py MJPEG disconnect + reconnect on 8097
```

Resource bounds for an 8 GB Orin NX:

* one latest **raw** frame + one latest **annotated JPEG** frame, no queue;
* slow MJPEG clients only get the newest JPEG (never a backlog);
* HTTP receive buffer capped at 4 MB, JPEG frame size capped at 4 MB;
* tracker capped at 64 tracks, UI lists at 50, re-ID candidates at 4;
* torso history capped at 48 tracks × 6 small histograms;
* HTTP source keeps one connection at a time and reconnects with exponential
  backoff (0.5 → 5 s); plain JPEG snapshot URLs are polled at ~5 fps without
  reconnect backoff;
* frames resized to ≤ `--width` (default 640) before detection.

### Memory (measured, psutil)

Measured on the dev machine (Windows, Python 3.13.4, CPU-only torch 2.15,
Ultralytics 8.4) with `scripts/measure_rss.py`, port 8094, synthetic test source
unless noted.  Peak RSS is the process tree:

| Configuration | Peak RSS |
|---|---|
| `--source test` (synthetic detector, IoU) | 57 MB |
| `--source test --detector yolo --tracker bytetrack` | 398 MB |
| `--source test --detector yolo --tracker botsort` | 399 MB |
| `--source test --detector yolo --tracker tracktrack` | 400 MB |
| `--source test --osnet` (AIN x1.0, enrolled) | 676 MB |
| `--source test --osnet --osnet-model osnet_x0_25` (enrolled) | 652 MB |
| `--source test --detector yolo --osnet` (AIN x1.0 loaded) | 726 MB |
| `--source video --detector yolo --osnet` (4 people, enrolled, AIN x1.0) | 757 MB |
| same, `--tracker bytetrack` | 756 MB |
| same, `--osnet-model osnet_x0_25` | 744 MB |

BoT-SORT costs about **1–2 MB** over ByteTrack; OSNet-AIN x1.0 costs about
**13 MB** over x0.25.  The whole app stays around **0.76 GB**, and the three
services together (person follower + L2 viewer + fusion dashboard) around
**0.82 GB**, well under the 4 GB budget.  The current D435 process with x0.25
measured 735 MB before the upgrade.  Note that YOLO finds no people in the
abstract synthetic scene, so the tracker comparison there exercises the
tracker/GMC setup but not association; the `video` rows use a 4-person clip
made from Ultralytics' `bus.jpg` so tracking and ReID actually run.

---

## 8. Tests

No camera and no torch required:

```powershell
cd C:\Users\Ishan\OneDrive\Documents\RKP\person_follow
python -m unittest discover -s tests -v
```

The suite covers:

* IoU tracker ID continuity, expiry after `max_age`, click selection;
* torso histogram separation (lighting shift vs. different colour);
* deterministic **enroll → occlusion → LOST → re-ID** using the synthetic
  scene and a fake clock, including a check that the red distractor is never
  locked;
* missing-YOLO → HOG fallback (skipped when Ultralytics is installed);
* tracker option validation (`botsort`/`bytetrack`/`tracktrack`, bundled YAML
  parameters) and OSNet fallback when the AIN x1.0 checkpoint is missing, when
  an explicit path is missing, or when torchreid cannot build the architecture;
* depth median ignores zero/NaN, scales processing boxes to full-resolution
  depth, and returns a fail-soft empty result;
* RealSense missing-device and missing-pyrealsense2 paths report an error
  without raising (no hardware needed);
* IMU calibration with synthetic accelerometer packets: unstable samples are
  rejected, the settled rotation is frozen, and `--level-live` keeps updating;
* full HTTP flow: UI HTML, status aliases, JPEG frame, MJPEG stream,
  wrong-click rejection, click-to-lock, LOST and re-acquisition with a new
  tracker ID, lock-by-ID, clear, live settings, runtime source switch;
* HTTP camera disconnect (server killed) → reconnect (server restarted), with
  placeholder frames still being served;
* JPEG snapshot URL polling (`Content-Type: image/jpeg`, one image per GET)
  without counting each poll as a reconnect.

Ports 8096, 8097 and **8099** must be free; all are closed in `finally` blocks.
The suite takes ~13 seconds on the dev machine.  If the production instance is
running, run the unit modules only (and use the synthetic E2E on port 8094):

```powershell
python -m unittest tests.test_units tests.test_tracker_osnet_options tests.test_depth_calibration -v
python run.py --source test --port 8094
```

---

## 9. Known limitations

* **HSV-only re-ID is coarse.** On OpenCV's `vtest.avi` pedestrian clip,
  same-track torso-histogram similarity had median 0.90, but different people
  with similar clothing reached ~0.8.  Use OSNet and/or face embeddings, a
  higher threshold and briefly visible re-acquisition for crowded scenes.
* The IoU tracker can swap IDs when two people cross; the appearance guard
  detects most swaps and re-IDs, but for a few frames the wrong box can be
  highlighted while the guard counts up.
* HOG misses partial occlusion, back-facing and unusual poses, and is slower
  per frame than YOLO on GPU.  It exists to make the pipeline testable without
  PyTorch, not as a production detector.
* The position prior assumes a mostly **static phone**.  When the camera pans
  sharply, appearance still dominates (85 %), but re-ID is delayed by the
  position term.
* MJPEG latency/compression depends on the phone app; there is no TLS, auth
  or encryption.  Run it on a trusted LAN.  Bind `--host 127.0.0.1` if only
  local access is wanted.
* One target at a time.  Depth is available only from the RealSense source and
  is a robust median over the target box, not a calibrated ground-plane range;
  LiDAR fusion and robot velocity output are not included.  The target
  box/state/distance are available in `/api/status` for the next step.
* Face embeddings only help if a detectable face was visible **at enrollment**;
  OSNet works from the torso and is the better general-purpose option.
* TensorRT export on Orin and the optional embedders are implemented but were
  **not testable on this dev machine** (no torch/ultralytics, no Jetson).

---

## 10. Next step (not included)

The next step (rover follower) can consume `/api/status` and use the target
bbox centre/size as a bearing/distance proxy.  Keep this repository free of
motor commands until the perception loop is validated on the robot.
