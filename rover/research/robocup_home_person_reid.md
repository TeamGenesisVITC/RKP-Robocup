# Person Detection, Tracking, and Re-ID for RoboCup@Home-Style Person Following

**Scope:** what RoboCup@Home teams actually deploy (2023–2026), what works on an 8 GB Jetson Orin NX with a phone camera, and a concrete stack for a student prototype.

**Bottom line:** the competitive stack is boring and modular: a small YOLO person detector, a motion-only tracker (ByteTrack/BoT-SORT), and a *separate* appearance Re-ID step applied only to the target and to newly appearing tracks. Nobody wins by running the biggest ReID model. They win by fusing cues (body embedding + face + LiDAR/leg tracks + spatial continuity), keeping the gallery multi-view, and having an explicit recovery behaviour ("please wave") when the target is lost.

---

## 1. What teams actually run (2023–2026)

RoboCup@Home perception is dominated by **YOLO for people and objects**, **RGB-D + 2D LiDAR for geometry**, and **a separate face/body embedding model for identity**. The league has no single mandated stack; teams reuse ROS 1/ROS 2 drivers and off-board GPUs.

| Team / platform | Person perception | Identity handling | Notable |
|---|---|---|---|
| **NimbRo@Home** (Uni Bonn), TIAGo++ omni + ZBOX RTX A4500 | YOLOv8 pose + face detection; RGB-D person detections fused with 2D LiDAR leg tracks; RetinaFace + metric face embeddings; VGG-Face/DeepFace in 2024 | Face embedding gallery; body/person descriptor attached to tracks; re-ID when track is lost; if re-ID fails, **asks the operator to wave** | 1st OPL 2024, 2nd 2025, 3rd 2026. Fuses modalities rather than trusting one model. [1][2][3] |
| **UT Austin Villa@Home**, Toyota HSR | YOLOv8-pose keypoints; **BoT-SORT adapted to track 2D positions in the map frame**, not image boxes | Re-ID model fires when a person leaves and re-enters view; on-demand re-ID from a candidate list in Receptionist | Clean example of map-frame tracking + explicit re-entry logic. Off-board compute. [4] |
| **SocRob@Home**, TIAGo | General-purpose detector + people multi-tracker; person-of-interest follower; deep Re-ID research | Person-of-interest tracker inherited from earlier ERL work | 3rd OPL 2024; long track record in person following. [5] |
| **ToBI** (Bielefeld), TIAGo | YOLOX for objects; **Strands People + OpenPose + CFTLD/Bayes tracking** for people | Classical HRI pipeline, not deep Re-ID | Shows the "old" stack still in use; Jetson AGX Orin 64 GB onboard. [6] |
| **Hibikino-Musashi@Home**, HSR/custom | YOLOv8 + GroundingDINO + NanoSAM, TensorRT quantisation | Task-level identity, not a Re-ID research focus | DSPL champion 2025. [7] |
| **Tidyboy**, Lucio/HSR | Modular service-robot framework, deep-learning perception | Not person-ReID-specific in TDPs | 1st OPL 2025 and 2026; OPL/DSPL/SSPL merged in 2026. [8][9] |
| **SinfonIA Uniandes**, Pepper (SSPL) | YOLO detector + PID visual servoing | Target = largest/nearest person | SSPL 2024 winner; reported ~80% tracking success on walks under one minute. [10] |
| **RoBorregos**, custom | YOLOv8n + MediaPipe pose; FastReID-style `ft_net` (ResNet-IBN) + cosine feature bank | Target selected by largest box; features stored per track; re-match on cosine | Open-source ROS 1 code, useful reference implementation. [11] |

Two league-wide facts are worth knowing:

- In a study of the 18 qualified OPL teams at RoboCup@Home 2024, **14 used YOLO** for object recognition and/or people; only 1 of 18 mentioned fairness/bias considerations. [12]
- The rulebook does not prescribe perception algorithms. It asks for gaze at the person being addressed and dynamic following; the implementation is free. [13]

---

## 2. Person detection

### 2.1 Model and class choice

- **COCO class 0 = person.** Everything else is noise for this task. Train or export with `nc=1` if you fine-tune; it removes 79 irrelevant classes and slightly reduces head cost.
- **YOLOv8/v11 are the practical default.** YOLO11n/s give a better accuracy/latency point than v8 at the same size (YOLO11n COCO mAP50-95 39.5 vs 37.3 for v8n; YOLO11m has ~22% fewer parameters than v8m at higher mAP). [14][15]
- **YOLOX** is still used by teams with older ROS 1 stacks (e.g. ToBI) and is a fine anchor-free alternative, but the ecosystem (export, tracking, docs) is smaller. [6]
- **YOLO-pose** is the common two-for-one: person boxes plus 17 keypoints for waving, pointing, raising arms, and "is this person facing me?". NimbRo and UT Austin both use pose models. [1][4]
- Segmentation is unnecessary for following; it doubles annotation cost and slows inference. Use boxes.

### 2.2 Training data

| Dataset | Size | Why use it |
|---|---|---|
| **COCO** person class | ~64k train images, person annotations | Broad poses, scenes, lighting; good pretraining. |
| **CrowdHuman** | 15,000 train / 4,370 val / 5,000 test images, **470k human instances, ~23 people/image** | Dense crowds and heavy occlusion — exactly the arena failure mode. [16] |
| **MOT17/MOT20** | video sequences with IDs | Tracker tuning and ID-switch evaluation, not detector training. |
| **Your arena footage** | 1,500–3,000 frames is enough | Domain shift: lighting, floor colour, team shirts, seated people, mannequins/posters. |

Practical recipe:

1. Start from COCO-pretrained YOLO11s.
2. Fine-tune on COCO-person + CrowdHuman full-body boxes, then on 1.5–3k arena frames.
3. Label with CVAT; use SAM to speed up boxes if you segment, but boxes are enough.
4. **Add negatives:** posters, mirrors, TV screens, reflections, mannequins, empty chairs with coats. These cause most false tracks.
5. Disable mosaic in the last ~10 epochs; add copy-paste crowd augmentation.
6. Evaluate **AP75 and recall at conf 0.25**, not just mAP50 — a missed person is worse than a slightly loose box.

### 2.3 Deployment on Jetson

The standard path is **PyTorch → ONNX (opset 17) → TensorRT FP16 engine**, built *on the target* (engines are not portable across JetPack/TensorRT/GPU versions):

```python
from ultralytics import YOLO
m = YOLO("yolo11s.pt")
m.export(format="onnx", imgsz=640, opset=17, simplify=True)
# on the Orin:
m.export(format="engine", imgsz=640, half=True, device=0, workspace=4)
```

- Use **FP16**, not FP32. INT8 gains ~15–25% but needs a representative calibration set and hurts small/distant people; not worth it for a first prototype.
- Build two engines: **640** for normal following, **960** for far-field search in large rooms. Rebuild takes minutes; cache the `.engine` files.
- For multi-stream or zero-copy, DeepStream + `DeepStream-Yolo` is the production route; for one camera, Ultralytics + TensorRT is simpler. [17][18]

---

## 3. Multi-object tracking

### 3.1 The algorithms

| Tracker | Appearance | Camera-motion compensation | Occlusion strategy | Strength | Weakness | In Ultralytics |
|---|---|---|---|---|---|---|
| **ByteTrack** | None | No | Two-stage association: high-score first, then low-score detections rescue existing tracks | Fastest; very strong baseline | ID switches when people cross or look alike | Yes (`bytetrack.yaml`) |
| **BoT-SORT** | Optional ReID | Yes (GMC: sparse optical flow / ORB / ECC) | ByteTrack + Kalman + optional appearance | Best general choice on a moving robot | ReID branch adds cost; CMC costs a few ms | Yes (`botsort.yaml`; long-time default) |
| **DeepSORT** | Yes (MobileNet/OSNet) | No | Mahalanobis + cosine gallery | Mature, easy to reason about | Weak detector coupling; appearance gallery drifts | Not core; `deep_sort_realtime` / BoxMOT |
| **StrongSORT** | Yes (BoT features) + AFLink/GSI | No explicit CMC | NSA Kalman, EMA appearance, offline tracklet linking + interpolation | Best offline MOT quality | AFLink/GSI are offline; heavier | BoxMOT |
| **OC-SORT / Deep OC-SORT** | Optional | Yes (Deep variant) | Observation-centric re-update, recovery, momentum | Handles non-linear motion and abrupt turns | More knobs | Yes (since 8.4.63) |
| **TrackTrack** | Optional | Yes | Track-perspective multi-cue association | New default in 2026; suppresses duplicate IDs | Newer, less field evidence | Yes (default when no tracker passed) |

MOT17 reference numbers (private detection): **ByteTrack 80.3 MOTA / 77.3 IDF1 / 63.1 HOTA; BoT-SORT 80.6 / 79.5 / 63.7; BoT-SORT-ReID is the first tracker above 80 IDF1.** [19][20] The metric that matters for following is **IDF1/AssA**, not MOTA: a tracker that misses a few frames is fine; a tracker that swaps your operator with a teammate is a failed task.

### 3.2 What "standard in Ultralytics" means

- ByteTrack and BoT-SORT have shipped for years. BoT-SORT was the default `botsort.yaml` for most of the v8 era.
- Since **Ultralytics 8.4.63** the default is **TrackTrack**; OC-SORT, Deep OC-SORT, and FastTracker are also bundled. [21]
- Ultralytics' ReID is **off by default** (`with_reid: False`) because it costs per-track inference every frame. You can enable it with `model: auto` (YOLO backbone features) or a custom ONNX/TensorRT encoder. [21]

### 3.3 Practical tuning for a following robot

- **Track in image space, then project to bearing** using the camera intrinsics. Do not put the tracker in map space unless you have good odometry; map-frame tracking (UT Austin) is better for long-term identity but needs reliable localisation. [4]
- **ByteTrack** settings that work well at 15–30 FPS: `track_high_thresh: 0.5`, `track_low_thresh: 0.1`, `new_track_thresh: 0.6`, `match_thresh: 0.8`, `track_buffer: 45` (~1.5–3 s).
- **BoT-SORT** on a moving phone/robot: keep `gmc_method: sparseOptFlow`; `none` only for a fixed camera. This is the single biggest win against camera-motion-induced ID switches.
- **Crowds:** lower `new_track_thresh` slightly (0.55) to avoid ID churn, raise `track_buffer`, and enable appearance matching only for the target (see §4). Detector NMS at IoU 0.5–0.6; higher IoU merges overlapping people.
- **Do not** rely on the tracker to re-identify someone after a 10 s absence. That is a ReID problem, not a tracking problem.

---

## 4. Re-identification

### 4.1 Models and numbers

| Model | Params | Market-1501 R1 / mAP | MSMT17 → Market-1501 (cross-domain) | Notes |
|---|---|---|---|---|
| **OSNet x0.25** | 0.2 M | 91.2 / 75.0 | 59.9 / 31.0 | 0.9 MB ONNX; weakest discrimination; pair with motion. |
| **OSNet x0.5** | 0.6 M | 92.5 / 79.8 | 64.3 / 34.9 | Good compromise. |
| **OSNet x1.0** | 2.2 M | 94.2 / 82.6 | 66.6 / 37.5 | 8.7 MB; the usual default. |
| **OSNet-AIN x1.0** | 2.2 M | — | **70.1 / 43.3** | Best cross-domain model in the torchreid zoo at the same size. Recommended. |
| **FastReID R50** | ~23 M | 96.3 / 90.3 | 85.1 / 65.4 (MSMT17) | Strong but heavier; good if you have GPU headroom. [22] |
| **CLIP-ReID (ViT)** | ~100 M+ | ~95 / 89 | 86.7 mAP / 91.1 R1 with re-ranking | Best accuracy, **not real-time on Orin NX**; use offline or not at all. [23] |

Same-domain numbers are misleading. On real phone footage, the same person from a different view scores **cosine 0.48–0.58**, while different people can reach **0.58**; same-view re-sightings score ~0.90. [24] That overlap is the whole problem: a single-frame 0.75 threshold rejects legitimate re-sightings and a 0.5 threshold accepts strangers.

### 4.2 Enrollment UX (three options, in order of practicality)

1. **Click-to-enroll (recommended baseline).** Live view with boxes; the operator or teammate clicks the target box. The system then captures a 5–6 s burst while the person turns slowly (front, 3/4, back, side). This is what most teams effectively do with an RViz/GUI selection, and it gives you multi-view data for free.
2. **Face-first enrollment (Receptionist-style).** Robot detects the largest frontal face, asks for a name, stores 3 ArcFace embeddings plus 3 body crops. Good for "learn the guest's name"; insufficient alone for following because the operator often faces away.
3. **Tournament selection (disambiguation).** When several candidates match, compare aggregate scores over a 1–2 s window and pick the winner; if the margin is <0.05, ask the person to step forward or wave. This is the practical version of "re-rank the gallery" and avoids a confident wrong lock.

**Quality gates before adding a crop to the gallery:**
- box height ≥120 px, aspect ratio w/h 0.25–0.6 (standing person);
- Laplacian variance above a blur threshold;
- keypoint visibility: both shoulders and at least one hip visible;
- detector confidence ≥0.6;
- not truncated at the image border.

**Gallery:** keep 5 body embeddings (one per view) and 3 face embeddings; update with EMA (α≈0.9) only when the track is confident and the match is unambiguous. Store L2-normalised float16 vectors; a person is ~5 KB, not a photo.

### 4.3 Re-acquisition after an ID switch

A robust target manager is a state machine, not a similarity threshold:

```
SEARCHING -> ENROLLING -> TRACKING -> LOST -> REACQUIRING -> TRACKING
                                     \-> ASK_TO_WAVE -> TRACKING / ABORT
```

- On track loss, keep the last known bearing and velocity; search a spatial gate first (±25° and expected distance) before running ReID on the whole frame.
- Run ReID on **new/unconfirmed tracks only**, every 3rd frame, batched (up to 8 crops). Do not embed every person every frame.
- Require **3 of the last 5** frames above the accept threshold, or a 5-frame mean above threshold + 0.05. A single frame is never enough.
- **Accept ≥0.65, reject ≤0.45, ambiguous 0.45–0.65** for OSNet-AIN on MSMT17 weights, calibrated on your own footage. These are starting points, not universal constants. [24]
- If no match after ~10 s, ask the operator to wave (NimbRo's fallback) and detect the wave with pose keypoints; after ~30 s, abort and re-enroll. [1]
- If a face is visible and matches at ≥0.45 ArcFace cosine, let face override body — it is much more discriminative when frontal.

### 4.4 Colour/appearance features

HSV histograms of the torso are cheap and surprisingly useful as a tie-breaker, but they fail on same-coloured team shirts — which is exactly the RoboCup situation. Use them as a **gating/auxiliary** cue (e.g. 10% of the score), never as the primary identity. Deep embeddings already encode clothing colour; adding a histogram mostly helps when the deep model is uncertain.

---

## 5. Face recognition

| Option | Model | Accuracy | Verdict |
|---|---|---|---|
| **InsightFace `buffalo_l`** | SCRFD-10GF detector + ResNet50 ArcFace, 512-d | LFW 99.83; MR-ALL 91.25; IJB-C(E4) 97.25 | **Recommended.** 326 MB pack; excellent 1:1 verification. [25] |
| **InsightFace `buffalo_s` / `buffalo_sc`** | SCRFD-500MF + MobileFaceNet | LFW 99.70; MR-ALL 71.87 | 159 MB / 16 MB; use if memory or latency is tight. |
| **dlib** | ResNet-34, 128-d | LFW 99.38 | Easy install, but old and weaker under pose/illumination. |
| **FaceNet** | Inception/ResNet, 128/512-d | LFW 99.63 | Legacy; no advantage over ArcFace. |

Notes:
- **InsightFace models are non-commercial research only.** Fine for RoboCup/student research; check before any product use. [25]
- Fairness is a real engineering issue: `buffalo_l` reports **94.70% on Caucasian vs 74.96% on East Asian** faces in its own MR-ALL breakdown. Test on your actual team and volunteers; do not present it as a general-purpose identity system. [25]
- On Orin, SCRFD-10GF at 640 is roughly 10–15 ms, ArcFace R50 ~5–8 ms; run the face pipeline at **5 Hz**, only when a face box is ≥80 px. InsightFace's own edge benchmark reports 16 ms for an INT8 IR50 recognition model on Jetson NX. [26]

### When face vs body

| Situation | Use |
|---|---|
| Receptionist / "learn my name" | **Face** (frontal, cooperative) |
| Carry My Luggage / follow through a crowd | **Body** (operator often faces away) |
| Restaurant / waving guest | Face + pose (wave) |
| Re-acquisition after long occlusion | Body first, face as a strong confirm |

Face alone fails when the person turns around; body alone fails among identical uniforms. Fuse them: `score = 0.5*face + 0.4*body + 0.1*motion` when a face is available, otherwise `0.85*body + 0.15*motion`.

### Privacy and consent

The RoboCup@Home rulebook (2026/2027 source) contains **no explicit consent or GDPR clause**; it regulates robot behaviour and safety, not data handling. Data protection therefore comes from the venue's law (GDPR in the EU), the event's privacy policy, and the organisers' media rules. [13][27][28]

Practical policy for a student team:
- Enroll **only consenting team members and briefed volunteers**; show a one-screen consent notice.
- Store **embeddings, not images**; hash names/IDs; keep everything on the robot; no cloud.
- Delete galleries at the end of the session/event; provide a "forget me" button.
- Do not use face recognition for access control, emotion, gender, or any attribute inference. The 2025 inclusivity study found teams using CLIP to describe volunteers' appearance without bias safeguards — avoid that. [12]

---

## 6. Realistic performance on Orin NX 8 GB

**Hardware:** 1024 CUDA cores, 32 Tensor Cores, 6-core Cortex-A78AE, 8 GB LPDDR5 at **102.4 GB/s**, 10–25 W, up to ~100 TOPS sparse INT8 (~50 dense). The 8 GB and 16 GB modules share the GPU but the 8 GB runs at lower clocks (765 vs 918 MHz), so expect ~15–20% less throughput than 16 GB benchmark numbers. [29]

**Published TensorRT latencies (Orin NX 16 GB, 640×640, batch 1):** YOLO11n FP16 **5.27 ms**, YOLO11s **7.91 ms**, YOLO11m **15.55 ms**; INT8 is ~15–25% faster again. [18] On the 8 GB module, budget ~6.3 ms / ~9.5 ms for n/s.

**End-to-end estimates (720p phone stream, Python + TensorRT + tracker):**

| Pipeline | Estimated FPS | Notes |
|---|---|---|
| YOLO11n detect only | 40–70 | Decode + preprocess + TRT + NMS dominate, not the GPU. |
| YOLO11s detect only | 30–50 | Better small/distant people; usually the right choice. |
| YOLO11s + BoT-SORT (no ReID) | 25–40 | GMC costs 2–5 ms/frame. |
| + OSNet-AIN every 3rd frame, ≤8 people | 20–30 | ReID ~2–3 ms/crop on GPU; batch to avoid overhead. |
| + InsightFace at 5 Hz | 15–25 | Face path is bursty; don't run it every frame. |

**Memory budget (8 GB total):**

| Item | Approx. |
|---|---|
| Linux + JetPack + ROS 2 | 1.5–2.0 GB |
| CUDA context + TensorRT runtime | 0.6–1.0 GB |
| YOLO11s FP16 engine | 20–30 MB |
| OSNet-AIN engine | ~10 MB |
| InsightFace `buffalo_l` | ~350 MB (weights + activations) |
| App, OpenCV, buffers | 0.3–0.5 GB |
| **Total** | **~3.5–4.5 GB** → 3–4 GB headroom |

Do **not** keep PyTorch and TensorRT pipelines resident at the same time; export offline, run engines only. Use `jtop`/`tegrastats` and `nvpmodel -m 0` (max power) during runs; watch thermal throttling in a closed arena.

**TensorRT vs PyTorch:** typically 2–4× faster end-to-end, but one controlled YOLOv8 study on Orin NX found only **17.7%** at batch 2, with PyTorch more stable at larger batches. Measure your own model; do not assume a 6× marketing number. [30]

**ROS 2 integration pattern:**

```
camera_node  -> /image_raw (sensor_msgs/Image, best-effort, depth=1)
detector_node -> /detections (vision_msgs/Detection2DArray, class "person")
tracker_node  -> /tracks (Detection2DArray + tracking_id, or custom msg)
reid_node     -> /target_embedding, /target_id
target_manager -> /target_bearing, /target_distance, /target_state
follow_controller -> /cmd_vel
```

- Use `image_transport`, `vision_msgs`, and a **composable node container** with intra-process comms to avoid copies.
- Keep the detector and tracker in one process if you are latency-sensitive; ROS 2 Python overhead is real at 30 FPS.
- Log with `rosbag2` and debug with `foxglove_bridge`; do not debug a follower from `print()`.
- On Jetson, JetPack 6.x + Ubuntu 22.04 + ROS 2 Humble is the least painful combination; `jetson-containers` has Ultralytics/ROS images. [31]

---

## 7. Recommended stack for this prototype

### 7.1 Topology

```
Phone (MJPEG 1280x720@30, q=70)
   |  HTTP
   +--> Windows PC (dev): Python perception_core, no ROS, live debug GUI
   |
   +--> Orin NX (deploy): same perception_core wrapped in ROS 2 nodes
```

During development, run everything on the PC against the phone stream. Keep the perception code **transport-agnostic** behind a `FrameSource` interface (`MJPEGSource`, `ROSSource`, `VideoFileSource`). On the robot, the Orin pulls the phone stream directly over the robot's Wi-Fi/hotspot; no PC in the loop.

**Camera:** 720p, 30 FPS, MJPEG quality 70. MJPEG is 100–300 ms latency and 3–6 Mbps at 720p (1080p MJPEG is 8–15 Mbps), 3–6× the bandwidth of H.264. [32][33] That is acceptable for following at 0.5–1.0 m/s, **not** for a tight visual servo. Lock exposure/white balance if the camera app allows it; auto-exposure hunting is a top cause of ReID drift.

### 7.2 Models

| Stage | Choice | Settings |
|---|---|---|
| Detector | **YOLO11s**, person-only (`nc=1`), COCO+CrowdHuman+arena fine-tune | 640 FP16 TRT; conf 0.35, IoU 0.55, `max_det=30`, `classes=[0]`; second 960 engine for search |
| Pose (optional) | **YOLO11s-pose** | 640 FP16; wave = wrist above shoulder with oscillation over 5 frames |
| Tracker | **BoT-SORT** (`botsort.yaml`) | `with_reid: False`, `gmc_method: sparseOptFlow`, high 0.5, low 0.1, new 0.6, match 0.8, buffer 45 |
| ReID | **OSNet-AIN x1.0**, MSMT17 weights, torchreid → ONNX → TRT FP16 | 256×128, 512-d L2; every 3rd frame or new/lost tracks; batch ≤8 |
| Face | **InsightFace buffalo_l** (SCRFD-10GF + R50 ArcFace) | 640 det, 5 Hz, min face 80 px; 512-d; cosine 0.45 |
| Fallback | Wave/pose + operator prompt | Ask to wave after ~10 s lost |

Why not the alternatives: ByteTrack is a fine fallback but has no camera-motion compensation, and your camera is on a moving robot. DeepSORT/StrongSORT add complexity without beating BoT-SORT in this regime. CLIP-ReID is a data-centre model. OSNet-AIN is the best accuracy-per-watt in the torchreid zoo and exports cleanly.

### 7.3 Thresholds that matter

| Parameter | Start value | Tune by |
|---|---|---|
| Person detection confidence | 0.35 | Raise if false tracks on posters; lower if distant people missed |
| NMS IoU | 0.55 | Lower (0.5) in dense crowds |
| Track high / low / new | 0.5 / 0.1 / 0.6 | Raise `new` to reduce ID churn; lower `low` for occlusion recovery |
| Track buffer | 45 frames | 1.5–3 s of occlusion tolerance at 15–30 FPS |
| ReID accept / reject | 0.65 / 0.45 | Calibrate on 100 same/different pairs from your camera |
| ReID confirmation | 3 of 5 frames | Never single-frame |
| Face cosine | 0.45 | 0.5 if false accepts; 0.4 if your team's faces are rejected |
| Target lost → search | 2 s | Stop and look; do not keep walking |
| Lost → ask to wave | 10 s | Then re-enroll at 30 s |

### 7.4 Enrollment UX (concrete)

1. Operator presses **"Follow me"** on the tablet/PC GUI.
2. Robot says: *"Please stand about 2 metres away and turn slowly."*
3. Live view shows boxes; operator taps theirs if ambiguous (click-to-enroll).
4. 6-second capture; progress ring; quality gates reject blur/truncation; stores **5 body + 3 face** embeddings.
5. Confirmation card: thumbnail, "Body: 5 views · Face: 3 views", **Re-capture** / **Start**.
6. Following starts only after 1.5 s of stable track; robot keeps the person centred with head/gaze.
7. On loss: stop, scan ±30°, ReID search; after 10 s ask for a wave; after 30 s abort and offer re-enrollment.

### 7.5 Dev → deploy checklist

- [ ] Phone stream stable for 30 min at 720p30; measure glass-to-glass latency with a stopwatch/phone camera.
- [ ] YOLO11s engine built on the Orin; `trtexec --loadEngine` latency recorded.
- [ ] Tracker tuned on 5 recorded arena-like clips, including two people in similar clothes.
- [ ] ReID threshold calibrated on your own same/different pairs, not a blog number.
- [ ] Gallery survives a person leaving for 30 s and re-entering from another direction.
- [ ] Memory <5.5 GB with all models resident; no swap.
- [ ] Fallback wave works; abort/re-enroll works.
- [ ] Consent screen and "delete gallery" button exist.

---

## 8. Pitfalls (and what to do)

| Pitfall | Why it bites | Mitigation |
|---|---|---|
| **Lighting / auto-exposure** | Embeddings shift when the camera hunts; faces blow out near windows | Lock AE/AWB; augment brightness/contrast; re-enroll under arena light; use HSV as auxiliary |
| **Clothing similarity** | RoboCup teams wear identical shirts; body ReID collapses | Face when frontal; multi-view gallery; height/pose/spatial gating; never rely on colour alone |
| **Crowd density** | Detector NMS merges overlapping people; ReID cost scales with N | CrowdHuman fine-tune; imgsz 960 for search; NMS IoU 0.5; embed only target/new tracks |
| **Camera motion** | Robot rotation/translation breaks IoU association and blurs crops | BoT-SORT GMC (`sparseOptFlow`); IMU/odom gating; slow the base during re-acquisition |
| **ID switch** | Two similar people cross; tracker confidently swaps | Conservative re-ID (3/5 frames), spatial gate, face confirm; if uncertain, stop and ask |
| **ReID false positives** | A stranger scores 0.6 once and steals the target | Dual threshold + temporal voting + gallery margin; face override; "tournament" disambiguation |
| **Latency** | MJPEG 100–300 ms; by the time you react, the person moved | Predict with Kalman/EMA; follow at 0.5–1.0 m/s; 1.5–2 m standoff; never tight-loop on vision |
| **False person detections** | Posters, mirrors, TVs, mannequins | Negative-image training; require track age >15 frames and plausible aspect ratio/height |
| **Thermal throttling** | Orin NX in a closed chassis drops clocks | Max power mode, heatsink/fan, monitor `jtop`, benchmark after 10 min |
| **Over-enrollment** | One blurry crop becomes the gallery | Quality gates; 5 views; EMA update only on confident matches |

---

## References

1. Memmesheimer et al., *RoboCup@Home 2024 OPL Winner NimbRo*, arXiv:2412.14989. https://arxiv.org/abs/2412.14989
2. Memmesheimer et al., *Adaptive Domestic Service Robotics through Foundation Models* (NimbRo 2026), https://ais.uni-bonn.de/papers/GRC_2026_Memmesheimer_NimbRo_Home.pdf
3. NimbRo@Home 2024 TDP, https://athome.robocup.org/wp-content/uploads/OPL-tdp_nimbro_robocup_athome_opl_2024.pdf
4. UT Austin Villa@Home 2025 TDP, https://www.cs.utexas.edu/~AustinVilla/athome/UT_Austin_Villa_Home_2025_Team_Description_Paper.pdf
5. SocRob@Home 2024 TDP, https://athome.robocup.org/wp-content/uploads/OPL-SocRob@Home-TDP-RoboCup2024.pdf
6. ToBI 2024 TDP, https://athome.robocup.org/wp-content/uploads/OPL-tobi_TDP_athome_opl_2024.pdf
7. Hibikino-Musashi@Home 2025 TDP, arXiv:2511.20180, https://arxiv.org/abs/2511.20180
8. Tidyboy-OPL 2024 TDP, https://athome.robocup.org/wp-content/uploads/OPL-Tidyboy-OPL-TDP.pdf
9. Tommoro Robotics, *Tidyboy wins RoboCup@Home 2026*, https://tommoro.ai/en/news/ (league merger note)
10. SinfonIA Uniandes, RoboCup@Home SSPL 2024 winner, https://link.springer.com/chapter/10.1007/978-3-031-85859-8_46
11. RoBorregos `home-vision`, https://github.com/RoBorregos/home-vision
12. Evans et al., *Towards Inclusive Robot Competitions*, HRI-WS 2025, https://www.martimbrandao.com/papers/Evans2025-hriws.pdf
13. RoboCup@Home Rulebook (master), https://robocupathome.github.io/RuleBook/
14. Ultralytics YOLO11, https://docs.ultralytics.com/models/yolo11/
15. Ultralytics YOLOv8 vs YOLO11, https://docs.ultralytics.com/compare/yolov8-vs-yolo11/
16. Shao et al., *CrowdHuman*, arXiv:1805.00123, https://crowdhuman.org
17. Ultralytics TensorRT export, https://docs.ultralytics.com/integrations/tensorrt/
18. Ultralytics Jetson/DeepStream benchmarks, https://docs.ultralytics.com/guides/deepstream-nvidia-jetson/
19. Zhang et al., *ByteTrack*, arXiv:2110.06864, https://arxiv.org/abs/2110.06864
20. Aharon et al., *BoT-SORT*, arXiv:2206.14651, https://arxiv.org/abs/2206.14651
21. Ultralytics tracking docs (trackers, thresholds, ReID), https://docs.ultralytics.com/modes/track/
22. He et al., *FastReID*, arXiv:2006.02631, https://arxiv.org/abs/2006.02631
23. Li et al., *CLIP-ReID*, arXiv:2211.13977, https://arxiv.org/abs/2211.13977
24. AICU, *OSNet Person ReID: variants, ONNX, latency*, https://blog.aicu.life/posts/osnet-reid-python-onnx-cpu-benchmark
25. InsightFace Model Zoo (buffalo_l, accuracy table, licence), https://github.com/deepinsight/insightface/tree/master/model_zoo
26. InsightFace edge inference benchmark, https://github.com/deepinsight/insightface/tree/master/examples/edge_inference
27. RoboCup privacy policy, https://2027.robocup.org/legal/privacy-policy
28. GDPR, https://gdpr-info.eu/
29. NVIDIA Jetson Orin NX datasheet, https://developer.nvidia.com/downloads/jetson-orin-nx-module-series-data-sheet
30. Aljami et al., *Benchmarking YOLOv8 on Jetson Orin NX*, https://www.mdpi.com/2073-431x/15/2/74
31. `jetson-containers`, https://github.com/dusty-nv/jetson-containers
32. MJPEG vs RTSP latency/bandwidth, https://printertools.app/blog/guides/choosing-mjpeg-rtsp-rtsps-webrtc-3d-printer-camera
33. Robot teleoperation latency guide (MJPEG 100–300 ms), https://www.roboticscenter.ai/blog/teleoperation-internet-delay-handling

*All FPS/memory figures for the 8 GB module are engineering estimates derived from published 16 GB benchmarks and should be re-measured on the target with `trtexec` and `jtop`.*
