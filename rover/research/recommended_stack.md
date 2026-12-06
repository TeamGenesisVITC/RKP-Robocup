# Recommended stack: person following in crowds, scalable to manipulation

**Target:** Jetson Orin NX 16 GB, ~25% of the compute budget for the follow stack,
the rest reserved for manipulation/grasping. World-class, deterministic tracking,
anti-occlusion, full LiDAR use, and a perception layer reusable by other tasks.

---

## 0. Short answer

Do **not** build a bigger "person follower". Build a **world model**:

```
sensors -> calibrated 2D/3D detections -> deterministic multi-object tracker
        -> identity manager (target) -> task apps (follow, grasp, ...)
```

The follow app becomes one consumer of a generic perception stream. That is what
makes it scalable to manipulation, and it is how NimbRo / UT Austin Villa /
SocRob structure their stacks: modular, multi-modal, identity separate from
tracking.

**Keep:** YOLO family, OSNet family, click-to-enrol UX, the ACQUIRED/LOST state
machine idea, full-body crops, BGR->RGB, bounded frame slot.
**Replace:** ByteTrack -> BoT-SORT; OSNet x0.25 -> OSNet-AIN x1.0; one-frame
enrolment -> 5-view gallery; HSV-dominant scoring -> calibrated fusion;
single-process prototype -> ROS 2 components; phone camera -> global-shutter /
depth camera on the robot.
**Add:** LiDAR-camera calibration, LiDAR leg/cluster tracking, 3D world-frame
tracking, face + pose, TensorRT, an evaluation harness.

---

## 1. Reference architecture (ROS 2)

```
src/
  perception/
    camera_driver        # global shutter / phone dev source
    l2_driver            # PointCloud2, IMU, timestamps, TF
    detector_yolo        # YOLO11s TRT, person + objects, optional pose
    lidar_cluster        # ground removal, clusters, leg tracks, costmap
    depth_source         # RealSense/Orbbec (for grasping)
    reid_osnet           # batched embedding service (body)
    face_insightface     # 5 Hz service
    tracker_mot          # plugin: botsort | bytetrack | ocsort | tracktrack
    world_model          # fusion, 3D tracks in odom, target state
  calibration/           # intrinsics, LiDAR-camera, TF
  apps/
    person_follow        # consumes target state -> cmd_vel / Nav2
    grasp_server         # consumes Detection3DArray -> grasp poses
  config/                # dev.yaml, robot.yaml (no hardcoded topics)
```

Interfaces:
- `vision_msgs/Detection2DArray`, `Detection3DArray`.
- Custom `track_msgs/TrackArray`: id, 2D box, 3D pose, velocity, covariance,
  appearance confidence, modalities, state (TRACKED/OCCLUDED/LOST).
- `tf2` for every frame; `robot_localization` fuses wheel odom + L2 IMU.

The **tracker knows nothing about people**. It tracks generic detections by
motion + appearance. The **target manager** (an app) knows about "the person I
must follow". Manipulation uses the same detections/tracks for objects.

Everything is YAML: topics, rates, model paths, tracker type, thresholds,
extrinsics. No magic constants in code. Plugins via `pluginlib`.

---

## 2. Deterministic tracking (no model/agent in the decision loop)

Learned models are used **only** to produce detections and embeddings. The
association and identity decisions are classical:

- **Kalman filter** per track (constant velocity, 3D in `odom`).
- **Hungarian assignment** with a cost = Mahalanobis distance + appearance
  cosine, gated by a chi-square / distance threshold.
- **Two-stage association** (high confidence then low) - ByteTrack's idea,
  kept inside BoT-SORT.
- **Motion compensation** from TF/IMU instead of image-space GMC on a moving
  robot.
- **Track buffer** 1.5-3 s, NSA Kalman (noise scaled by detection confidence),
  observation-centric re-update for abrupt motion/occlusion.

Recommended: **BoT-SORT** (with ReID association, no learned policy) as the
default; evaluate **Deep OC-SORT** for abrupt motion and **TrackTrack** as a
measured experiment. Do not use an RL/LLM agent to decide associations.

## 3. Anti-occlusion design

Occlusion is not solved by one model; it is solved by keeping the target alive
in more than one modality:

1. **3D world-frame track** from LiDAR/depth. The person has a metric position
   and velocity even when the camera box is gone.
2. **LiDAR leg/cluster tracking** as an independent sensor. Legs remain visible
   under table-height occlusions and when the person turns away; the camera can
   be fully occluded.
3. **Fusion**: associate camera tracks and LiDAR clusters by 3D position and
   time (Hungarian, gated). Either modality can keep the track alive.
4. **Gallery + temporal voting**: 5 body views + 3 face embeddings; accept only
   with margin over the runner-up for N frames.
5. **Explicit states**: TRACKED -> OCCLUDED (predicted, no appearance update) ->
   REACQUIRING (3D gate + ReID) -> TRACKED; after ~10 s ask the operator to wave
   (pose), after ~30 s abort/re-enrol.
6. **Depth disambiguation**: two people overlapping in the image are separate in
   3D; depth/LiDAR decides who is who at a crossing.

## 4. Using the L2 to its full extent

- Mount it **dome-up** for 360 x 90 coverage. The current sideways mount is a
  half-space sensor and caps everything below.
- Ground segmentation -> obstacle/free-space costmap for Nav2.
- Euclidean clustering + leg detection -> a people channel independent of the
  camera.
- 3D target bearing/distance for the follow controller (metric setpoint, not
  pixel area).
- IMU for attitude, deskew, and motion compensation.
- Collision-aware arm planning (Octomap) for manipulation; table/object
  segmentation for grasping candidates.
- The L2 is a geometry sensor: for grasping, add a **depth camera** (RealSense
  D435i / Orbbec Gemini 2). The phone camera is a dev tool, not a robot sensor.

## 5. Identity layer (the part that must be world-class)

- **OSNet-AIN x1.0** (MSMT17), 256x128, batched (<=8), TensorRT: 70.1 R1 vs 59.9
  for x0.25, ~2-3 ms - the x0.25 saving is noise.
- **Gallery**: 5 s enrolment burst with quality gates (box height, blur,
  keypoints, border truncation); 5 body + 3 face vectors; max-over-gallery;
  gated EMA.
- **Face**: InsightFace `buffalo_s`/`buffalo_l`, det_size 640, faces >= 80 px,
  5 Hz, override at cosine 0.45 (licence: research only).
- **Calibrated fusion**: per-modality scores -> logistic P(same), with
  accept/reject/**ambiguous** bands. One scalar threshold is not enough.
- **Evaluation**: IDF1/ID switches, Re-ID rank-1, time-to-reacquire, false-lock
  rate, FPS, latency; 3 scenarios x 5 runs (2-person crossing, 3-person crowd,
  exit/re-enter). Record and replay. Tune on the set, not on screenshots.

## 6. Compute budget (Orin NX 16 GB, 25% cap)

| Item | Rate | Cost | GPU/CPU duty |
|---|---|---|---|
| YOLO11s 640 FP16 TRT | 20 Hz | 8-9 ms | ~17% GPU |
| OSNet-AIN x1.0 batched | 5 Hz | ~3 ms | ~1.5% |
| InsightFace buffalo_s | 5 Hz | ~10 ms | ~5% |
| LiDAR ground+cluster+legs | 10 Hz | ~5-8 ms | ~5-8% of one CPU core |
| BoT-SORT + world model | 30 Hz | ~2-4 ms | <5% CPU |
| **Total** | | | **~23-25% GPU, <15% CPU** |

Memory: ROS 2 + drivers ~1.2 GB, YOLO engine ~30 MB, OSNet ~10 MB, face ~350 MB,
buffers ~0.5 GB -> ~2.2-2.8 GB, leaving >3 GB for manipulation. Cap the pipeline
at 30 FPS; use `nvpmodel -m 0`, `jtop`, TensorRT engines built on the device.

## 7. What we keep / replace from today

| Today | Decision |
|---|---|
| YOLO11n + ByteTrack | **Keep YOLO, replace ByteTrack with BoT-SORT** |
| OSNet x0.25, MSMT17 | **Replace with OSNet-AIN x1.0** |
| Single-frame enrol | **Replace with 5-view gallery + quality gates** |
| HSV 15% fusion | **Replace with calibrated P(same) (HSV only a tie-breaker)** |
| Frozen signature | Keep (no drift) |
| Margin + temporal voting | Keep and extend to 3-of-5 + ambiguous |
| BGR->RGB, full-body crop | Keep |
| Monolithic process | **Split into ROS 2 components for the robot; keep prototype for dev** |
| Phone camera | **Dev only; robot gets global-shutter/depth camera** |
| L2 halfway | **Mount dome-up, calibrate, fuse** |

## 8. Phased plan

**Phase 0 (2 days) - measure.** Build the 3-scenario test set and metrics. You
will likely confirm the current operating point is non-separable, which
re-ranks everything below.

**Phase 1 (1 week) - free wins.** Full-res ReID crops (not 640-wide), BoT-SORT,
batched embeddings, OSNet on by default, multi-sample enrolment, 3D/bearing
gate in the switch guard, stop-and-look on ambiguous. Expect +10-20 points.

**Phase 2 (1-2 weeks) - LiDAR fusion.** Dome-up, calibrate camera<->LiDAR,
ground/cluster/leg tracking, world-frame tracking in `odom`, OCCLUDED state.
This is the anti-occlusion step that cameras alone cannot give.

**Phase 3 (1 week) - identity.** OSNet-AIN x1.0 + gallery + face + pose/wave +
calibrated decision layer.

**Phase 4 (1-2 weeks) - production.** TensorRT, ROS 2 packaging, Nav2 costmap
from the L2, 25% budget verification, manipulation hooks (Detection3DArray,
Octomap, grasp server).

**Phase 5 - domain.** Fine-tune YOLO11s on arena footage; add the depth camera
for grasping.

## 9. Risks

- L2 sideways = half-space; fix the mount first.
- Face models are non-commercial; check the licence.
- OSNet-AIN x1.0 weights need to be fetched and exported; verify on device.
- Calibration drift on a vibrating mast; re-calibrate with a target.
- Don't tune thresholds on one recording; use the evaluation set.
