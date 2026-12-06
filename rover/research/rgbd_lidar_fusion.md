# RGB-D + 3D LiDAR Fusion for Person Detection, Tracking, Re-ID and Following

**Target platform:** Jetson Orin NX 16 GB · Intel RealSense D435-class RGB-D · Unitree 4D LiDAR L2 (360° × 90°/96° dome) · ROS 2 · Nav2

**Scope:** a concrete integration architecture for a RoboCup@Home-style person follower, with the evidence behind each decision. This report does not change code. It is written to be actionable by the team that already has `person_follow/` (YOLO11n + ByteTrack + HSV/OSNet/InsightFace prototype) and `L2_live_viewer/` (raw L2 UDP viewer). Internal files are referenced as `[R1]`, `[R2]`, `[R3]`.

**One-sentence answer:** use the D435 for identity and near-field metric geometry (0.3–3 m), the L2 for 360° body/obstacle geometry and far-field tracking (3–15 m), and fuse **tracks in `odom`** rather than trying to fuse raw pixels and points. The camera gives “who”, the LiDAR gives “where and how far”, and a deterministic multi-object tracker plus a separate identity manager gives “which one to follow”.

---

## 0. Executive summary

1. **Do not build a bigger follower. Build a small world model.** Sensors → calibrated 2D/3D detections → deterministic multi-object tracker in `odom` → identity/target manager → follow app. This is the structure used by NimbRo, UT Austin Villa and SocRob in public descriptions [1][2][4][5][7].
2. **Camera and LiDAR roles are complementary, not redundant.** D435 depth is accurate to about 2% at 2 m and useful to ~3–5 m [17]; L2 has 2 cm ranging accuracy and 10–15 m usable range at 10% reflectivity, which is roughly clothing [13][14]. Do not expect the D435 to give reliable person depth at 8 m, and do not expect a single L2 scan to classify a person at 10 m.
3. **Fuse at track level, with measurement-level depth association.** Lift each camera person box to a 3D point using a robust depth statistic, track it in `odom`; independently cluster/track L2 returns in `odom`; associate the two track sets with a 3D Mahalanobis gate plus appearance. This is late/track-to-track fusion, but with depth used inside the camera track. It is far more robust than projecting the whole cloud into the image and far cheaper than a learned BEV fusion network.
4. **Recommended stack:** D435 color 640×480 @ 30 Hz + aligned depth 640×480 @ 30 Hz; YOLO11s or YOLO26s TensorRT FP16 @ 640; BoT-SORT (or Deep OC-SORT as an experiment); OSNet-AIN x1.0 at 5 Hz; optional InsightFace at 5 Hz; L2 at its native 5.55 Hz with per-point deskew using the L2 IMU; 3D ground removal + Euclidean clustering + body tracking (leg tracking only if the L2 is mounted low or in negative-angle mode); Nav2 costmap from a filtered L2 cloud plus a mid-height 360° `/scan`; Nav2 Collision Monitor as a soft safety layer.
5. **Compute:** YOLO11s FP16 is 7.91 ms/image on Orin NX 16 GB in the Ultralytics/DeepStream benchmark (inference only, 126 FPS equivalent) [46]. A 30 FPS camera pipeline, 5.5 Hz LiDAR pipeline, 5 Hz ReID/face and Nav2 fit in roughly 35–50% GPU, 35–55% CPU and 4.5–6 GB RAM, leaving headroom for manipulation and a small VLM if scheduled off the follow loop.
6. **Calibration is the project.** A targetless LiDAR-camera calibration with `direct_visual_lidar_calibration` is the best fit for a non-repetitive L2 and a D435, but it only works if the mount is rigid and the camera intrinsics are correct [23][24][25]. Budget 30 minutes for the procedure in §5.4, and re-run it after any transport or impact.

---

## 1. Sensor-fusion architecture

### 1.1 TF tree and frame conventions

ROS uses **x forward, y left, z up** for body frames and **z forward, x right, y down** for camera `_optical` frames [37]. `odom` is continuous but drifts; `map` is globally consistent but may jump [38]. Use `odom` for following and `map` for long-term identity and room-level reasoning.

```
map
 └─(AMCL / SLAM Toolbox)─> odom
     └─(robot_localization: wheel odom + L2 IMU)─> base_link
         ├─(static, CAD/measurement)─> unilidar_lidar
         │    ├─(static, L2 driver intrinsic)─> unilidar_imu
         │    └─(static, hand-eye calibration)─> camera_link
         │         ├─(static, RealSense driver)─> camera_color_frame
         │         │    └─(static)─> camera_color_optical_frame
         │         └─(static, RealSense driver)─> camera_depth_frame
         │              └─(static)─> camera_depth_optical_frame
```

Rules that prevent most integration bugs:

- **Publish `base_link → unilidar_lidar` from CAD or a tape measure; publish `unilidar_lidar → camera_link` from calibration.** Do not hand-edit the camera optical frames; the RealSense driver already publishes them [60].
- **Calibration output direction matters.** `direct_visual_lidar_calibration` returns `T_lidar_camera`, which maps a point in the camera frame to the LiDAR frame: `p_lidar = T_lidar_camera * p_camera` [24]. If you calibrate against `camera_color_optical_frame`, convert to `camera_link` before publishing `unilidar_lidar → camera_link`; otherwise you will add a second parent to the optical frame and break TF.
- **Look up TF at the message timestamp, not “latest”.** Use `tf2_ros::MessageFilter` or `lookupTransform(target, source, msg.header.stamp)`. A 30 Hz image and a 5.5 Hz scan are 180 ms apart at worst; using the latest transform injects robot-motion error directly into the 3D position.
- **Use `robot_localization` with wheel odometry + L2 IMU** to publish `odom → base_link`, and AMCL/SLAM Toolbox for `map → odom` [39]. The L2 IMU is 1 kHz sampling / 500 Hz reporting [13], which is enough for deskew and short-term attitude, but not a substitute for wheel odometry.

### 1.2 Extrinsic camera–LiDAR calibration: tools and recommendation

| Tool | What it estimates | Inputs | Strengths | Limitations | Role in this project |
|---|---|---|---|---|---|
| **OpenCV** (`calibrateCamera`, `solvePnP`) | Camera intrinsics; extrinsic from 2D–3D correspondences | Checkerboard/ArUco images, manually picked LiDAR points | Universal, no extra framework; easy to script | Manual 3D point picking is slow and biased; planar-target degeneracy; no LiDAR intensity handling | Intrinsics check; fallback extrinsic with a known target [29][63] |
| **Kalibr** | Camera intrinsics, multi-camera extrinsics, camera–IMU spatial **and temporal** calibration | ROS bag, calibration target, IMU | Excellent time-offset estimation; continuous-time batch estimation; mature | Does not calibrate LiDAR–camera directly; target-based; ROS 1-era tooling | Camera–IMU/time-offset calibration if using D435i or L2 IMU; not the LiDAR extrinsic [26] |
| **direct_visual_lidar_calibration** | Targetless LiDAR–camera extrinsic | One or more image + point-cloud pairs, camera intrinsics | Handles non-repetitive scan LiDARs (L2), pinhole/fisheye/omnidirectional; automatic initial guess; NID direct registration; single-shot possible | Needs textured/structured scene and LiDAR intensity; SuperGlue path is non-commercial; must be rigid | **Primary method** for L2 ↔ D435 [23][24][25] |
| **Autoware / TIER IV CalibrationTools** | Interactive or tag-based camera–LiDAR extrinsic; ground-plane calibration | ROS 2 bag, point cloud, image, camera_info, ArUco/board | ROS 2 native; interactive point picking; tag-based PnP; good validation and initial guess; Docker available | More operator interaction; assumes automotive-style frames; overkill for one camera | **Fallback/validation** and initial guess if targetless fails [27][28] |

**Recommended calibration chain:**

1. **Intrinsics:** use the D435 factory intrinsics from `camera_info` if the reprojection error on a checkerboard is acceptable; otherwise run `camera_calibration` / OpenCV with a 9×6, 100 mm checkerboard at 640×480 and 1280×720. Store `fx, fy, cx, cy, k1..k3, p1..p2`.
2. **Rigid mount:** camera and L2 on the same aluminium bracket, threadlocker on all screws, cable strain relief. `direct_visual_lidar_calibration` explicitly requires the sensors to be rigidly fixed and the camera intrinsics to be calibrated beforehand [24].
3. **Targetless solve:** record 5–10 short bags (or one 60 s bag with multiple viewpoints) of a textured room: posters, shelf edges, door frames, furniture corners. Keep the robot still for the first 10–15 s so the non-repetitive L2 accumulates a dense cloud, then translate/rotate slowly. The tool supports non-repetitive scan LiDARs and uses normalized information distance (NID) for fine registration [23][25].
4. **Validate** by projecting the L2 cloud onto the color image at 2 m, 5 m and 10 m, and by comparing a person’s depth-lifted box centre with the LiDAR cluster centroid. Accept if the projection edge error is ≤2–3 px at 3–5 m and the person centroid disagreement is ≤15 cm at 3 m.
5. **Do not** use a targetless method on a blank wall. If the scene is texture-poor or the L2 intensity is weak, switch to the Autoware tag-based PnP or manual point picking [27][28].

### 1.3 Time synchronization: what actually works with a D435 and an L2

There are three clocks in this system: the D435 device clock, the L2 device clock, and the Orin’s Linux clock. The goal is that every `header.stamp` is in the same time base and close to the physical acquisition instant.

**D435 / RealSense:**

- The D400 series supports **Global Time**, enabled by default, which converts the device clock to the host clock by continuously measuring the offset [19][20]. In ROS 2, the RealSense wrapper publishes frames with `header.stamp` in the host/global time base; check `rs2_timestamp_domain` / the driver’s `global_time_enabled` parameter [19][60].
- Without metadata/kernel support, `get_timestamp()` falls back to `TIME_OF_ARRIVAL` (user-space arrival), which includes USB and scheduling jitter. With metadata, the driver can use `FRAME_TIMESTAMP` or the host-corrected global timestamp [19].
- D435 RGB is a rolling-shutter sensor and is not the same imager as the depth pair; RGB-to-depth hardware sync is limited on D435, and Intel notes that RGB cannot be hardware-synced on some D435/D455 configurations [20]. For person following, a 10–20 ms color/depth offset is tolerable, but measure it and do not assume zero.
- **Do not** run the camera through a USB 2 hub. The D400 datasheet gives explicit USB 2.0 simultaneous-stream limits: depth 640×480 @ 15 FPS + IR 640×480 @ 15 FPS + RGB 640×480 @ 30 FPS, or depth 848×480 + RGB 1280×720 @ 10 FPS [18]. USB 3.1 Gen 1 gives the full 30/60/90 FPS modes [18].

**Unitree L2:**

- The official ROS 2 driver exposes `use_system_timestamp`; set it to `true` so the cloud stamp is host time, not the L2’s free-running clock [15]. The driver also exposes `syncLidarTimeStamp` in the SDK/protocol for setting the LiDAR time base [15][16].
- The L2 scans a full revolution at **5.55 Hz** (180 ms period), with 64,000 effective points/s, 0.64° angular resolution, and a 1 kHz IMU [13]. A single `PointCloud2` therefore represents a 180 ms sweep, not an instant. Use per-point timestamps if available (the community `l2lidar_node` publishes them relative to the frame stamp) and deskew with the L2 IMU [16].
- The L2 is Ethernet UDP, default LiDAR IP `192.168.1.62`, host `192.168.1.2`, UDP 6101 → 6201 [R2]. Use a direct cable or an isolated switch; do not share the L2’s Ethernet with office DHCP.

**PTP / hardware sync reality:**

- IEEE 1588 PTP can give sub-microsecond synchronization in a properly designed network [30][31], and ROS 2 can rely on a synchronized system clock [31]. **But neither the D435 nor the L2 implements PTP.** PTP would only synchronize the Orin to another host or a grandmaster; it does not make the sensors PTP slaves.
- For a single Orin, use the host clock as the common time base, enable RealSense Global Time, set `use_system_timestamp: true` for the L2, and measure the residual offset. For a second computer (dev PC), PTP or chrony is useful for logging/replay, not for the safety loop.
- **Measure the offset, don’t guess it.** Record a person walking across the field of view, project the LiDAR cluster into the image at several times, and find the constant time shift that minimizes the reprojection error. A 10–30 ms residual is normal for this hardware; a 100 ms residual indicates a timestamp-domain bug.

**ROS 2 synchronization:**

- `message_filters::ApproximateTimeSynchronizer` matches messages by header stamp with a `slop`; it is appropriate for calibration bags and offline validation, not for the runtime loop [32]. Waiting for a 5.5 Hz scan before processing a 30 Hz image adds up to 180 ms of latency for no benefit.
- Runtime pattern: process each modality at its own rate; transform each measurement into `odom` at its own stamp; predict tracks to “now” with a constant-velocity Kalman filter; associate in `odom`. This is the same idea as tracking in the map frame used by UT Austin Villa [4][5].
- For calibration/validation, use `ApproximateTimeSynchronizer` with `queue_size=10`, `slop=0.05` s (50 ms), and inspect `getQueueStatus()`; if messages are dropped, the offset or the rate is wrong [32].

### 1.4 Typical rates and latencies

| Item | Rate | Period | Typical latency to consumer | Notes |
|---|---:|---:|---:|---|
| D435 color 640×480 | 30 Hz | 33 ms | 10–25 ms | Rolling shutter; USB3; global time [17][19] |
| D435 depth 640×480 | 30 Hz | 33 ms | 15–30 ms | Global shutter; ideal 0.3–3 m; <2% at 2 m [17] |
| D435 depth 848×480 | 30/60/90 Hz | 11–33 ms | 10–25 ms | USB3 only; USB2 drops to 6/10 Hz [18] |
| L2 full revolution | 5.55 Hz | 180 ms | 180–220 ms | 64k pts/s; per-point deskew needed [13] |
| L2 IMU | 500 Hz report | 2 ms | ~2–5 ms | 1 kHz sampling [13] |
| YOLO11s 640 FP16 TensorRT | 30 Hz cap | 33 ms | 8 ms inference + 5–10 ms pre/post | 7.91 ms/image on Orin NX 16 GB [46] |
| BoT-SORT / Deep OC-SORT | 30 Hz | 33 ms | 2–5 ms | CPU; GMC/ReID adds a few ms [41][42] |
| OSNet-AIN x1.0 256×128 | 5 Hz | 200 ms | ~3 ms GPU per batch | Batched ≤8; negligible [43][58] |
| InsightFace `buffalo_s` 640 | 5 Hz | 200 ms | 10–15 ms | Optional; research licence [57] |
| Nav2 costmap update | 10–20 Hz | 50–100 ms | 10–30 ms | 2D costmap; voxel layer heavier |
| Nav2 Collision Monitor | 20–50 Hz | 20–50 ms | 4–5 ms (360-point scan), 4–20 ms (24k-point cloud) | Bypasses planner [36] |
| Follow controller / `cmd_vel` | 20–50 Hz | 20–50 ms | 5–20 ms | Keep separate from perception |

**End-to-end:** camera → detection → 3D lift → tracker → controller is typically **80–150 ms**; LiDAR → cluster → association → controller is **200–260 ms** because of the 180 ms scan. The controller must use the predicted target state, not the last raw scan, and the safety layer must account for the L2 latency (at 0.5 m/s, the robot moves 9 cm during one scan; at 1.0 m/s, 18 cm).

**Practical note on the L2 rate:** the datasheet specifies 5.55 Hz for a full revolution, while the team's `L2_live_viewer` shows live updates at roughly 12 Hz [R2]. Confirm whether that is the full-scan rate or a packet/display refresh. If the unit is configured faster than 5.55 Hz, the latency budget improves but the points per revolution drop; re-measure the effective scan period with `ros2 topic hz /unilidar/cloud` and update the prediction/deskew constants accordingly.

---

## 2. Why depth, and how to use it

### 2.1 Metric distance and velocity

A monocular box gives bearing and apparent size, not metric distance. Person height varies by ±15%, so a height-based range estimate is easily off by 20–30% at 5 m. The D435 gives metric depth directly; the L2 gives metric range with 2 cm accuracy [13][17]. That changes the follow controller from “keep the box about this big” to “hold 1.8 m at 0.4 m/s”, which is the difference between a demo and a robust follower.

For each camera person box:

1. Take the torso region (roughly 20–60% of box height, inset 15% horizontally) to avoid background and hair.
2. Compute the **median** of valid depth pixels, not the mean and not the centre pixel. Reject the detection if fewer than ~30% of torso pixels are valid.
3. Back-project the median depth at the box centre (or at the torso centroid) with the camera intrinsics to a 3D point in `camera_color_optical_frame`.
4. Transform to `odom` at the image timestamp; initialize a constant-velocity Kalman track with covariance that grows quadratically with depth (a conservative σ_z ≈ 0.02·z² for the D435, i.e. ~8 cm at 2 m, plus a floor).
5. Use the track’s velocity, not frame-to-frame box differences, for the follow controller.

The D435’s depth error is <2% at 2 m and its ideal range is 0.3–3 m; beyond ~5 m the point density and accuracy degrade quickly [17]. The L2’s 2 cm accuracy and 10–15 m usable range on clothing make it the better far-field range sensor [13][14]. This is why the architecture uses **depth for near-field identity and LiDAR for far-field geometry**.

### 2.2 3D tracking in `odom` and `map`

Track in `odom` for control, because it is continuous and does not jump [38]. Maintain a second, slower `map`-frame estimate for long-term identity and room-level reasoning. UT Austin Villa’s public description is explicit: they adapt BoT-SORT to RGB-D and track people’s **2D positions in the map frame**, not image boxes [4][5]. That is the right long-term choice, but for a follower the controller should consume `odom` to avoid map jumps.

A practical track state:

```
id, class, modality_mask (camera/depth/lidar),
x, y, vx, vy, covariance (2D or 3D),
bbox2d, depth_valid_ratio, lidar_cluster_id,
appearance_gallery_id, state (TRACKED/OCCLUDED/LOST/REACQUIRING),
last_seen, quality
```

Publish this as a custom `TrackArray`, not as a sequence of `Detection2DArray`. The tracker should know nothing about “the person I must follow”; a separate target manager selects one track and owns the identity state machine.

### 2.3 Occlusion handling and overlapping people

Occlusion is not solved by one model; it is solved by keeping the target alive in more than one modality:

- **3D prediction through occlusion.** When the camera box disappears, the Kalman track continues in `odom` with growing covariance. Keep it for 1.5–3 s (ByteTrack-style track buffer; BoT-SORT uses the same two-stage association idea) [40][41].
- **Independent LiDAR track.** A person who is occluded from the camera may still be a visible cluster in the L2 cloud. Conversely, a person in a LiDAR blind spot may still be visible to the camera. Either modality can keep the track alive.
- **Explicit state.** `TRACKED → OCCLUDED` (predicted, no appearance update) → `REACQUIRING` (3D gate + ReID) → `TRACKED`. After ~10 s, ask the person to wave (pose keypoints); after ~30 s, abort/re-enrol. NimbRo’s public fallback is exactly this kind of operator-facing recovery [1][2].
- **Overlapping people.** Two boxes that overlap in the image are usually separable in 3D. Use the depth histogram inside each box; if there are two peaks, split the box. Use the LiDAR clusters to disambiguate left/right and front/back. SparseTrack’s depth-cascade matching is the cleanest published version of this idea: decompose a dense set into depth-ordered subsets and associate near-to-far [44]. You do not need the full SparseTrack code to use the principle.
- **Do not** rely on IoU alone at a crossing. A camera-only IoU tracker will swap IDs when two people in similar clothing cross; the appearance guard detects most swaps after a few frames, but the robot may already be following the wrong person. A 3D gate plus LiDAR cluster ID plus appearance is the fix.

### 2.4 Leg tracking with 2D and 3D LiDAR

The classic 2D approach detects leg pairs at knee height, classifies segments with geometric features (Arras-style AdaBoost/Random Forest), pairs legs, and tracks with a Kalman filter [55]. It is cheap on CPU and classic implementations run in real time on a single core [55]. It works well when the scanner is at 0.2–0.4 m, where it intersects the legs. Deep versions (DROW/DR-SPAAM) improve recall but need training data [55].

The trade-off between 2D and 3D LiDAR person detection is well studied: 3D gives volume, height robustness and a larger field of view, while 2D is cheaper, denser in the scan plane and easier to run on a small CPU [54]. The L2 is a **3D dome**, not a knee-high 2D scanner. With the L2 mounted dome-up at 1.1 m, the vertical FOV is the upper hemisphere: at 3 m it sees the torso and head, not the feet. At 10 m it sees the upper body. That is fine for body tracking, but **it is not a leg tracker in the near field**. Options:

1. **Mount the L2 lower (0.8–1.0 m) and enable negative-angle mode** (360° × 96°, extra 6° below horizontal) [13]. With a 1.0 m mount, the extra 6° reaches ~0.7 m at 3 m and ~0.5 m at 5 m; with a 1.1 m mount it reaches ~0.8 m and ~0.6 m. That is enough for knees/lower legs at 3–5 m. This is the best compromise for body + leg tracking without adding a sensor.
2. **Keep the L2 at 1.1 m and treat it as a torso/head cluster sensor.** Use 3D ground removal + Euclidean clustering + height/shape filtering; do not call it “leg detection”.
3. **Add a knee-high 2D LiDAR** if the rules/task require robust leg tracking in dense crowds. That is what NimbRo does: two Sick TiM571 scanners at base height for 2D mapping/localization and leg tracks, plus an Ouster OS0-128 for 3D perception [1][2].

For the L2 3D pipeline:

- Ground removal with Patchwork++ or RANSAC; Patchwork++ is fast, self-adaptive and handles sloped/reflective ground [45].
- Euclidean clustering in 3D, with a voxel grid (e.g. 5 cm) to control cost.
- Person candidate filter: cluster height 0.8–2.0 m, width/depth ≤1.2 m, at least N points; optionally a small classifier on geometric features.
- Track clusters in `odom` with a constant-velocity Kalman filter; associate by 3D distance and cluster size.
- At long range the L2 is sparse: 64k points/s over a 360° × 90° dome at 5.55 Hz is ~11.5k points per revolution; at 10 m the vertical spacing is tens of centimetres. Accumulate 2–3 scans with IMU/odom compensation before declaring a far-field person; do not trust a single scan at 12 m.
- Projecting the **top 30%** of a 3D person cluster onto a 2D plane, then using a 2D leg tracker, was shown to reduce tracking outliers by about half compared with projecting all points, and to handle height variation better [52]. This is a useful trick for a dome-mounted L2: use the top of the body for stable bearing, not the feet.

### 2.5 Fusion levels: early, late, track-to-track

| Level | What is fused | Pros | Cons | Use here |
|---|---|---|---|---|
| **Early / measurement fusion** | Raw detections or points projected into a common image/BEV grid | One tracker; tight coupling; can use all information | Very sensitive to calibration and time sync; different FoV/rates; expensive; double-counting | Not for the main loop; useful for offline validation |
| **Late / decision fusion** | Per-modality tracks or detections combined by a rule | Modular; robust to missing modality; easy to debug | Loses raw information; needs covariance/confidence; can double-count | Fallback / simple mode |
| **Track-to-track fusion** | Camera-depth track + LiDAR cluster track, associated in 3D | Handles 30 Hz vs 5.5 Hz; either modality can keep the target; naturally supports occlusion | Requires track covariance and association logic; correlated errors if both use the same motion model | **Recommended** |

The recommended hybrid is:

```
camera image ──YOLO──> 2D box ──depth median──> 3D point ──KF──> camera track (30 Hz)
                                                                  │
L2 cloud ──ground/cluster──> 3D cluster ──KF──> LiDAR track (5.5 Hz)
                                                                  │
                                          Hungarian association in odom
                                          cost = Mahalanobis(distance) + appearance + size
                                                                  │
                                                          fused track (30 Hz)
```

Association in `odom`:

- Predict both tracks to the same timestamp (camera frame time or “now”).
- Compute the 3D Mahalanobis distance; gate at χ² (e.g. 95% for 3D, ~7.8) plus a hard Euclidean cap (e.g. 1.0 m at 5 m, 1.5 m at 10 m).
- Add appearance cosine only when both tracks have a fresh embedding; do not let appearance override a large 3D gate.
- Fuse positions with a Kalman update or a simple information filter. If the two tracks share the same motion model and process noise, their errors are correlated; a naive fusion can be overconfident. Bar-Shalom’s track-to-track work shows that track association and fusion must account for dependent errors; covariance intersection or a conservative inflation is the practical fix [56].
- Keep modality provenance in the fused track (`camera`, `depth`, `lidar`). The target manager can then apply different rules when one modality drops.

Müller et al.’s multi-modal person perception framework is a good reference for the probabilistic view: laser range finders give exact position but many false detections; image detectors give fewer false positives but uncertain 3D position; model each detector’s characteristics and fuse probabilities rather than treating all detections as equally reliable [53]. That is the mindset to copy.

---

## 3. RGB-D person detection, tracking and re-identification stacks

### 3.1 Detectors (2024–2026)

| Model | Why it matters | Orin NX notes | Use |
|---|---|---|---|
| **YOLO11n / s** | Strong accuracy/latency; mature Ultralytics export/tracking | YOLO11s FP16 7.91 ms/image at 640 (inference only) [46] | **Default**: YOLO11s at 640, 30 Hz |
| **YOLO26n / s** | Native end-to-end NMS-free option; DFL removed; better small-object labeling; COCO 40.9–57.5 mAP with NMS, 40.1–56.9 NMS-free [47] | Same TensorRT/DeepStream path; measure on device; NMS-free reduces post-processing variance | **Upgrade path** after a YOLO11s baseline |
| **YOLOv12-pose** | Attention-centric; pose keypoints; used by UT Austin Villa 2026 [5] | Heavier than YOLO11s at the same scale; validate latency | Pose/wave, if keypoints are needed |
| **YOLO-pose / RTMPose / MediaPipe** | 17 keypoints for wave, pointing, “facing me” | Pose head adds cost; RTMPose is a strong lightweight alternative | Wave/recovery, 5–10 Hz |
| **RT-DETR / DETR variants** | Strong accuracy, no NMS | Usually heavier and less mature on Orin; not the first choice | Research comparison only |

Practical detector advice:

- Train/export with **one class (person)** if you fine-tune; it removes 79 irrelevant COCO classes and slightly reduces head cost.
- Fine-tune on COCO-person + CrowdHuman, then 1.5–3k arena frames; add negatives (posters, mirrors, mannequins, chairs with coats). The detector is the single biggest factor in tracking quality; a better detector beats a fancier tracker [55].
- Use **FP16 TensorRT**, not FP32. INT8 can be faster but needs a representative calibration set and often hurts small/distant people; do it only after the FP16 pipeline is stable [46].
- Build the engine **on the Orin** (or on an identical JetPack/TensorRT stack); engines are not portable across versions. Cache the `.engine` file.

### 3.2 Trackers

| Tracker | Appearance | Motion compensation | Occlusion strategy | Public benchmark | Verdict |
|---|---|---|---|---|---|
| **ByteTrack** | No | No | Two-stage association; low-score boxes rescue tracks | MOT17 80.3 MOTA / 77.3 IDF1 / 63.1 HOTA @ 30 FPS V100 [40] | Baseline; simple and fast; swaps on crossings |
| **BoT-SORT** | Optional ReID | Yes (GMC) | ByteTrack + Kalman + appearance | MOT17 80.6 / 79.5 / 64.6; BoT-SORT-ReID 80.5 / 80.2 / 65.0 [41] | **Default** on a moving robot |
| **OC-SORT** | No | Yes | Observation-centric re-update/recovery | Strong on abrupt motion | Good if no ReID budget |
| **Deep OC-SORT** | Yes (adaptive) | Yes | Adaptive appearance + CMC | MOT17 64.9 HOTA, MOT20 63.9, DanceTrack 61.3 [42] | **Experiment**; better in crowds, more knobs |
| **StrongSORT** | Yes + AFLink/GSI | No explicit CMC | NSA Kalman, EMA, offline linking | Strong offline MOT [64] | Offline/eval; not first for real-time |
| **TrackTrack** | Optional | Yes | Track-perspective multi-cue | Bundled in Ultralytics; newer, less field evidence | Evaluate against BoT-SORT |
| **SparseTrack** | No (depth cascade) | Yes | Depth-ordered association in crowds | SparseTrack MOT17 65.1 HOTA / 81.0 MOTA / 80.1 IDF1 [44] | Use the **idea** (depth cascade) inside your tracker; full code is Detectron2-heavy |

Ultralytics bundles ByteTrack, BoT-SORT, OC-SORT, Deep OC-SORT and TrackTrack behind YAML configs [48]. The exact default changes between releases; pin the version and the config you evaluated. For a moving robot, **BoT-SORT with global motion compensation** is the safest default; for dense crowds, evaluate Deep OC-SORT and a depth-cascade association.

The metric that matters for following is **IDF1/AssA**, not MOTA. A tracker that misses a few frames is fine; a tracker that swaps your operator with a teammate is a failed task. Tune on your own three scenarios (2-person crossing, 3-person crowd, exit/re-enter), not on MOT17 screenshots.

### 3.3 Re-identification, face and pose

| Cue | Model | Strength | Cost / caveat |
|---|---|---|---|
| **Body ReID** | OSNet-AIN x1.0 (MSMT17), 256×128 | Good cross-domain generalization; 2.2 M params, ~8.7 MB | ~3 ms GPU per batch on Orin; best default [43][58] |
| Body ReID (heavy) | FastReID R50 / CLIP-ReID | Higher same-domain accuracy | Heavier backbones; CLIP-ReID not real-time on Orin; use offline [61][62] |
| **Face** | InsightFace `buffalo_s` / `buffalo_l` (SCRFD + ArcFace) | Very discriminative when frontal | Non-commercial research licence; 80 px minimum face; 5 Hz [57] |
| **Pose/wave** | YOLO-pose / RTMPose / MediaPipe | Wave, pointing, “facing me”, fallback recovery | Adds a model; run at 5–10 Hz |
| **Colour** | Torso HSV histogram | Cheap tie-breaker; no model | Fails on same-coloured team shirts; never primary |

Identity architecture:

- **Gallery:** 5 body embeddings from a 5–6 s enrolment burst (front, 3/4, side, back), 3 face embeddings if visible. Normalize to float16; a person is ~5 KB, not a photo.
- **Quality gates:** box height ≥120 px, aspect ratio 0.25–0.6, Laplacian variance above blur threshold, both shoulders + one hip visible, detector confidence ≥0.6, not truncated at the border.
- **Decision:** per-modality cosine → calibrated P(same) → accept/reject/ambiguous bands. Require 3 of the last 5 frames above threshold, or a 5-frame mean above threshold + margin. Never accept a single frame.
- **States:** `SEARCHING → ENROLLING → TRACKING → OCCLUDED → REACQUIRING → TRACKING`; after ~10 s ask for a wave; after ~30 s abort/re-enrol. This is a deterministic state machine, not an LLM/RL policy.
- **Do not** run ReID on every person every frame. Run it on new/unconfirmed tracks and on the target when it is lost, batched up to 8 crops at 5 Hz. This is the single biggest compute saving.

### 3.4 What top RoboCup@Home teams actually deploy

| Team (public evidence) | Person detection | Tracking / fusion | Identity | Platform / compute |
|---|---|---|---|---|
| **NimbRo@Home** (Uni Bonn) — 1st OPL 2024, 2nd 2025, 3rd 2026 [1][2][3] | YOLOv8 pose + face; earlier OpenPifPaf; RetinaFace | **2D LiDAR leg tracks fused with camera person detections**; person descriptor attached to each detection | Face embeddings (VGG-Face/DeepFace) + descriptor; ask operator to wave if ReID fails | TIAGo++ omni, Ouster OS0-128 3D LiDAR + wide-FoV IDS camera calibrated for projection, 2× Sick TiM571 2D LiDAR, Orbbec Gemini 2 RGB-D, RTX A4500 off-board |
| **UT Austin Villa@Home** — HSR / Cobot MoMa [4][5][6] | YOLOv8-pose (2025), YOLOv12-pose (2026) | **BoT-SORT adapted to RGB-D; tracks 2D positions in the map frame**, not image boxes; active search + RRT* + behavior trees | ReID model on re-entry; on-demand candidate list in Receptionist | HSR / custom Cobot MoMa; off-board laptop |
| **SocRob@Home** — TIAGo / Lola [7][8] | General person detector + multi-person tracker; person-of-interest follower | Multi-sensor platform: **Unitree LiDAR**, RealSense, Azure Kinect, 2× Hokuyo; social navigation | Person-of-interest tracking; identity is task-level | TIAGo (Jetson Xavier NX), Lola Booster T1 (AGX Orin 64 GB, RealSense) |
| **Hibikino-Musashi@Home** — HSR [9][10] | YOLOv8 + GroundingDINO + NanoSAM (2025); YOLO + MMDetection/MMPose/MMAction2 (2024) | **StrongSORT** in 2024; TensorRT quantisation; MediaPipe + echo-state-network wave detection | Attribute recognition (CSRA); task-level identity | HSR; RTX 3080 Ti laptop in 2024; TensorRT on edge |
| **Tidyboy-OPL** — Anubis [11][12] | On-device VLM / RDMM pipeline; 4-bit VLM for attributes and gestures | Public 2025 description emphasises RDMM + VLM, not a published body-ReID follower | VLM/task-level identity | Custom Anubis, on-device AI; 1st OPL 2025 |

Three observations:

1. **Nobody wins with the biggest ReID model.** NimbRo fuses 2D LiDAR legs with camera detections; UT Austin tracks in the map frame; HMA uses StrongSORT + attributes. The common pattern is **multiple cheap cues + explicit recovery**, not one foundation model.
2. **3D LiDAR person tracking is still mostly classical.** NimbRo uses 2D leg tracks; SocRob uses a Unitree LiDAR but public material does not describe a deep 3D MOT; UT Austin uses RGB-D. Our D435 + L2 design is more sensor-rich than most; the differentiator will be calibration and fusion discipline, not the model.
3. **The 2024–2026 trend is pose + face + body embeddings, not end-to-end MOT.** UT Austin moved from YOLOv8-pose to YOLOv12-pose; NimbRo combines YOLOv8 pose and face; HMA uses MMPose/MMAction2. End-to-end trackers (MOTR/MOTIP) are not deployed on Orin-class compute in these systems.

### 3.5 What is SOTA vs what is deployable

**SOTA on benchmarks (2024–2026):**

- Detectors: YOLO26 (NMS-free, DFL-free, strong small-object performance) [47]; YOLO11 remains a strong, mature baseline [46]; YOLOv12 is an attention-centric alternative used by UT Austin Villa [5].
- Trackers: BoT-SORT-ReID and Deep OC-SORT are strong general-purpose trackers [41][42]; SparseTrack is a strong crowd-occlusion specialist [44]; StrongSORT remains strong offline [64].
- ReID: OSNet-AIN is the best small cross-domain model; FastReID/CLIP-ReID are stronger but heavier [43][58]; face recognition with ArcFace-class models is effectively solved for frontal faces [57].
- 3D perception: learned 3D detectors (CenterPoint, BEVFusion) are SOTA on autonomous-driving benchmarks, but they are trained for cars/pedestrians at long range and are heavy for Orin NX. Classical ground removal + clustering + tracking is still the pragmatic choice for a home robot.

**Deployable on Orin NX today:**

- YOLO11s/YOLO26s FP16 TensorRT at 30 Hz; BoT-SORT/Deep OC-SORT at 30 Hz; OSNet-AIN at 5 Hz; InsightFace `buffalo_s` at 5 Hz; L2 ground/cluster/track at 5.5 Hz; Nav2 at 10–20 Hz.
- Not deployable in the follow loop: CLIP-ReID at 30 Hz, SAM2-based tracking, full BEVFusion, large VLMs at >5 Hz. Use them offline or off the critical path.

---

## 4. ROS 2 component architecture

### 4.1 Node graph and containers

```
┌──────────────────────────── perception_container (C++, intra-process) ────────────────────────────┐
│ realsense2_camera ──> depth_align ──> yolo_trt ──> depth_lifter ──> mot_tracker ──> fusion ──> target │
│        │                                   │                              ▲                         │
│        └─────────────── camera_info ───────┘                              │                         │
│ unilidar_driver ──> lidar_preprocess ──> lidar_cluster ──> lidar_tracker ─┘                         │
│        │                    │                                                                       │
│        └──> imu_filter       └──> pointcloud_to_laserscan ──> /scan                                 │
└─────────────────────────────────────────────────────────────────────────────────────────────────────┘
┌──────────── identity_container ────────────┐   ┌──────────── nav2_container ────────────────────────┐
│ reid_osnet (5 Hz)                          │   │ planner_server / controller_server / bt_navigator   │
│ face_insightface (5 Hz, optional)          │   │ local_costmap / global_costmap                     │
│ pose_wave (5–10 Hz)                        │   │ collision_monitor (cmd_vel safety)                 │
└────────────────────────────────────────────┘   └────────────────────────────────────────────────────┘
┌──────────── safety_container ──────────────┐   ┌──────────── tools / dev ───────────────────────────┐
│ watchdog / cmd_vel_mux / E-stop bridge     │   │ rosbag2, RViz2, Foxglove, calibration, replay       │
└────────────────────────────────────────────┘   └────────────────────────────────────────────────────┘
```

Why this layout:

- **Composable nodes + intra-process communication** avoid serializing images and point clouds between nodes in the same process. Publish with `std::unique_ptr` and subscribe with `const std::shared_ptr<const T>&` or `const T&` to get zero-copy; enable `use_intra_process_comms=true` [33][34].
- **Keep safety separate.** The Collision Monitor and `cmd_vel` mux should not share a process with a Python ReID node or a VLM. A crash in perception must not disable the stop path. The Collision Monitor is designed to sit below Nav2 as an independent filter on `cmd_vel` [36].
- **Keep the identity models out of the 30 Hz loop.** OSNet/face/pose run at 5–10 Hz in their own container; the tracker consumes cached embeddings.
- **NITROS is optional.** If you use Isaac ROS nodes for image/point-cloud preprocessing, NITROS can eliminate CPU↔GPU copies, but only when the accelerated nodes are in the same process and negotiate a compatible type [51]. A custom TensorRT YOLO node that publishes `Detection2DArray` does not need NITROS.

### 4.2 Topics, messages and QoS

| Topic | Type | Rate | QoS / notes |
|---|---|---:|---|
| `/camera/color/image_raw` | `sensor_msgs/Image` | 30 Hz | Sensor data, best effort, depth 1–2 |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` (16UC1) | 30 Hz | Sensor data, best effort, depth 1–2; align in driver |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | 30 Hz | Reliable, depth 5; intrinsics |
| `/unilidar/cloud` | `sensor_msgs/PointCloud2` | 5.55 Hz | Sensor data, best effort, depth 1; per-point time if available |
| `/unilidar/imu` | `sensor_msgs/Imu` | 500 Hz | Sensor data, best effort, depth 5; used for deskew/odom |
| `/perception/detections2d` | `vision_msgs/Detection2DArray` | 30 Hz | Reliable or best effort; includes bbox, score, class, depth stats |
| `/perception/detections3d` | `vision_msgs/Detection3DArray` | 30 Hz | 3D pose + covariance; camera/depth detections |
| `/perception/tracks` | custom `track_msgs/TrackArray` | 30 Hz | id, 2D box, 3D pose, velocity, covariance, modalities, state |
| `/perception/target` | custom `TargetState` | 30 Hz | selected id, pose, velocity, state, confidence |
| `/perception/obstacles` | `sensor_msgs/PointCloud2` | 5.5 Hz | ground-removed, height-filtered L2 cloud |
| `/scan` | `sensor_msgs/LaserScan` | 5.5 Hz | 360° slice at the L2 mounting height (~1.0–1.1 m) for body/mid-height obstacles; low obstacles come from the D435 cloud or a knee-high 2D LiDAR |
| `/cmd_vel` | `geometry_msgs/Twist` | 20–50 Hz | from follow controller, through collision monitor |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | — | `/tf_static` transient local |

QoS rules: sensor data best effort/depth 1 for images and clouds; reliable for `camera_info` and target state; transient local for static TF and maps. Do not use `KEEP_ALL` on images; it will exhaust memory.

### 4.3 Nav2 costmap with point cloud + scan

Nav2’s obstacle layer accepts both `LaserScan` and `PointCloud2` under `observation_sources`; the voxel layer handles 3D point clouds [35]. A working local costmap for this robot:

```yaml
local_costmap:
  local_costmap:
    ros__parameters:
      global_frame: odom
      robot_base_frame: base_link
      rolling_window: true
      width: 6.0
      height: 6.0
      resolution: 0.05
      update_frequency: 10.0
      publish_frequency: 5.0
      plugins: ["obstacle_layer", "voxel_layer", "inflation_layer"]
      obstacle_layer:
        plugin: "nav2_costmap_2d::ObstacleLayer"
        enabled: true
        observation_sources: scan
        scan:
          topic: /scan          # 2D slice at L2 mounting height (~1.1 m), not floor level
          data_type: "LaserScan"
          min_obstacle_height: 0.05
          max_obstacle_height: 1.8
          obstacle_max_range: 3.0
          raytrace_max_range: 3.5
          clearing: true
          marking: true
      voxel_layer:
        plugin: "nav2_costmap_2d::VoxelLayer"
        enabled: true
        publish_voxel_map: true
        origin_z: 0.0
        z_resolution: 0.05
        z_voxels: 24
        max_obstacle_height: 2.0
        observation_sources: lidar_cloud depth_cloud
        lidar_cloud:
          topic: /perception/obstacles
          data_type: "PointCloud2"
          min_obstacle_height: 0.1
          max_obstacle_height: 2.0
          obstacle_max_range: 4.0
          raytrace_max_range: 5.0
          clearing: true
          marking: true
        depth_cloud:
          topic: /camera/depth/color/points
          data_type: "PointCloud2"
          min_obstacle_height: 0.1
          max_obstacle_height: 1.8
          obstacle_max_range: 2.5
          raytrace_max_range: 3.0
          clearing: true
          marking: true
```

Notes:

- **Do not mark the followed person as a static obstacle.** Remove points within ~0.4 m of the target’s 3D position from the obstacle cloud before it reaches the costmap, or the planner will treat the person as a wall. Keep a separate “social distance” cost/behavior if you want to avoid crowding them.
- **L2 at 5.5 Hz is slower than the 10 Hz costmap.** That is acceptable: the costmap holds the last observation, and the inflation layer provides margin. Set `expected_update_rate` to ~6 Hz for the L2 source and ~30 Hz for the depth source so Nav2 can warn on staleness.
- **Use a 360° `/scan` for the obstacle layer and collision monitor, but slice it at the L2’s actual mounting height.** With the L2 dome-up at ~1.0–1.1 m, project the ground-removed cloud to a horizontal slice at the sensor height (e.g. 1.1 m) with `pointcloud_to_laserscan`. This gives Nav2 a cheap 360° body/mid-height scan. **Do not project to 0.35 m, or even 1.0 m if the sensor is at 1.1 m:** anything below the horizon is empty because the dome does not see below its mounting plane. For low obstacles and feet, use the D435 depth cloud (0.3–3 m) or a knee-high 2D LiDAR. Keep the full L2 cloud for the voxel layer.
- **Collision Monitor** is the last software layer before the motors: stop zone ~0.35 m, slowdown zone ~0.8 m, limit zone ~1.2 m, `min_points: 4`, `source_timeout: 0.3–0.5 s`, sources `/scan` **and** the D435 depth cloud. It bypasses the planner and costmap, so it still works if Nav2 is stuck [36]. A 360-point scan takes ~4–5 ms; a 24k-point cloud ~4–20 ms, so a 20–30 Hz monitor is feasible [36]. **The 0.35 m stop zone cannot be covered by the dome-up L2**; it relies on the D435 depth cloud and/or a bumper. If the target is closer than the D435’s near field, only the bumper/E-stop protects you.
- **The L2 is not a safety-rated scanner.** Its datasheet certifies Class 1 eye safety, not SIL/PL functional safety [13]. Use it for navigation and soft safety, but keep the hardware E-stop, bumper, and a certified 2D safety LiDAR if the robot operates near people at speed. Cap linear speed at 0.5 m/s in the follow mode until the safety case is proven.

### 4.4 TensorRT and DeepStream on Orin NX

**TensorRT (recommended first):** TensorRT is NVIDIA’s inference runtime and is the native path for Jetson; the developer guide covers engine building, FP16/INT8 and plugin layers [59].

1. Export ONNX on the dev PC: `yolo export model=yolo11s.pt format=onnx imgsz=640 opset=17 simplify=True`.
2. Build the engine on the Orin: `yolo export model=yolo11s.pt format=engine imgsz=640 half=True device=0 workspace=4`. Build on the target because engines are tied to the TensorRT/GPU version.
3. Run with the `.engine` in the Ultralytics pipeline or a custom C++ TensorRT node. The Ultralytics benchmark reports **7.91 ms/image FP16** for YOLO11s at 640 on Orin NX 16 GB, inference only; pre/post-processing is extra [46].
4. Use FP16 first. INT8 needs a calibration set and can degrade small/distant people; measure AP75 and recall at conf 0.25, not just mAP50 [46].

**DeepStream (when you need multi-stream or hardware decode):**

- DeepStream’s `nvinfer` plugin runs TensorRT engines; `network-mode=2` selects FP16; `model-engine-file` points at the engine [50].
- Useful if you add a second camera or a recorded-video replay stream. For one D435, Ultralytics + TensorRT is simpler and easier to debug.
- DeepStream adds GStreamer pipeline complexity; keep the ROS 2 graph as the source of truth and use DeepStream only for the vision segment if you adopt it.

**Orin NX tuning:**

- `sudo nvpmodel -m 0` (MAXN) and `sudo jetson_clocks` before benchmarking; DeepStream’s own quickstart recommends this for Orin NX [50].
- Monitor `tegrastats` / `jtop`: GPU utilization, CPU, RAM, temperature, power. The 16 GB module is 10–25 W (40 W MAXN_SUPER); sustained performance depends on the thermal design [49].
- DLA (2× NVDLA) can offload some layers, but YOLO layers often fall back to GPU; measure before relying on it.
- Use `rmw_cyclonedds_cpp` or `rmw_fastrtps_cpp` consistently; avoid mixing. For intra-process, the RMW is bypassed anyway [33].

### 4.5 Compute budget (estimates for this pipeline)

| Component | Rate | GPU | CPU | RAM | Notes |
|---|---:|---:|---:|---:|---|
| RealSense driver + align | 30 Hz | 3–5% | 5–8% | 300 MB | USB3; 640×480 color+depth |
| YOLO11s 640 FP16 TRT | 30 Hz | 20–30% | 5–10% | 300 MB | 7.91 ms inference + pre/post [46] |
| Depth lift + 3D projection | 30 Hz | 2–3% | 3–5% | 100 MB | median/valid ratio per box |
| BoT-SORT + world model | 30 Hz | 0–2% | 5–10% | 150 MB | GMC/ReID optional |
| L2 driver + deskew + ground/cluster | 5.5 Hz | 0–2% | 10–15% | 300 MB | 64k pts/s; Patchwork++/Euclidean |
| Fusion / target manager | 30 Hz | 0–1% | 2–5% | 50 MB | Hungarian + KF |
| OSNet-AIN x1.0 | 5 Hz | 2–3% | 1–2% | 100 MB | batched ≤8 [43] |
| InsightFace `buffalo_s` | 5 Hz | 4–6% | 2–4% | 350 MB | optional [57] |
| Nav2 (costmaps + controller) | 10–20 Hz | 0–1% | 15–25% | 500 MB | 6×6 m local costmap |
| Collision Monitor | 20–30 Hz | 0% | 3–6% | 50 MB | 4–20 ms per cycle [36] |
| ROS 2 / logs / tools | — | 0% | 5–10% | 800 MB | rosbag off by default |
| **Total (with face)** | | **~35–50%** | **~40–55%** | **~4.5–6 GB** | Leaves ~10 GB for manipulation/VLM |

These are engineering estimates, not measured numbers; the YOLO inference time is measured [46]. Measure on your actual Orin with `tegrastats` and a 10-minute run. If you add a 3B VLM at 4-bit, budget 2–4 GB and significant GPU time; run it at 1 Hz or off the follow loop.

---

## 5. Concrete recommended pipeline for D435 + Unitree L2

### 5.1 Mounting and wiring

**D435:**

- Mount at 1.2–1.4 m, tilted down 5–10°, with a clear view of the torso and legs at 1.5–3 m. The depth FOV is 87° × 58°, RGB 69° × 42° [17]; the RGB FOV is narrower, so aim the RGB at the torso, not the feet.
- Use a **direct USB 3.2 Gen 2 port** on the Orin NX (3× USB 3.2 Gen2 available) [49], a short (<1 m) USB-C cable, and no unpowered hub. Check `rs-enumerate-devices -S` / `dmesg` for USB3 enumeration.
- If you are forced onto USB 2, the maximum simultaneous configuration is depth 640×480 @ 15 FPS + RGB 640×480 @ 30 FPS (or 848×480 depth + 1280×720 RGB @ 10 FPS) [18]. A 15 Hz depth stream is workable for following but not for fast motion; fix the port rather than tuning around it.

**L2:**

- Mount **dome-up** on a rigid mast at 0.9–1.1 m, with 360° clearance and no transparent window in front of the optical aperture (the manual warns that even a transparent glass plate affects performance) [13]. The current sideways mount is a half-space sensor; it caps everything below and rotates the map 90° [R2].
- Power with 12 V / ≥1 A; the L2 draws ~10 W and needs airflow [13]. Use a direct Ethernet cable or isolated switch; LiDAR `192.168.1.62`, host `192.168.1.2`, UDP 6101 → 6201 [R2].
- Mount the L2 and D435 on the **same bracket** if possible, or on two brackets that are both rigidly tied to the mast. Relative motion between them is the main cause of decalibration.
- For near-field 360° safety, add a knee-high 2D LiDAR or bumper. In standard dome-up mode the L2 is blind below its horizon: it does not see a person’s feet or low obstacles at all, at any distance. Negative-angle mode adds 6° below the horizon, which reaches the feet only beyond ~3–5 m depending on mount height. The D435 covers 0.3–3 m in front, not behind.

### 5.2 What runs where

| Where | Runs | Why |
|---|---|---|
| **Orin NX 16 GB** | RealSense driver + align; L2 driver + deskew; YOLO TensorRT; depth lift; BoT-SORT/world model; L2 ground/cluster/track; fusion; target manager; OSNet/face at 5 Hz; Nav2; Collision Monitor; robot_localization; watchdog | All real-time and safety-relevant perception/control must be on the robot |
| **Dev PC** | Training/fine-tuning YOLO/OSNet; annotation; calibration solving (`direct_visual_lidar_calibration` Docker); replay/evaluation; TensorRT ONNX export; dataset management; RViz/Foxglove | Heavy, offline, not safety-critical; iterate without touching the robot |
| **Dev PC (optional, network)** | VLM scene description, LLM task planning, large ReID gallery training, log analysis | Only if the network is reliable; never in the follow/safety loop |
| **Orin NX (optional)** | Small VLM at 1 Hz for attribute/gesture descriptions | Keeps the robot autonomous if WiFi drops; schedule off the 30 Hz loop |

The `person_follow/` prototype’s click-to-lock, HSV/OSNet/InsightFace gallery and ACQUIRED/LOST state machine are the right **target manager** starting point [R1]. Replace the phone MJPEG source with the D435, replace ByteTrack with BoT-SORT, and add the depth/LiDAR tracks; keep the UI for enrolment and debugging.

### 5.3 Data flow and latency budget

```
D435 color 30 Hz ──YOLO11s TRT──> boxes ──depth median──> 3D camera tracks (30 Hz)
      │                                                        │
      └──aligned depth 30 Hz──────────────────────────────────┘
                                                               │
L2 5.55 Hz ──deskew(IMU)──> ground removal ──cluster──> 3D LiDAR tracks (5.5 Hz)
                                                               │
                                          Hungarian 3D association in odom
                                                               │
                                          fused tracks (30 Hz) ──> target manager
                                                               │
                                          follow controller ──> /cmd_vel
                                                               │
                                          Collision Monitor ──> motors / E-stop
```

Latency budget (typical):

- Camera exposure + USB + driver: 15–25 ms.
- YOLO inference + pre/post: 15–20 ms.
- Depth lift + TF + tracker: 5–10 ms.
- Follow controller: 5–20 ms.
- **Camera path end-to-end: ~50–80 ms** plus actuator delay.
- L2 scan: 180 ms + 1–5 ms network + 10–20 ms processing; **LiDAR path ~200–250 ms**.
- Because the LiDAR is slow, the fused track is predicted to “now” with the camera/odom motion model; the controller never waits for a scan. The safety layer uses the L2 plus the 30 Hz depth cloud and a conservative speed cap.

### 5.4 30-minute calibration procedure (team-executable)

**Preconditions (before the clock starts):**

- Docker image `koide3/direct_visual_lidar_calibration` pulled on the dev PC or Orin; ROS 2 bag tools installed [23].
- D435 intrinsics verified (checkerboard or factory `camera_info`); L2 and camera drivers running; USB3 confirmed.
- Robot on blocks or a stand, motors disabled; textured room with posters/shelves/door frames; no people walking during capture.
- A tape measure and the CAD/rough sensor positions for the initial `base_link → unilidar_lidar` transform.
- Run the GUI steps (`initial_guess_manual`, `viewer`) on the dev PC or through X forwarding; the Orin can record the bag headless.

| Time | Step | Command / action | Pass criterion |
|---:|---|---|---|
| 0–3 min | Health check | `ros2 topic hz /camera/color/image_raw`, `/camera/aligned_depth_to_color/image_raw`, `/unilidar/cloud`, `/unilidar/imu`; `ros2 topic delay`; check `header.stamp` is recent | 30 / 30 / ~5.5 / ~500 Hz; no timestamp in the future/past by >0.5 s |
| 3–8 min | Rigid mount + rough TF | Tighten bracket; publish `base_link → unilidar_lidar` from CAD/tape; publish a rough `unilidar_lidar → camera_link` (x/y/z, yaw) | No visible flex when tapping the mast; rough projection is within ~10 cm |
| 8–13 min | Capture | `mkdir -p calib_data && ros2 bag record -o calib_data/bag1 /camera/color/image_raw /camera/color/camera_info /camera/aligned_depth_to_color/image_raw /unilidar/cloud /unilidar/imu /tf /tf_static`; 15 s static facing clutter, 30 s slow translation/rotation, 15 s static at a second pose | Bag has all topics; L2 cloud is dense; images are sharp |
| 13–18 min | Preprocess | `ros2 run direct_visual_lidar_calibration preprocess calib_data calib_out --camera_model plumb_bob` | No errors; point cloud and image pair visible |
| 18–23 min | Initial guess + solve | `ros2 run direct_visual_lidar_calibration initial_guess_manual calib_out` (pick 6–10 3D–2D correspondences), then `ros2 run direct_visual_lidar_calibration calibrate calib_out` | Initial blend is close; NID converges; no wild transform |
| 23–27 min | Validate | `ros2 run direct_visual_lidar_calibration viewer calib_out`; project cloud on image at 2/5/10 m; check door/furniture edges; compare person centroid vs LiDAR cluster | ≤2–3 px edge error at 3–5 m; ≤15 cm person centroid error at 3 m; ≤30 cm at 8 m |
| 27–30 min | Save + commit | Copy `T_lidar_camera` from `calib.json`; convert to `unilidar_lidar → camera_link`; write `config/extrinsics.yaml`; update the URDF/static TF; commit with date and bag name | Reproducible file; calibration log entry; validation bag archived |

**Acceptance and repeatability:**

- Run the solve on 2–3 bags. Translation spread <1 cm, rotation spread <0.5°. If not, the mount is flexing or the time sync is wrong.
- If targetless calibration fails (blank walls, weak L2 intensity), use the Autoware tag-based PnP or interactive calibrator with a 1 m ArUco/checkerboard board [27][28]. The targetless method is faster when it works, but it is not magic.
- Re-run the 27–30 min validation after transport, after any impact, and monthly. Store the calibration date in the repo and on the robot.

### 5.5 Validation scenarios and metrics

Run at least three scenarios, five repetitions each, and record/replay:

1. **Two-person crossing** at 2–4 m, similar clothing; measure ID switches, false locks, and time to recover.
2. **Three-person crowd** with partial occlusion; measure IDF1/AssA, target loss duration, re-ID time.
3. **Exit/re-enter** (target leaves the camera, walks behind a shelf, returns); measure time-to-reacquire and false-lock rate.

Metrics: IDF1, ID switches, MOTA (secondary), time-to-reacquire, false-lock rate, FPS, p95 latency, depth-valid ratio, LiDAR association rate. Tune on the recorded set, not on screenshots. The internal evaluation harness idea in `research/recommended_stack.md` is the right one [R3].

### 5.6 Fallbacks

- **Depth invalid (holes, dark clothing):** use the LiDAR cluster range; if no LiDAR, use the bbox-height prior with a large covariance and reduce speed.
- **LiDAR sparse/lost:** keep the camera-depth track; increase the 3D gate; do not declare the target lost until both modalities fail for 1.5–3 s.
- **Calibration suspect (projection off):** stop following, switch to a conservative “keep distance + face the person” behavior, and re-run the 3D validation. Do not “fix” extrinsics online without a target.
- **Timestamp skew:** if the person’s 3D position lags the image by a visible amount, check `use_system_timestamp`, RealSense global time, and the TF lookup stamp before touching the tracker.
- **Thermal throttle:** monitor `tegrastats`; if the GPU drops, reduce YOLO to 20 Hz or 512 px before reducing LiDAR/cluster rate. Safety must keep running.

---

## 6. Pitfalls and mitigations

| Pitfall | Symptom | Root cause | Mitigation |
|---|---|---|---|
| **D435 on USB 2** | Depth 15 Hz or lower; color/depth drops; “USB2” in `rs-enumerate-devices` | USB 2 bandwidth; unpowered hub; long cable | Use a direct USB 3.2 Gen2 port and a short cable; if unavoidable, use depth 640×480 @ 15 + RGB 640×480 @ 30 [18] |
| **Depth holes / dark clothing** | Missing or noisy depth on the torso; bbox centre depth is 0 | Black/reflective/low-texture surfaces; IR projector insufficient | Median over torso; require ≥30% valid; increase laser power to 360; add external light; tilt 20–30° to avoid aliasing; fall back to LiDAR [21][22] |
| **IR interference / sunlight** | Speckle, holes, flicker near windows or another active sensor | Sunlight/glare, other IR projectors, reflective surfaces | Baffle the lenses; avoid pointing at the sun/windows; ROI auto-exposure; test with the L2 running; D400 stereo units do not interfere with each other, but other IR sources can [20][21] |
| **LiDAR–camera misalignment** | Projected cloud edges offset; person box and cluster disagree | Bad intrinsics, wrong TF direction, flexing bracket, calibration on a blank wall | Verify intrinsics; calibrate with `direct_visual_lidar_calibration`; validate at 2/5/10 m; use a rigid bracket [23][24] |
| **Vibration / decalibration** | Error grows after driving; projection drifts | Mast flex, loose screws, cable pull, thermal expansion | Threadlocker, strain relief, rigid bracket; re-run 30-min procedure after transport/impact; keep a calibration log |
| **Timestamp skew** | Target 3D position lags/leads image; association gate rejects correct pairs | L2 internal clock vs host; RealSense system time vs global time; TF at “latest” | `use_system_timestamp: true`; RealSense Global Time; per-point L2 timestamps; TF at `header.stamp`; measure residual with a walking person [15][16][19] |
| **L2 5.55 Hz latency** | Robot overshoots a turning person; stop distance too small | 180 ms scan period; 0.5–1.0 m/s robot motion | Predict tracks to “now”; deskew with L2 IMU; cap speed at 0.5 m/s; use 30 Hz depth for near-field safety [13] |
| **L2 sparse at 10–15 m** | Person cluster has 3–5 points; tracker flickers | 64k pts/s over a 360×90 dome; low clothing reflectivity | Accumulate 2–3 scans with IMU/odom; cluster with a minimum point count; use camera detection for far-field bearing; do not trust a single scan [13][14] |
| **L2 mounted sideways** | Only half-space; map rotated 90°; floor/ceiling cut | Dome axis horizontal | Mount dome-up; use `--level` only as a temporary visualization fix; fix the mount [R2] |
| **Near-field blind spot** | Robot does not see a person/obstacle within ~1 m | L2 dome-up at 1.1 m sees above horizon; D435 FOV narrow near field | Add a knee-high 2D LiDAR or bumper; tilt D435 down; cap speed; use Collision Monitor with depth cloud [36] |
| **Camera-only ID switch** | Wrong person followed after a crossing | IoU association + similar clothing | BoT-SORT/Deep OC-SORT + 3D gate + LiDAR cluster ID + appearance; 3-of-5 voting; explicit OCCLUDED/REACQUIRING state [41][42] |
| **ReID false lock** | Confident match to a stranger | Single-frame embedding; threshold too low; same team shirt | 5-view gallery; quality gates; margin + temporal voting; face override only when frontal; ask to wave after ~10 s [1][43] |
| **Face licence** | Legal issue in a product | InsightFace/RetinaFace research licences | Use only for research/competition; check licences before deployment [57] |
| **Thermal throttling** | FPS drops after 10–15 min | Orin NX 10–25 W (40 W super) thermal limit | `nvpmodel -m 0`, `jetson_clocks`, heatsink/fan, monitor `tegrastats`; reduce YOLO rate before safety rate [49][50] |
| **TF tree conflict** | `LookupException` or two parents for an optical frame | Publishing `lidar → camera_color_optical_frame` while the driver publishes `camera_link → camera_color_optical_frame` | Publish `lidar → camera_link` only; let the driver own the optical frames [60] |

---

## 7. Recommended architecture, in one picture

```
                         ┌─────────────────────────── ORIN NX 16 GB ───────────────────────────┐
                         │                                                                     │
 D435 ──USB3──> realsense2_camera ──> aligned depth ──> YOLO11s/26s TRT ──> depth lift ──┐     │
   │                         │                                                          │     │
   │                         └── camera_info ───────────────────────────────────────────┤     │
   │                                                                                    v     │
   │                                                                             BoT-SORT / KF │
   │                                                                                    │     │
 L2 ──Ethernet──> unilidar_driver ──> deskew (IMU) ──> ground removal ──> cluster ──> LiDAR KF │
   │                         │                                                          │     │
   │                         ├──> pointcloud_to_laserscan ──> /scan (~1.1 m) ──> Nav2   │     │
   │                         └──> /perception/obstacles ──> Nav2 voxel layer            │     │
   │                                                                                    v     │
   │                                                                        3D track association │
   │                                                                        (Mahalanobis + app.)  │
   │                                                                                    │     │
   │                                                                             target manager   │
   │                                                                                    │     │
   │                                                                          follow controller   │
   │                                                                                    │     │
   └──────────────────────────────────────────────> Collision Monitor ──> /cmd_vel ──> motors     │
                         │                                                                     │
                         └── OSNet-AIN 5 Hz · InsightFace 5 Hz · pose/wave 5–10 Hz ───────────┘
```

**Design invariants:**

1. Camera and LiDAR are **independent trackers**; fusion happens in `odom`, not in the image.
2. The **target manager** is separate from the tracker; “who to follow” is an identity decision, not a tracking decision.
3. The **safety path** (`/scan` + depth cloud + Collision Monitor + E-stop) is separate from the follow path and never waits for ReID or a VLM.
4. **Calibration and time sync are first-class**, versioned, and re-validated after transport.
5. Every rate is explicit; the LiDAR’s 5.5 Hz is handled by prediction, not by slowing the camera loop.

---

## 8. References

[1] R. Memmesheimer et al., “NimbRo@Home 2024 Open Platform League Team Description,” 2024. https://ais.uni-bonn.de/nimbro/%40Home/papers/TDP_NimbRo_Home_2024.pdf

[2] R. Memmesheimer et al., “RoboCup@Home 2024 OPL Winner NimbRo: Anthropomorphic Service Robots using Foundation Models for Perception and Planning,” arXiv:2412.14989, 2024. https://arxiv.org/html/2412.14989

[3] NimbRo@Home, competition results 2024–2026. http://nimbro.net/@Home

[4] UT Austin Villa@Home, “2025 Team Description Paper,” 2024. https://www.cs.utexas.edu/~AustinVilla/athome/UT_Austin_Villa_Home_2025_Team_Description_Paper.pdf

[5] UT Austin Villa@Home, “2026 Team Description Paper,” 2026. https://www.cs.utexas.edu/~AustinVilla/athome/PDFs/UT_Austin_Villa_Home_2026_Team_Description_Paper.pdf

[6] M. Kim et al., “An Architecture for Person-Following using Active Target Search,” arXiv:1809.08793, 2018. https://arxiv.org/pdf/1809.08793

[7] SocRob@Home, robot and hardware description, 2025. https://irs-group.github.io/socrobwebsite

[8] SocRob@Home, “2024 Team Description Paper,” 2024. https://athome.robocup.org/wp-content/uploads/OPL-SocRob@Home-TDP-RoboCup2024.pdf

[9] Hibikino-Musashi@Home, “2024 Team Description Paper,” arXiv:2410.06192, 2024. https://arxiv.org/html/2410.06192

[10] Hibikino-Musashi@Home, “2025 Team Description Paper,” arXiv:2511.20180, 2025. https://arxiv.org/html/2511.20180

[11] Tidyboy-OPL, “Dynamic-RDMM” system description, 2025. https://arailab1.github.io/TidyBoy-OPL-2025

[12] Tommoro Robotics, “Tidyboy-OPL wins RoboCup@Home 2025 OPL,” 2025. https://tommoro.ai/en/news/robocup

[13] Unitree Robotics, “Unitree 4D LiDAR L2 User Manual,” 2024. https://oss-global-cdn.unitree.com/static/Unitree%204D%20LiDAR%20L2%20User%20Manual.pdf

[14] Unitree Robotics, “Unitree 4D LiDAR L2” product page. https://www.unitree.com/L2

[15] Unitree Robotics, “unilidar_sdk2 — ROS 2 package,” GitHub. https://github.com/unitreerobotics/unilidar_sdk2

[16] M. Gol, “l2lidar_node — ROS 2 driver for Unitree L2,” GitHub, 2026. https://github.com/markgol/l2lidar_node

[17] Intel RealSense, “Depth Camera D435” product page and specifications. https://www.intelrealsense.com/depth-camera-d435

[18] Intel RealSense, “RealSense D400 Series Product Family Datasheet,” rev. 023, Mar. 2026. https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf

[19] Intel RealSense, “Frame metadata,” 2026. https://dev.realsenseai.com/docs/frame-metadata

[20] Intel RealSense, “Multi-Camera configurations — D400 Series,” 2026. https://dev.realsenseai.com/docs/multiple-depth-cameras-configuration

[21] Intel RealSense, “Tuning depth cameras for best performance,” 2026. https://dev.realsenseai.com/docs/tuning-depth-cameras-for-best-performance/

[22] Intel RealSense, “Depth Quality Testing for D400 cameras,” 2018. https://cdrdv2-public.intel.com/841706/RealSense_DepthQualityTesting.pdf

[23] K. Koide, “direct_visual_lidar_calibration,” GitHub. https://github.com/koide3/direct_visual_lidar_calibration

[24] K. Koide, “direct_visual_lidar_calibration — documentation,” 2023. https://koide3.github.io/direct_visual_lidar_calibration/

[25] K. Koide, S. Oishi, M. Yokozuka, A. Banno, “General, Single-shot, Target-less, and Automatic LiDAR-Camera Extrinsic Calibration Toolbox,” ICRA 2023. https://staff.aist.go.jp/k.koide/assets/pdf/icra2023.pdf

[26] ETH Zurich ASL, “Kalibr” calibration toolbox. https://github.com/ethz-asl/kalibr

[27] Autoware Foundation, “Lidar-Camera calibration,” Autoware Documentation. https://docs.autoware.org/main/tutorials/integrating-autoware/creating-vehicle-and-sensor-model/calibrating-sensors/lidar-camera-calibration

[28] TIER IV, “CalibrationTools,” GitHub. https://github.com/tier4/CalibrationTools

[29] OpenCV, “Camera Calibration” tutorial. https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html

[30] IEEE, “IEEE 1588-2019 — Standard for a Precision Clock Synchronization Protocol for Networked Measurement and Control Systems.” https://standards.ieee.org/ieee/1588/6825

[31] LinuxPTP Project. https://www.linuxptp.org/ ; https://github.com/nwtime/linuxptp

[32] ROS 2, “message_filters — ApproximateTimeSynchronizer,” 2026. https://docs.ros.org/en/rolling/p/message_filters/

[33] ROS 2, “Setting up efficient intra-process communication.” https://docs.ros.org/en/rolling/ROS-Framework/nodes/Working-with-nodes/intra-process/Intra-Process-Communication.html

[34] ROS 2, “Composition.” https://docs.ros.org/en/rolling/ROS-Framework/nodes/About-Composition.html

[35] Nav2, “Obstacle Layer Parameters” (and Voxel Layer). https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/core_servers/costmap_2d/costmap_plugins/obstacle

[36] Nav2, “Collision Monitor Node.” https://docs.nav2.org/lyrical/configuration_and_development/configuration_guide/core_servers/collision_monitor/configuring_collision_monitor_node/

[37] ROS, “REP 103 — Standard Units of Measure and Coordinate Conventions.” https://www.ros.org/reps/rep-0103.html

[38] ROS, “REP 105 — Coordinate Frames for Mobile Platforms.” https://www.ros.org/reps/rep-0105.html

[39] Nav2, “Smoothing Odometry using Robot Localization.” https://docs.nav2.org/jazzy/configuration_and_development/first_time_robot_setup_guide/odom/setup_robot_localization

[40] Y. Zhang et al., “ByteTrack: Multi-Object Tracking by Associating Every Detection Box,” ECCV 2022. https://arxiv.org/abs/2110.06864

[41] N. Aharon, R. Orfaig, B.-Z. Bobrovsky, “BoT-SORT: Robust Associations Multi-Pedestrian Tracking,” arXiv:2206.14651, 2022. https://arxiv.org/abs/2206.14651

[42] G. Maggiolino, A. Ahmad, J. Cao, K. Kitani, “Deep OC-SORT: Multi-Pedestrian Tracking by Adaptive Re-Identification,” ICIP 2023. https://arxiv.org/abs/2302.11813

[43] K. Zhou, Y. Yang, A. Cavallaro, T. Xiang, “Omni-Scale Feature Learning for Person Re-Identification,” ICCV 2019. https://arxiv.org/abs/1905.00953

[44] Z. Liu, X. Wang, C. Wang, W. Liu, X. Bai, “SparseTrack: Multi-Object Tracking by Performing Scene Decomposition based on Pseudo-Depth,” IEEE TCSVT 2025. https://arxiv.org/abs/2306.05238

[45] S. Lee, H. Lim, H. Myung, “Patchwork++: Fast and Robust Ground Segmentation Solving Partial Under-Segmentation Using 3D Point Cloud,” IROS 2022. https://arxiv.org/abs/2207.11919

[46] Ultralytics, “YOLO26 on NVIDIA Jetson using DeepStream SDK and TensorRT” (includes YOLO11 Orin NX benchmarks). https://docs.ultralytics.com/guides/deepstream-nvidia-jetson

[47] Ultralytics, “YOLO26” model documentation, 2026. https://docs.ultralytics.com/models/yolo26

[48] Ultralytics, “Multi-Object Tracking with Ultralytics YOLO.” https://docs.ultralytics.com/modes/track

[49] NVIDIA, “Jetson Orin NX Series Modules Data Sheet,” DS-10712-001, 2026. https://developer.nvidia.com/downloads/jetson-orin-nx-module-series-data-sheet

[50] NVIDIA, “DeepStream Quickstart Guide.” https://docs.nvidia.com/deepstream/text/DS_Quickstart

[51] NVIDIA, “NITROS — Isaac ROS.” https://nvidia-isaac-ros.github.io/v/release-4.2/concepts/nitros/index.html

[52] S. Kitamoto, Y. Hiroi, K. Miyawaki, A. Ito, “Robust Human Tracking Using a 3D LiDAR and Point Cloud Projection for Human-Following Robots,” Sensors 25(6):1754, 2025. https://www.mdpi.com/1424-8220/25/6/1754

[53] S. Müller et al., “A Multi-Modal Person Perception Framework for Socially Interactive Mobile Service Robots,” Sensors 20(3):722, 2020. https://pmc.ncbi.nlm.nih.gov/articles/PMC7038368/

[54] “2D vs. 3D LiDAR-based Person Detection on Mobile Robots,” IROS 2022. https://ieeexplore.ieee.org/document/9981519

[55] L. Beyer et al., “Deep Person Detection in 2D Range Data,” arXiv:1804.02463, 2018. https://arxiv.org/abs/1804.02463

[56] Y. Bar-Shalom, H. Chen, “Multisensor Track-to-Track Association for Tracks with Dependent Errors,” Journal of Advances in Information Fusion, 2006. https://isif.org/files/isif/2024-01/2075D01.pdf

[57] InsightFace, model zoo and licence. https://github.com/deepinsight/insightface

[58] K. Zhou, “Torchreid model zoo” (OSNet/OSNet-AIN numbers). https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html

[59] NVIDIA, “TensorRT Developer Guide.” https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html

[60] Intel RealSense, “realsense-ros” ROS 2 wrapper. https://github.com/IntelRealSense/realsense-ros

[61] L. He, X. Liao, W. Liu, X. Liu, P. Cheng, T. Mei, “FastReID: A Pytorch Toolbox for General Instance Re-identification,” arXiv:2006.02631, 2020. https://arxiv.org/abs/2006.02631

[62] S. Li, L. Sun, Q. Li, “CLIP-ReID: Exploiting Vision-Language Model for Image Re-identification without Concrete Text Labels,” AAAI 2023. https://arxiv.org/abs/2211.13977

[63] OpenCV, “Camera Calibration and 3D Reconstruction — solvePnP.” https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html

[64] Y. Du, Z. Zhao, Y. Song, Y. Zhao, F. Su, T. Gong, H. Meng, “StrongSORT: Make DeepSORT Great Again,” IEEE Transactions on Multimedia, 2023. https://arxiv.org/abs/2202.13514

[R1] Team file, `person_follow/README.md` (YOLO11n + ByteTrack + HSV/OSNet/InsightFace prototype; click-to-lock; ACQUIRED/LOST). Local path.

[R2] Team file, `L2_live_viewer/L2_live_viewer/README.md` (L2 UDP viewer; L2 IP/ports; sideways-mount limitation; dome-up recommendation). Local path.

[R3] Team file, `research/recommended_stack.md` (previous architecture recommendation and evaluation harness idea). Local path.
