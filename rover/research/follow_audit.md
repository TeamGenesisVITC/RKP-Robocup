# Brutal Audit: `person_follow` vs. what world-class RoboCup@Home teams do

**Scope:** `C:\Users\Ishan\OneDrive\Documents\RKP\person_follow\` (run.py, detector.py, tracker.py, reid.py, pipeline.py, config.py, webui.py, README.md), assessed against `research/robocup_home_person_reid.md` and fresh 2024–2026 literature.

**Verdict in one sentence:** the *architecture* is better than most student teams' and the *identity system* is worse than most student teams', because you built a careful state machine around a descriptor that cannot separate two people in the same shirt, enrolled from one blurry frame, computed on a 2× downscaled image, and then tuned a threshold that sits inside the overlap region by construction.

Nothing below is a sunk-cost argument. Several things you built are good and should stay; several things you built should be deleted.

---

## 1. What you are doing RIGHT

Specific, not padding.

1. **Correct macro-decomposition.** Detector / tracker / appearance / target-manager are separate modules with a clean `Track` boundary (`tracker.py:19-45`). This is exactly the report's §7.1 topology. It means every recommendation below is a module swap, not a rewrite. That is worth a lot.
2. **The target manager is a state machine with a LOST state, not a threshold check.** `TargetManager` (`reid.py:409-733`) has ACQUIRED/LOST, a grace period, a re-ID gate and an event log. The report (§4.3) and NimbRo [1] both say this is the right shape. Most teams have `if sim > 0.5: follow()`.
3. **Temporal voting, and voting on the *margin*, not just the absolute score.** `_REID_FRAMES = 3` plus `combined - runner_up >= 0.08` (`reid.py:443, 700`) is the correct primitive. A margin-over-runner-up test is a crude likelihood ratio and is more robust than a fixed cosine cut. The report only asks for "3 of 5 frames"; you did slightly better.
4. **Dual criterion: `similarity_threshold` (accept) vs `appearance_floor` (plausibility).** Structurally right (`reid.py:621, 696`). Wrong values, right idea.
5. **Refusing unsupervised signature drift.** The comment at `reid.py:636-639` documents a real failure you observed (lock migrated to the friend) and the fix (freeze). The *instinct* — never let an ambiguous match write to the gallery — is correct and is what the ReID literature says. Your *implementation* (freeze forever, gallery of one) is the wrong conclusion from the right observation.
6. **BGR→RGB conversion before torchreid** (`reid.py:170-173`). Non-obvious, and a real silent-accuracy bug that many repos ship.
7. **Full-body crop for OSNet, torso crop for HSV** (`reid.py:62-74, 41-59`). This matches how OSNet was trained. Teams that feed OSNet a torso strip lose several points and never notice.
8. **Click-to-enroll with smallest-containing-box tie-break and 60 px snap** (`reid.py:383-406`). This is literally report §4.2 option 1, and it is better than "largest box" (RoBorregos, SinfonIA) because it lets the operator disambiguate in a crowd.
9. **Engineering hygiene that most teams do not have:** bounded latest-frame slot with no queue (pipeline.py:405-417), MJPEG client backpressure, 4 MB caps, 64-track cap, reconnect with exponential backoff, one connection at a time (README §7). On an 8 GB Orin this is the difference between "runs for 30 minutes" and "OOM at minute 4".
10. **Testability without hardware.** Synthetic scene with ground-truth boxes, a fake clock, deterministic enroll→occlude→LOST→re-ID test, an HTTP end-to-end test with a fake MJPEG camera that disconnects. That is genuinely rare and is the reason you can refactor safely.
11. **Per-modality scores are already in the status JSON** (`reid.py:227-233, 769`). You built the instrumentation needed to calibrate and then never used it. That is the cheapest fix in this document.
12. **Honest limitations section and refusal to add motor commands before perception is validated** (README §9-10). Keep that discipline.

---

## 2. What you are doing WRONG — ranked by impact on "same person through a crowd"

Tiers: **FATAL** = the system cannot work as specified; **MAJOR** = it works in demos and fails at the event; **SERIOUS** = costs you points/latency but is survivable.

### FATAL

**#1 — The operating point is inside the non-separable band, by construction.**
`config.py:43-44` sets accept 0.55, floor 0.45; `reid.py:445-448` forces the floor to ≥0.45 when OSNet is on. The prior research (§4.1) already documents the overlap: on real phone footage the *same* person from a new view scores cosine **0.48–0.58**, while *different* people reach **0.58**. Your thresholds sit at 0.45/0.55 — i.e. squarely in the region where the same-person and different-person distributions overlap. This is not a tuning problem. It is a decision-theoretic problem: with OSNet x0.25 on MSMT17 weights, cross-domain rank-1 is **59.9%** and mAP **31.0%** (report §4.1) — on a *closed-set* benchmark where the correct answer is guaranteed to be in the gallery. Your task is *open-set verification against one sample with no impostor statistics*. The true rank-1 on arena footage will be materially below 59.9. **You are asking a 0.2 M-parameter model to do a job it demonstrably cannot do, and then blaming the threshold.** No UI slider fixes a non-separable score.

**#2 — Enrollment is a single frame from a single view, with no quality gate, and it is frozen forever.**
`enroll()` calls `engine.extract(...)` exactly once (`reid.py:467`); `Signature.samples = 1` (`reid.py:489`); the only quality check is "the torso crop is non-empty" (`reid.py:302-304, 468-470`). `TorsoHistory` averages the **HSV** histogram only (`reid.py:471-477`) — the OSNet vector is never averaged, so the deep signature is literally one 256×128 warp of one frame, possibly motion-blurred and possibly back-facing. Report §4.2 prescribes a 5–6 s burst with turn, quality gates (height ≥120 px, aspect 0.25–0.6, Laplacian blur, shoulders+hip visible, conf ≥0.6, not truncated) and a **5-body + 3-face gallery**. You have 1 body, 0 face, 0 gates. This is the single largest *controllable* contributor to "poor confidence": you are comparing a clean query against a noisy reference, so every score is dragged toward the mean.

**#3 — Every embedding is computed on a 2× downscaled image.**
`_process()` resizes the frame to `proc_width=640` (`pipeline.py:322-331`) and then passes **`proc`** to both `history.update(tracks, proc, ...)` and `target.update(proc, tracks, now)` (`pipeline.py:375-377`). So detection *and* all crops run on 640-wide imagery even when the phone delivers 1280×720. At 4–6 m a person is ~60–100 px tall in `proc`; the torso is 26–40 px; OSNet upsamples that 3–5× to 128×256. **You are throwing away the exact pixels that distinguish people, for free.** Detection at 640 is correct (it is the latency sweet spot). Re-ID at 640 is self-sabotage. Detect at 640, crop from 1280 — that is a ~10-line change and probably worth more rank-1 than replacing the model.

### MAJOR

**#4 — ByteTrack on a moving camera, hardcoded, with CMC never enabled.**
`detector.py:79` passes `tracker="bytetrack.yaml"` unconditionally. ByteTrack has **no camera-motion compensation and no appearance term**. Your camera is a phone held by a walking person today and a rotating robot tomorrow; pan/tilt destroys IoU association. Quantified: on MOT17, ByteTrack 60.1 HOTA / 73.2 IDF1 vs BoT-SORT 63.7 / 78.7 and (tuned, with appearance) 64.6 / 79.9 [R1]. On DanceTrack — the closest analogue to "uniform appearance, arbitrary motion" — BoT-SORT is 57.8 HOTA while McByte is 67.2 [R1]. Ultralytics' own walkthrough shows ByteTrack emitting **32 unique IDs for ~30 people** on a 62-frame plaza clip, and the default TrackTrack (CVPR 2025, Shim et al. [R2,R3]) emitting 9 [R2]. You are running the 2022 tracker as a fixed string and then spending expensive appearance computation to repair the ID churn it creates. That is backwards: prevent the switch before it happens, then use appearance for genuine re-entry.

**#5 — The ID-switch guard can *cause* the swap it is meant to prevent.**
`_check_switch` (`reid.py:562-589`) drops a perfectly good lock when *any* other track scores 0.12 higher for 3 frames. There is **no spatial test**: it does not check that the incumbent is where the Kalman filter predicted, nor that the challenger is geometrically plausible. In a crowd of identical shirts, a blurry frame on a teammate clearing +0.12 is routine. Then `_mark_lost` excludes the old ID for only **0.5 s** (`reid.py:649-651`), after which the impostor's track is eligible again and — same shirt — wins. Result: a **two-state oscillation** between two lookalikes that looks like "poor confidence" in the UI. The guard inverts the trust hierarchy: it trusts a 0.2 M-param embedding over a tracker whose prediction is exactly on top of the person. Correct design: require challenger ≥ incumbent + margin **AND** incumbent spatially implausible (or track age broken) **AND** challenger spatially consistent with the last known bearing; and blacklist by *position*, not by ID for 0.5 s.

**#6 — The shipped default is HSV-only, i.e. the weakest possible configuration.**
`config.py:53` `use_osnet=False`, `use_face=False`; `run.py` exposes `--osnet` but it is opt-in. So `python run.py` gives you a 16×4 H-S histogram, which the README itself admits reaches ~0.8 between *different* people in similar clothing. Worse, `hsv_hist` applies `GaussianBlur(..., sigmaX=1.0)` to a 64-bin histogram (`reid.py:104`). Blurring a 64-bin distribution with σ=1 in both dimensions pushes it toward uniform, which **raises the histogram-intersection floor for unrelated pairs**. That is why your same-track 0.90 and different-person 0.80 are so close: the descriptor has almost no dynamic range, and the 15% weight it gets in the fusion is mostly a constant offset, not information. In RoboCup, where everyone wears the same team shirt, colour is anti-information.

**#7 — The FPS budget collapses exactly when you need it (LOST state).**
`_check_switch` calls `_appearance_for` for **every other track, every frame** (`reid.py:572-580`), and `_try_reidentify` embeds up to 8 candidates (`reid.py:668`). Each call is a separate `FeatureExtractor([crop])` — one PIL conversion + one forward pass per candidate, **unbatched**, on CPU (`reid.py:169-178`). With 8–10 people that is 8–10 forward passes per frame at a 0.5 s TTL (`config.py:49`). At ~15–20 ms per OSNet x0.25 CPU pass that is 120–200 ms/frame → 5–8 FPS. Your 11 FPS is not "the model is heavy"; it is "you call the model once per person per frame with no batching and no TensorRT". The report's budget (§6) assumes batched ReID every 3rd frame on ≤8 crops — you implemented the opposite.

**#8 — Image-space position prior used as a *score term* on a panning camera.**
`position_similarity` (`reid.py:123-135`) computes a Gaussian in *normalised image coordinates* with σ = 0.18 + 0.04·dt, and it contributes **15%** of the re-ID score (`reid.py:683`). On a static phone this is a mild prior. On a panning phone it is actively wrong: a correct re-sighting 0.3 frame-diagonals away gets factor exp(−(0.3/0.18)²) ≈ 0.06, so `0.85·0.70 + 0.15·0.06 = 0.60` — enough to fail a 0.65 gate. And after 10 s, dt is clamped and σ grows to ~0.58, at which point the term is ≈1.0 for everyone and contributes nothing but variance. This term should be a **hard gate** (reject if geometrically impossible), not a bounded additive score. It also has no units: `sig.velocity` is px/s in a 640-frame, meaningless after a source switch or resolution change.

**#9 — No ambiguous state, no stop-and-look, no wave fallback, no timeout.**
`_try_reidentify` is binary: accept at threshold or keep searching. There is no 0.45–0.65 "ambiguous" band, no "stop the base and look", no operator prompt, and — by explicit design (README §5) — **no unlock timeout**: LOST persists forever. NimbRo's published behaviour is the opposite: re-ID, and if it fails, **ask the operator to wave**, detect the wave with pose keypoints, and after ~30 s abort/re-enroll [1][report §4.3]. Silent indefinite LOST is the worst possible competition behaviour: the operator cannot tell whether to wait, walk back, or restart. It is also the cheapest thing in this list to fix — YOLO11-pose is the same detector family you already ship.

### SERIOUS

**#10 — Every track claims to be confirmed and one frame old.**
`track_from_native` sets `confirmed = tid > 0`, `hits = 1`, `time_since_update = 0` for *every* box Ultralytics returns (`tracker.py:160-171`). Consequences: (a) you cannot distinguish a 300-frame track from a 1-frame false positive on a poster, so `select_track_at` will happily lock a spurious detection — the report's "require track age > 15 frames" defence (§8) is absent; (b) Ultralytics does not emit unmatched/predicted tracks in `boxes`, so during a 3-frame detector miss the target box simply **vanishes** — there is no coasted prediction for the follower to servo on. Both are fixable by driving the tracker directly (BoxMOT / Ultralytics `trackers` module) instead of through `model.track()`.

**#11 — Face path is arithmetically doomed at follow distance.**
`face_crop` takes the top 38% of the *body* box (`reid.py:87`) and `FaceAnalysis` is prepared with `det_size=(160,160)` (`reid.py:194`) with `buffalo_s`. At 640-wide processing and 3–4 m, the face region is 20–40 px; you then feed a 160×160 detector a crop whose face occupies a fraction of that. The report's gate is "face box ≥ 80 px, SCRFD at 640, 5 Hz" (§5). You will get *no* face embeddings in normal following, which is why the modality is off — and then the one cue that actually solves identical uniforms is unavailable. This is a bug, not a design choice.

**#12 — No bearing/geometry layer, so nothing downstream can be built.**
Everything is pixels: velocity px/s, σ as a fraction of the diagonal, thresholds on box coords, `sig.bbox_size` stored (`reid.py:242, 633`) and **never compared to anything**. There is no camera intrinsics, no bearing, no ground-plane projection, no use of the L2 LiDAR you will have. Report §3.3 and UT Austin [report ref 4] both say: track in image space, **project to bearing**, use map frame for long-term identity. Without this, camera pan/tilt invalidates your motion model, and the visual-servoing stage will consume a bbox centre with no calibration — so you will re-derive geometry ad hoc later, badly.

**#13 — Zero evaluation. All tuning is screenshots.**
The test suite is plumbing (good), but there is no IDF1, no rank-1, no false-accept rate, no latency percentile, no calibration set. The README's only number is a median on `vtest.avi`. You cannot attribute a regression to the model, the crop, the threshold or the gallery, so every change is a coin flip. **This is the highest-leverage gap in the repo** — higher than the model choice, because it gates your ability to fix everything above.

**#14 — No TensorRT path validated; the deployable configuration does not exist.**
README §9: "TensorRT export on Orin … not testable on this dev machine". So the 11 FPS number is PyTorch-on-CPU-on-a-laptop and says nothing about the Orin. On Orin NX 8 GB, YOLO11s FP16 TRT at 640 is ~9.5 ms (report §6, derived from 7.91 ms on the 16 GB module). You are one export away from a 2–4× speedup and you have not measured it.

**#15 — A single scalar threshold is reused across three different fusion formulas.**
`compare()` produces `0.85·osnet + 0.15·hsv`, or `0.50·face + 0.40·osnet + 0.10·hsv`, or `0.65·face + 0.35·hsv` (`reid.py:329-339`). The same `0.55` accept and `0.45` floor are applied to all three (`reid.py:621, 696`). These are three different random variables with different means and variances; one cut cannot be correct for all. This is why enabling `--face` "changes everything" in ways that feel arbitrary.

**#16 — Minor but free:** NMS `iou=0.5` (`config.py:32`) merges overlapping people in crowds (report says 0.5–0.6, so 0.5 is at the aggressive end); `max_detections=20` is only wired to HOG, so YOLO's `max_det` is the Ultralytics default (300) with no cap; HSV `S>35, V>25` masking discards grey/black clothing entirely (very common in arenas) and then silently falls back to the unmasked histogram (`reid.py:100-103`).

---

## 3. What the top teams do that you don't

| Practice | Who | Evidence | Your status |
|---|---|---|---|
| **Fuse modalities, never trust one model**: body embedding + face embedding + LiDAR leg tracks + pose | NimbRo (1st OPL 2024, 2nd 2025, 3rd 2026) | arXiv:2412.14989; 2026 GRC paper | Body only, face effectively broken, no LiDAR, no pose |
| **Explicit recovery behaviour**: re-ID → ask operator to wave → detect wave → abort/re-enroll | NimbRo | same | Infinitely LOST, silent |
| **Map-frame tracking with BoT-SORT adapted to 2D map positions**, re-ID fired on re-entry | UT Austin Villa | 2025 TDP | Image-space only, no map, no bearing |
| **Multi-view gallery + EMA**, quality-gated enrolment | Report §4.2; general ReID practice | prior research | 1 sample, frozen, no gates |
| **Online adaptation of the feature extractor** to the robot's own viewpoint/lighting (short-term + long-term memory), because a fixed extractor suffers domain shift in RPF | Ye et al., RAL 2024 | arXiv:2309.11727 | Fixed extractor, frozen signature — the exact failure mode this paper is about |
| **Camera-motion compensation** as a default | BoT-SORT / TrackTrack / McByte | [R1], [R2] | Not enabled |
| **Benchmarks designed for this task** rather than MOT17 proxies | Follow-Bench 2.0 (2026), TPT-Bench (IJRR 2026) | arXiv:2611.32579; doi:10.1177/02783649261447308 | No benchmark at all |
| **LiDAR/camera fusion for range + leg-level identity under occlusion** | Maslim et al. 2025; report §1 | [R4] | None (you own an L2) |
| **Pose-conditioned occlusion handling** (visible joints contribute location estimates under partial occlusion) | Ye/Zhao et al.; report §8 | report refs | None |

The gap is not "they use a bigger model." It is that **they have four independent cues and a scripted failure mode, and you have one cue and no failure mode.**

Fresh sources (2024–2026):
- **[R1]** Roboflow Trackers benchmark, v2.6.0/v2.7.0, MOT17/SportsMOT/SoccerNet/DanceTrack: https://trackers.roboflow.com/latest/evaluations/results
- **[R2]** Ultralytics Academy, "Track Objects with ByteTrack, BoT-SORT, and TrackTrack" (32 vs 9 IDs; tracker-threshold/detector-confidence mismatch): https://academy.ultralytics.com/courses/yolo-in-production/tracking-with-bytetrack-and-botsort
- **[R3]** Shim et al., *Focusing on Tracks for Online Multi-Object Tracking* (TrackTrack), CVPR 2025: https://openaccess.thecvf.com/content/CVPR2025/papers/Shim_Focusing_on_Tracks_for_Online_Multi-Object_Tracking_CVPR_2025_paper.pdf
- **[R4]** Maslim et al., *Position Based Camera-2D LiDAR Fusion and Person Following for Mobile Robots*, 2025: https://pubmed.ncbi.nlm.nih.gov/40644251/
- **[R5]** Ye et al., *Person Re-Identification for Robot Person Following with Online Continual Learning*, RA-L 2024: https://arxiv.org/abs/2309.11727
- **[R6]** *Follow-Bench 2.0*, 2026: https://arxiv.org/abs/2611.32579
- **[R7]** *TPT-Bench*, IJRR 2026: https://journals.sagepub.com/doi/10.1177/02783649261447308
- **[R8]** Ultralytics YOLO26 (NMS-free, 40.9 mAP at 2.4 M params, up to 43% faster CPU ONNX than YOLO11n): https://docs.ultralytics.com/models/yolo26/ · https://docs.ultralytics.com/compare/yolo26-vs-yolo11
- **[R9]** OSNet variant latency (CPU/ONNX): https://blog.aicu.life/posts/osnet-reid-python-onnx-cpu-benchmark

---

## 4. Is YOLO11n + ByteTrack + OSNet x0.25 defensible?

**YOLO11n: yes, with caveats. ByteTrack: no. OSNet x0.25: no.** Treat them separately — they fail for different reasons.

### Detector — keep the family, change the size and the training
YOLO11n at 640 is a defensible student choice: ~6.3 ms FP16 on Orin NX 8 GB, COCO person AP is adequate, and the ecosystem (export, tracking, docs) is the reason to stay. Two caveats:
- **n→s is nearly free and buys small/distant people.** 9.5 ms vs 6.3 ms, and you have 20+ FPS of headroom. In a crowd, missed distant people is a bigger failure than 3 ms.
- The real win is **person-only (`nc=1`) + CrowdHuman fine-tune + 1.5–3 k arena frames + negative images** (posters, mirrors, mannequins). That is worth more than any model swap.
- **YOLO26 exists now** [R8]: NMS-free, 40.9 mAP at 2.4 M params, faster CPU ONNX. It is a legitimate week-2 experiment, but do not bet the sprint on it — verify TensorRT export and Ultralytics tracker integration on your JetPack first.

**Verdict: keep YOLO11, move to `s`, fine-tune on CrowdHuman + arena. Do not switch to YOLOX, RT-DETR or a segmentation model.**

### Tracker — this is the clearest "wrong tool" in the stack
ByteTrack is a *static-camera* tracker. You have a moving camera today and a rotating robot tomorrow, and you hardcoded it in a string (`detector.py:79`). Replace with **BoT-SORT + `gmc_method: sparseOptFlow`**, appearance off (your appearance is the ReID stage's job, not the tracker's). Expected: +5 IDF1 on MOT17-class data [R1], and much more on panning footage, which no MOT17 number captures.

Then *evaluate* TrackTrack (Ultralytics default since 8.4.63, CVPR 2025 [R3]) on your own clips. It is multi-cue with CMC and, on Ultralytics' plaza clip, cut unique IDs from 32 to 9 [R2] — but its defaults (`new_track_thresh: 0.7`) assume a strong detector, and with YOLO11n at conf 0.35 you will starve tracks. Tune it or skip it. Deep OC-SORT is available in Ultralytics but adds knobs without evidence in this regime; skip.

**Verdict: BoT-SORT now, TrackTrack as a measured experiment. Do not keep ByteTrack.**

### Re-ID — the model is the wrong one, but it is not the main problem
OSNet x0.25 is 0.2 M parameters and 0.9 MB, chosen to save ~2 ms. On Orin with 1024 CUDA cores you are trading **~10 points of cross-domain rank-1 and ~12 points of mAP** (x0.25 59.9/31.0 vs x1.0 66.6/37.5; x1.0-AIN 70.1/43.3, report §4.1) to save a rounding error of latency. Batch-4 OSNet-AIN x1.0 at 256×128 is ~2–3 ms on the Orin GPU. That is the worst trade in the repository.

**Verdict: OSNet-AIN x1.0 (MSMT17 weights), 256×128, batched, TRT FP16.** Not FastReID R50 (~23 M, needs its own preprocessing/export, and its advantage is mostly in-domain on MSMT17 — not on phone footage at 4 m), not CLIP-ReID/DINOv2 (data-centre models, and the report is explicit).

### Face — turn it on, but fix it first
InsightFace `buffalo_s` is fine for a student team (159 MB; `buffalo_l` is better but 326 MB and slower). It is *currently unimplementable as written* (#11). Fix `det_size` to 320 or 640, feed a face-region crop with margin, gate at ≥80 px, run at 5 Hz, and use it as an **override/confirm** (face ≥0.45 → override body), exactly as report §5 prescribes. On Orin: SCRFD-10GF ~10–15 ms, ArcFace R50 ~5–8 ms, so 5 Hz is free.

### Pose/wave — add it; it is the highest points-per-hour item
YOLO11s-pose at 640, 5 Hz: wave = wrist above shoulder with oscillation over ~5 frames; "facing me" = both shoulders visible and nose confidence. This converts an unsolvable Re-ID problem into a solvable HRI problem and is what NimbRo actually does [1]. It also gives you the enrolment quality gate (shoulders + hip visible) for free.

### Recommended target stack (concrete)

| Stage | Replace with | Cost | Why |
|---|---|---|---|
| Detector | YOLO11s person-only, COCO+CrowdHuman+arena, 640 FP16 TRT (+960 search engine) | ~9.5 ms | small/distant recall in crowds |
| Tracker | **BoT-SORT**, `gmc_method: sparseOptFlow`, `with_reid: False`, buffer 30–45 | ~2–4 ms | moving camera; kills most ID switches at source |
| Re-ID | **OSNet-AIN x1.0**, MSMT17, 256×128, batch ≤8, TRT FP16, **crop from full-res** | ~2–3 ms/batch | +10 R1 over x0.25 for ~0 latency |
| Gallery | 5 body views from a 5 s turn burst + 3 face views, quality-gated, **gated EMA** (only on unambiguous matches) | 0 ms | fixes the single-sample noise floor |
| Face | InsightFace `buffalo_s`, det_size 640, ≥80 px, 5 Hz, override at 0.45 | ~15–20 ms @5 Hz | the only cue that survives identical uniforms |
| Pose | YOLO11s-pose, 5 Hz, wave + facing + visibility gate | ~5 ms @5 Hz | scripted recovery, enrolment gates |
| Decision | per-modality calibration → **logistic P(same)** on [osnet, face, Δheight, Δbearing, dt]; accept ≥0.9, reject ≤0.1, **ambiguous in between → stop & look** | 0 ms | one scalar over three fusion formulas is uncalibratable |
| Geometry | intrinsics → bearing; L2 LiDAR/leg track → range; gate re-ID by bearing, not pixels | ~0 ms | needed for servoing anyway |
| Runtime | TRT engines only, no resident PyTorch | — | 2–4× |

**Expected on Orin NX 8 GB (720p, YOLO11s):** 20–25 FPS pipeline, ~15–20 FPS with face+pose at 5 Hz; ~3.2–4.2 GB resident; glass-to-glass still 100–300 ms because of MJPEG. The MJPEG latency, not the model, is what limits your control bandwidth — so the follower must use prediction and 0.5–1.0 m/s, as report §8 says.

---

## 5. How much of "poor confidence" is what?

These are engineering estimates to be replaced by measurement (see §6). They are ordered by how much of the *observed* "score hovers around 0.5 and I don't trust it" they explain.

| Cause | Share | Why | Evidence |
|---|---|---|---|
| **Model choice** (x0.25, MSMT17 zero-shot, open-set vs closed-set gap) | **~30%** | 59.9 R1 closed-set; open-set single-sample verification is strictly harder. x1.0-AIN → 70.1 | report §4.1 |
| **Enrollment quality** (1 frame, 1 view, no gate, frozen) | **~25%** | Reference noise dominates when the query is clean; classic single-sample ReID failure; RPF papers specifically argue for adaptation | [R5]; report §4.2 |
| **Cropping / resolution** (640 downscale, occluded boxes, face at 30 px) | **~20%** | A 26–40 px torso upsampled 5× is not a person descriptor; face path yields nothing | pipeline.py:322-377; reid.py:87,194 |
| **Thresholds / calibration** (0.55/0.45 inside the overlap; one scalar for 3 formulas) | **~15%** | Makes the system *simultaneously* false-reject and false-accept, which reads as "unreliable" | reid.py:329-339, 445-448; report §4.1 |
| **No gallery / no multi-view / no impostor stats** | **~10%** | You cannot compute a likelihood without a different-class distribution | report §4.2 |
| **HSV descriptor overweighted / over-smoothed** | **~0-5%** | Mostly a constant offset; actively harmful in identical shirts | reid.py:104 |

Note the interaction: model choice and enrollment multiply. A weak embedding of a noisy reference is worse than either alone, which is why the score sits near the overlap boundary rather than cleanly failing.

### What to fix, in strict order

**Zeroth (2 days): instrument and calibrate.** Log a JSONL line per frame with `track_id, hsv, osnet, face, pos, height, decision, gt` and harvest 200 same-person / 200 different-person pairs from recorded clips across distance bands. Compute ROC/AUC per modality. **You will probably discover the task is non-separable at your current thresholds — that is the finding, and it re-ranks everything below.** Do not skip this because it feels like overhead; it is the only thing that stops the next three weeks being guesswork.

**First (1 day): the free wins.** (a) crop from full-res; (b) BoT-SORT with sparseOptFlow; (c) batch embeddings, one forward per frame; (d) `use_osnet=True` by default; (e) fix `det_size` and the face crop; (f) replace the scalar threshold with per-modality z-scores. Zero new dependencies, expected +10–20 target-tracking points.

**Second (3 days): enrolment and gallery.** 5 s burst with "turn slowly", quality gates (height, aspect, Laplacian, keypoints, truncation, conf), 5 body + 3 face vectors, matching = max over gallery (or mean of top-2), gated EMA only when the match beats the runner-up by a wide margin and geometry agrees. This is where most of the remaining gap lives.

**Third (3 days): x1.0-AIN + TRT + decision layer.** OSNet-AIN x1.0 batched TRT; logistic fusion with calibrated accept/reject/ambiguous; stop-and-look on ambiguous; spatial/bearing gate in re-ID.

**Fourth (2 days): fallback and geometry.** Pose + wave after 8–10 s; bearing output; height/range consistency as a *gate*; fix the switch-guard inversion and the 0.5 s exclusion.

---

## 6. The evaluation you are missing

Goal: stop guessing from screenshots. Everything runs **offline on recorded video**, deterministically, on both laptop and Orin.

### 6.1 Data — 7 scripted clips, ~10 minutes total
Record at 720p30 from the actual phone, in arena-like lighting, with team members. One pair **must** wear identical shirts.

| Clip | Scenario | Duration | What it stresses |
|---|---|---|---|
| C1 | 2-person crossing, 3 crossings, both directions | 60 s | tracker ID switch |
| C2 | 3-person merge, one lookalike in same shirt | 90 s | appearance ambiguity |
| C3 | Occlusion behind pillar/person for 1–3 s | 60 s | grace period, re-acquisition |
| C4 | Target exits frame 5 s, re-enters from a different bearing | 90 s | true Re-ID (the actual task) |
| C5 | Target walks away, turns around, walks back | 60 s | view change / back-to-front |
| C6 | Camera pans 90° away and back (or robot rotates) | 60 s | CMC, motion prior validity |
| C7 | Distractor-only: 3 people, none enrolled, 5 min | 300 s | **false-accept rate — safety metric** |

Annotate: all persons in MOT format for C1–C2 (enables IDF1/HOTA); target-only per frame (a single ID column) for C3–C7. CVAT, ~2 hours of work.

### 6.2 Metrics (exactly these, no others)
1. **Target Tracking Rate (TTR)** — fraction of frames where the currently-locked box has IoU ≥ 0.5 with the GT target. Primary. Simple, unambiguous, and the one number that matches "did it follow the right person".
2. **Target ID switches** — count of frames where the lock moves to a different GT identity. Target: 0 on C1/C2.
3. **Re-ID rank-1 / rank-5** — at each re-entry event, does the gallery rank the true person first? Report by distance band (2/4/6 m) and by view (front/back/side). This is the number that answers "is the descriptor any good".
4. **False Accept Rate (FAR)** — on C7 (distractor-only), fraction of frames where anything is locked. **Must be 0.** Treat any nonzero value as a release blocker; a confident wrong lock is worse than a loss.
5. **Time-to-reacquire** (s, p50/p95) after each loss event in C3/C4.
6. **Latency**: glass-to-glass (phone slow-mo), and p50/p95 for detect, track, embed, total.
7. **FPS + RSS + `tegrastats` power/thermal**, 30-min soak.
8. **Calibration**: AUC and **TPR @ FPR = 1%** per modality configuration, on the 200/200 pair set. Report the score distribution overlap, not just a threshold.

### 6.3 Ablations — one variable at a time, 8 configs × 6 clips
`HSV only` → `+OSNet x0.25` → `+OSNet-AIN x1.0` → `+full-res crops` → `+BoT-SORT` → `+gallery(5)` → `+face` → `full`. Table with TTR / IDSW / rank-1 / FAR / FPS per row. This table is your TDP figure and your only defence against "it looked better in the demo".

### 6.4 Harness shape
```
eval/
  clips/            C1..C7.mp4 + gt/C1.txt (MOT) or target.csv
  pairs/            same/*.npy, diff/*.npy  (2048-d? no — store crop paths, embeddings cached)
  run_eval.py       --config cfg.yaml --clips ... --out results/name.json
  calibrate.py      --pairs pairs/ --out thresholds.json   (ROC per modality)
  report.py         results/*.json -> markdown table
```
Rules: deterministic (fixed seeds, no `persist` leakage between clips, new tracker per clip), JSON per run, one markdown summary, runs on CPU in < 15 min for the full sweep. Add `--record-scores` to the live pipeline so real runs produce the same schema.

### 6.5 Acceptance gates before the robot moves
- TTR ≥ 0.90 on C1, ≥ 0.80 on C2, ≥ 0.75 on C5.
- 0 target ID switches on C1/C2; 0 false locks on C7.
- rank-1 ≥ 0.85 on C4 at 4 m (front + back).
- re-acquire p50 ≤ 2.5 s, p95 ≤ 5 s.
- p95 end-to-end ≤ 120 ms compute at ≥ 20 FPS; RSS < 5.5 GB; no thermal throttle after 30 min.

If any gate fails, you do not have a follower — you have a demo.

---

## 7. Two-week plan for the 8 GB Orin NX

Assumes one person, ~6 h/day, and that the phone stream + web UI + tests already work (they do).

### Week 1 — make the data path correct and measurable

**Day 1 — Engines and an honest baseline.**
Export on the Orin: `yolo11s` (person-only if fine-tuned, else COCO) 640 FP16; `osnet_ain_x1_0_msmt17` 256×128 FP16; SCRFD-10GF + ArcFace. Record `trtexec --loadEngine` latency for each and `jtop` RSS. Replace `model.track()` with explicit `detect → tracker.update()` so you control batching and see unmatched tracks. **Keep:** sources, webui, TargetManager shell, tests. **Delete:** torch from the runtime path.
*Deliverable:* latency table + memory footprint.

**Day 2 — Evaluation harness + annotation.**
`eval/` skeleton, C1/C2 annotated in MOT, C7 recorded, `run_eval.py`, `report.py`. Add score logging to the live pipeline. First baseline number for the *current* stack (expect TTR ~0.5–0.6 on C2; that is the point).
*Deliverable:* one table you can re-run.

**Day 3 — Free wins.**
Full-res crops (detect on 640, crop on 1280); batched embeddings (single forward for ≤8 crops, every 3rd frame while LOST); BoT-SORT + `sparseOptFlow`; `use_osnet=True` default; fix `det_size=640` and the face crop; fix `_check_switch` to require spatial implausibility; exclusion window 0.5 s → 3 s keyed to position.
*Deliverable:* re-run eval; expect +10–20 TTR points.

**Day 4 — Calibration.**
Harvest 200/200 pairs from C1–C6 (front/back/side × 2/4/6 m). Fit per-modality ROC. Replace the single scalar with `P(same)` logistic on [osnet, face, Δheight, Δbearing, dt]. Set accept/reject from the ROC at FPR = 1%, ambiguous between.
*Deliverable:* `thresholds.json` + ROC plots. **This is the day that tells you whether to keep OSNet at all.**

**Day 5 — Enrolment burst + gallery.**
5 s capture, "stand 2 m away and turn slowly", quality gates, 5 body + 3 face vectors, max-over-gallery matching, gated EMA. Re-run eval.
*Deliverable:* gallery-vs-single-sample delta, measured.

### Week 2 — robustify, then freeze

**Day 6–7 — Ambiguity and geometry.**
"Ambiguous → stop the base, keep looking" state; bearing output from intrinsics; bearing gate on re-ID instead of the image-space Gaussian score; height/range consistency as a gate; fix re-ID candidate policy (only new/unconfirmed tracks, batched, every 3rd frame).
*Deliverable:* C6 (pan) TTR recovered; no oscillation on C2.

**Day 8 — Pose + wave fallback.**
YOLO11s-pose at 5 Hz; wave detection; "please wave" prompt after 8–10 s LOST; abort/re-enrol after 30 s; "facing me" check. Use keypoints for the enrolment quality gate.
*Deliverable:* a scripted recovery that works on video.

**Day 9 — Ablations on the Orin.**
8 configs × 6 clips. Tune `botsort.yaml` on C1/C2. Try TrackTrack and (if the export works) YOLO26n as two extra rows. Pick the final stack from the table, not from taste.
*Deliverable:* final results table + chosen config checked into `eval/configs/`.

**Day 10 — Soak and freeze.**
30-min run, `tegrastats` thermal/power, RSS, latency percentiles, reconnect test, gallery persistence. Write a one-page results summary. **Freeze the perception stack** and hand `/api/status` + bearing to the follower team.

### Expected numbers (to be replaced by measurement)
| Item | Expectation on Orin NX 8 GB |
|---|---|
| YOLO11s 640 FP16 TRT | ~9.5 ms |
| BoT-SORT (GMC) | ~2–4 ms |
| OSNet-AIN x1.0, batch 4, TRT | ~2–3 ms per batch |
| SCRFD+ArcFace @ 5 Hz | ~15–20 ms amortised ~3–4 ms |
| Pose @ 5 Hz | ~5 ms amortised ~1 ms |
| JPEG encode 720p + overlay | ~4–6 ms |
| **Pipeline** | **20–25 FPS** (15–20 with face+pose) |
| **RSS** | **3.2–4.2 GB** (no resident PyTorch) |
| Glass-to-glass | 100–300 ms, dominated by MJPEG |

### What to keep / replace / defer
**Keep:** `sources.py`, `webui.py`, bounded frame slot, `TargetManager` state machine, tests, status JSON, resource caps, click-to-enrol.
**Replace:** ByteTrack → BoT-SORT; OSNet x0.25 → AIN x1.0; 640 crops → full-res crops; per-candidate embedding → batched; frozen single signature → gated 5-view gallery; scalar threshold → calibrated `P(same)`; image-space position score → bearing gate; silent LOST → stop/wave/abort.
**Defer (do not do in 2 weeks):** FastReID/CLIP-ReID, online continual learning [R5] (correct but a research project), gait, map-frame SLAM tracking, multi-camera. Note them in the TDP as future work; the 2-week win is calibration + gallery + CMC + full-res.

---

## 8. One-paragraph answer to "why is confidence poor?"

Because you are computing a 0.2 M-parameter, MSMT17-trained embedding on a 26–40 px torso crop taken from a 640-wide frame, comparing it to a single, possibly blurry, single-view reference captured on a click, and then applying a 0.55 threshold that the prior research already documents as sitting inside the same-person/different-person overlap for exactly this model. The tracker underneath is the one tracker in the zoo without camera-motion compensation, so it manufactures the ID switches the appearance stage is then asked to repair; the repair logic can drop a correct lock on appearance alone and re-admit the impostor 0.5 s later; and there is no gallery, no face (the crop and detector size make it impossible), no ambiguity state, and no measurement. Every one of those is fixable in two weeks, and none of the fixes is "a bigger model" — though moving from x0.25 to x1.0-AIN is free and you should do it anyway.

---

### References

1. Memmesheimer et al., *RoboCup@Home 2024 OPL Winner NimbRo*, arXiv:2412.14989 — https://arxiv.org/abs/2412.14989
2. UT Austin Villa@Home 2025 TDP — https://www.cs.utexas.edu/~AustinVilla/athome/UT_Austin_Villa_Home_2025_Team_Description_Paper.pdf
3. Prior internal research: `research/robocup_home_person_reid.md` (§2.3, §3.1–3.3, §4.1–4.3, §5, §6, §7.2–7.3, §8)
4. **[R1]** Roboflow Trackers benchmark — https://trackers.roboflow.com/latest/evaluations/results
5. **[R2]** Ultralytics Academy, tracker lesson — https://academy.ultralytics.com/courses/yolo-in-production/tracking-with-bytetrack-and-botsort
6. **[R3]** Shim et al., TrackTrack, CVPR 2025 — https://openaccess.thecvf.com/content/CVPR2025/papers/Shim_Focusing_on_Tracks_for_Online_Multi-Object_Tracking_CVPR_2025_paper.pdf
7. **[R4]** Maslim et al., camera–2D LiDAR fusion for person following, 2025 — https://pubmed.ncbi.nlm.nih.gov/40644251/
8. **[R5]** Ye et al., ReID for RPF with online continual learning, RA-L 2024 — https://arxiv.org/abs/2309.11727
9. **[R6]** Follow-Bench 2.0, 2026 — https://arxiv.org/abs/2611.32579
10. **[R7]** TPT-Bench, IJRR 2026 — https://journals.sagepub.com/doi/10.1177/02783649261447308
11. **[R8]** Ultralytics YOLO26 docs — https://docs.ultralytics.com/models/yolo26/ ; comparison — https://docs.ultralytics.com/compare/yolo26-vs-yolo11
12. **[R9]** OSNet ONNX latency — https://blog.aicu.life/posts/osnet-reid-python-onnx-cpu-benchmark
13. Zhang et al., ByteTrack — https://arxiv.org/abs/2110.06864 ; Aharon et al., BoT-SORT — https://arxiv.org/abs/2206.14651
14. InsightFace model zoo — https://github.com/deepinsight/insightface/tree/master/model_zoo
