"""Sensor emulation: RGB-D person detector/tracker and 360 deg LiDAR.

The camera part deliberately mirrors the structure of ``person_follow``:
a motion-only IoU tracker plus a target manager with a short lost grace and
a re-ID stage.  Appearance is emulated by a stable per-person signature id
(no ML model); the tracker itself can still swap IDs when boxes cross, which
is the failure mode the target manager has to undo.
"""

from __future__ import annotations

import math
import random
import threading
import time

from .geometry import (TAU, bbox_iou, clamp, front_min, lidar_scan, wrap)

DETECTOR_BACKEND = "sim"
TRACKER_NAME = "sim-iou"
TARGET_LOST_GRACE_S = 0.35      # mirrors person_follow target_lost_grace_s
TRACK_MAX_AGE_S = 1.5           # mirrors person_follow IoUTracker max_age_s
TRACK_IOU = 0.30
TRACK_MIN_HITS = 2
SIM_THRESHOLD = 0.55
REID_MATCH_SIM = 0.86
WRONG_ID_SIM = 0.21
SWITCH_FRAMES = 3
REID_FRAMES = 3


class SimTrack:
    __slots__ = ("tid", "bbox", "score", "pid", "hits", "confirmed",
                 "tsu", "last_update", "vx", "vy", "last_distance")

    def __init__(self, tid, bbox, score, pid, now, distance):
        self.tid = int(tid)
        self.bbox = list(bbox)
        self.score = float(score)
        self.pid = int(pid)
        self.hits = 1
        self.confirmed = TRACK_MIN_HITS <= 1
        self.tsu = 0
        self.last_update = now
        self.vx = 0.0
        self.vy = 0.0
        self.last_distance = float(distance)

    def predicted(self, now: float):
        dt = clamp(now - self.last_update, 0.0, 0.5)
        return [self.bbox[0] + self.vx * dt, self.bbox[1] + self.vy * dt,
                self.bbox[2] + self.vx * dt, self.bbox[3] + self.vy * dt]

    def as_list(self):
        return [round(v, 1) for v in self.bbox]

    def status_dict(self, now: float, is_target: bool = False):
        return {
            "id": self.tid,
            "bbox": self.as_list(),
            "score": round(self.score, 3),
            "label": "person",
            "confirmed": bool(self.confirmed),
            "fresh": self.tsu == 0,
            "stale_s": round(max(0.0, now - self.last_update), 3),
            "is_target": bool(is_target),
        }


class SimTargetManager:
    def __init__(self):
        self.state = "none"
        self.sig_pid: int | None = None
        self.track_id: int | None = None
        self.last_track_id: int | None = None
        self.enrolled_at: float | None = None
        self.lost_since: float | None = None
        self.last_seen: float | None = None
        self.similarity: float | None = None
        self.last_similarity: float | None = None
        self.reid_count = 0
        self.best_reid_score: float | None = None
        self._guard = 0
        self._wrong = 0
        self._cand_id = None
        self._cand_hits = 0
        self._exclude_id = None
        self._exclude_until = 0.0

    # -- enrollment ------------------------------------------------------
    def enroll_track(self, tid: int, tracks, now: float) -> dict:
        tr = next((t for t in tracks
                   if t.tid == int(tid) and t.confirmed and t.tsu == 0), None)
        if tr is None:
            return {"ok": False, "error": f"track {tid} is not currently visible"}
        return self._enroll(tr, now)

    def enroll_at(self, x: float, y: float, tracks, now: float) -> dict:
        cands = [t for t in tracks if t.confirmed and t.tsu == 0]
        hit = None
        for t in cands:
            if t.bbox[0] <= x <= t.bbox[2] and t.bbox[1] <= y <= t.bbox[3]:
                hit = t
                break
        if hit is None:
            def cdist(t):
                cx = (t.bbox[0] + t.bbox[2]) * 0.5
                cy = (t.bbox[1] + t.bbox[3]) * 0.5
                return math.hypot(cx - x, cy - y)
            near = sorted(cands, key=cdist)
            if near and cdist(near[0]) <= 60.0:
                hit = near[0]
        if hit is None:
            return {"ok": False, "error": "no person at click"}
        return self._enroll(hit, now)

    def follow_nearest(self, tracks, now: float) -> dict:
        cands = [t for t in tracks if t.confirmed and t.tsu == 0]
        if not cands:
            return {"ok": False, "error": "no people detected - stand in view"}
        best = max(cands, key=lambda t: t.score)
        return self._enroll(best, now)

    def _enroll(self, tr: SimTrack, now: float) -> dict:
        self.state = "acquired"
        self.sig_pid = tr.pid
        self.track_id = tr.tid
        self.last_track_id = tr.tid
        self.enrolled_at = now
        self.lost_since = None
        self.last_seen = now
        self.similarity = 1.0
        self.last_similarity = 1.0
        self.best_reid_score = None
        self.reid_count = 0
        self._guard = 0
        self._wrong = 0
        self._cand_id = None
        self._cand_hits = 0
        self._exclude_id = None
        return {"ok": True, "track_id": tr.tid, "label": "person",
                "modalities": ["sim-appearance"],
                "bbox": tr.as_list()}

    def clear(self) -> dict:
        self.__init__()
        return {"ok": True, "state": "none"}

    # -- per-frame update ------------------------------------------------
    def update(self, tracks, now: float) -> None:
        if self.sig_pid is None or self.state == "none":
            return
        if self.state == "acquired":
            tr = next((t for t in tracks if t.tid == self.track_id), None)
            if tr is None:
                if self.last_seen is not None and now - self.last_seen > TARGET_LOST_GRACE_S:
                    self._mark_lost(now)
                return
            if tr.tsu > 0:
                if self.last_seen is not None and now - self.last_seen > TARGET_LOST_GRACE_S:
                    self._mark_lost(now)
                return
            # Appearance check (motion-only tracker may have swapped IDs).
            if tr.pid != self.sig_pid:
                self._wrong += 1
                if self._wrong >= SWITCH_FRAMES:
                    self._mark_lost(now)
                return
            self._wrong = 0
            self._guard = 0
            self.last_seen = now
            self.similarity = 1.0
            self.last_similarity = 1.0
            return
        # lost -> re-ID by signature
        cands = [t for t in tracks
                 if t.confirmed and t.tsu == 0 and t.pid == self.sig_pid
                 and (t.tid != self._exclude_id or now >= self._exclude_until)]
        cands.sort(key=lambda t: t.score, reverse=True)
        if not cands:
            self._cand_id = None
            self._cand_hits = 0
            return
        cand = cands[0]
        if cand.tid == self._cand_id:
            self._cand_hits += 1
        else:
            self._cand_id, self._cand_hits = cand.tid, 1
        if self._cand_hits >= REID_FRAMES:
            self.state = "acquired"
            self.track_id = cand.tid
            self.last_track_id = cand.tid
            self.lost_since = None
            self.last_seen = now
            self.similarity = REID_MATCH_SIM
            self.last_similarity = REID_MATCH_SIM
            self.best_reid_score = REID_MATCH_SIM
            self.reid_count += 1
            self._cand_id = None
            self._cand_hits = 0
            self._wrong = 0

    def _mark_lost(self, now: float) -> None:
        if self.state != "acquired":
            return
        self.state = "lost"
        self.lost_since = now
        self.last_track_id = self.track_id
        if self.track_id is not None:
            self._exclude_id = self.track_id
            self._exclude_until = now + 0.5
        self.track_id = None
        self.similarity = None
        self._guard = 0
        self._wrong = 0
        self._cand_id = None
        self._cand_hits = 0

    # -- status ----------------------------------------------------------
    def snapshot(self, now: float, tracks) -> dict:
        tr = None
        if self.track_id is not None:
            tr = next((t for t in tracks if t.tid == self.track_id), None)
        bbox = tr.as_list() if (tr is not None and self.state == "acquired") else None
        distance = tr.last_distance if (tr is not None and self.state == "acquired") else None
        lost_seconds = ((now - self.lost_since)
                        if (self.state == "lost" and self.lost_since) else 0.0)
        enrolled_seconds = ((now - self.enrolled_at)
                            if (self.enrolled_at and self.state == "acquired") else 0.0)
        return {
            "state": self.state,
            "track_id": self.track_id,
            "last_track_id": self.last_track_id,
            "similarity": round(self.similarity, 3) if self.similarity else None,
            "last_similarity": round(self.last_similarity, 3) if self.last_similarity else None,
            "lost_seconds": round(max(0.0, lost_seconds), 2),
            "enrolled_seconds": round(max(0.0, enrolled_seconds), 1),
            "reid_count": self.reid_count,
            "best_reid_score": round(self.best_reid_score, 3) if self.best_reid_score else None,
            "threshold": SIM_THRESHOLD,
            "modalities": ["sim-appearance"],
            "parts": {},
            "bbox": bbox,
            "distance_m": round(distance, 2) if distance is not None else None,
            "depth": ({"center_m": round(distance, 2)}
                      if distance is not None else None),
        }


class SimCamera:
    """Emulated D435 + detector + tracker + target manager."""

    def __init__(self, world):
        self.world = world
        self.lock = threading.RLock()
        self.tracks: list[SimTrack] = []
        self.next_tid = 1
        self.target = SimTargetManager()
        self.frames = 0
        self.started_at = time.monotonic()
        self._frame_times: list[float] = []
        self.last_ratio: float | None = None
        self.last_target_bbox = None
        self.last_visible_pids: list[int] = []
        self.last_update = 0.0

    # -- called by the capture thread -----------------------------------
    def tick(self, now: float) -> None:
        with self.lock:
            vis = []
            for p in self.world.persons:
                if not p.active(self.world.t):
                    continue
                if not self.world.camera_visible(p, self.world.t):
                    continue
                prj = self.world.project(p)
                if prj is None:
                    continue
                vis.append((p, prj))
            dets = [(list(prj["bbox"]), p.score, p.pid, prj["range"]) for p, prj in vis]
            self._update_tracker(dets, now)
            self.target.update(self.tracks, now)
            self.last_visible_pids = [p.pid for p, _ in vis]
            self.frames += 1
            self.last_update = now
            self._frame_times.append(now)
            if len(self._frame_times) > 90:
                del self._frame_times[:-90]
            tr = next((t for t in self.tracks
                       if t.tid == self.target.track_id), None)
            if tr is not None:
                # ratio is what the approved policy consumes
                self.last_ratio = (tr.bbox[3] - tr.bbox[1]) / 480.0
            else:
                self.last_ratio = None

    def _update_tracker(self, dets, now: float) -> None:
        for tr in self.tracks:
            tr.tsu += 1
            pred = tr.predicted(now)
            tr.bbox = [clamp(pred[0], 0, 639), clamp(pred[1], 0, 479),
                       clamp(pred[2], 0, 639), clamp(pred[3], 0, 479)]
        pairs = []
        for ti, tr in enumerate(self.tracks):
            for di, (bbox, _score, _pid, _rng) in enumerate(dets):
                score = bbox_iou(tr.bbox, bbox)
                if score >= TRACK_IOU:
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)
        mt, md = set(), set()
        for _score, ti, di in pairs:
            if ti in mt or di in md:
                continue
            mt.add(ti)
            md.add(di)
            tr = self.tracks[ti]
            bbox, score, pid, rng = dets[di]
            dt = clamp(now - tr.last_update, 1e-3, 0.5)
            cx = (bbox[0] + bbox[2]) * 0.5
            cy = (bbox[1] + bbox[3]) * 0.5
            ox = (tr.bbox[0] + tr.bbox[2]) * 0.5
            oy = (tr.bbox[1] + tr.bbox[3]) * 0.5
            tr.vx = 0.5 * tr.vx + 0.5 * (cx - ox) / dt
            tr.vy = 0.5 * tr.vy + 0.5 * (cy - oy) / dt
            tr.bbox = list(bbox)
            tr.score = score
            tr.pid = pid
            tr.last_distance = rng
            tr.hits += 1
            tr.tsu = 0
            tr.last_update = now
            if tr.hits >= TRACK_MIN_HITS:
                tr.confirmed = True
        new_ids = set()
        for di, (bbox, score, pid, rng) in enumerate(dets):
            if di in md:
                continue
            if len(self.tracks) >= 64:
                break
            tr = SimTrack(self.next_tid, bbox, score, pid, now, rng)
            new_ids.add(tr.tid)
            self.tracks.append(tr)
            self.next_tid += 1
        # expire stale tracks
        alive = []
        for tr in self.tracks:
            if tr.tsu == 0 or tr.tid in new_ids:
                alive.append(tr)
            elif now - tr.last_update <= TRACK_MAX_AGE_S:
                alive.append(tr)
        self.tracks = alive[:64]

    # -- public mock-API operations -------------------------------------
    def status(self, now: float, px_fps: float) -> dict:
        with self.lock:
            snap = self.target.snapshot(now, self.tracks)
            dets = [t.status_dict(now, is_target=(t.tid == self.target.track_id))
                    for t in self.tracks]
            fps = 0.0
            if len(self._frame_times) >= 2:
                span = self._frame_times[-1] - self._frame_times[0]
                if span > 1e-6:
                    fps = (len(self._frame_times) - 1) / span
            frames = self.frames
            last_update = self.last_update
            ratio = self.last_ratio
        return {
            "ok": True,
            "time": round(time.time(), 3),
            "uptime_s": round(now - self.started_at, 1),
            "source": {
                "kind": "realsense",
                "describe": "RealSense D435 (simulated) 640x480@30",
                "connected": True,
                "frames": frames,
                "frame_size": [640, 480],
                "reconnects": 0,
                "last_error": None,
                "spec": {
                    "kind": "realsense", "url": "", "index": 0, "path": "",
                    "loop": False, "test_cycle": 0.0,
                    "rs_width": 640, "rs_height": 480, "rs_fps": 30,
                    "rs_depth": True, "rs_serial": "SIM-D435",
                },
                "pending": None,
            },
            "pipeline": {
                "fps": round(fps, 2),
                "frames_processed": frames,
                "frame_size": [640, 480],
                "stale": (now - last_update) > 0.5,
                "last_error": None,
                "detector": {"backend": DETECTOR_BACKEND,
                             "detail": "pinhole D435 + scripted people",
                             "native_tracking": False},
                "tracker": TRACKER_NAME,
                "process_ms": 0.8,
            },
            "target": snap,
            "appearance": {"modalities": ["sim-appearance"],
                           "notes": ["signature = stable per-person id"]},
            "detections": dets,
            "settings": {
                "similarity_threshold": SIM_THRESHOLD,
                "appearance_floor": 0.35,
                "conf": 0.35,
                "max_proc_fps": px_fps,
                "jpeg_quality": 80,
                "click_max_dist_px": 60,
                "use_osnet": False,
                "use_face": False,
            },
            "stream": {"frames_published": frames,
                       "last_frame_age_s": round(max(0.0, now - last_update), 3)},
            "sim_ratio": round(ratio, 4) if ratio is not None else None,
        }

    def target_bbox_ratio(self) -> float | None:
        with self.lock:
            return self.last_ratio

    def fps(self) -> float:
        with self.lock:
            if len(self._frame_times) < 2:
                return 0.0
            span = self._frame_times[-1] - self._frame_times[0]
            return (len(self._frame_times) - 1) / span if span > 1e-6 else 0.0

    def metrics_view(self) -> dict:
        with self.lock:
            state = self.target.state
            tr = next((t for t in self.tracks if t.tid == self.target.track_id), None)
            ratio = None
            if tr is not None and state == "acquired":
                ratio = (tr.bbox[3] - tr.bbox[1]) / 480.0
            return {
                "state": state,
                "track_id": self.target.track_id,
                "last_track_id": self.target.last_track_id,
                "ratio": ratio,
                "pid": tr.pid if (tr is not None and state == "acquired") else None,
                "bbox": tr.as_list() if (tr is not None and state == "acquired") else None,
                "distance_m": tr.last_distance if (tr is not None and state == "acquired") else None,
            }

    def true_target_pid(self) -> int | None:
        """Ground truth lookup for metrics only (never exposed on the wire)."""
        with self.lock:
            tr = next((t for t in self.tracks if t.tid == self.target.track_id), None)
            if tr is None or self.target.state != "acquired":
                return None
            return tr.pid

    def target_estimate(self):
        """Camera-only world estimate: bbox bearing + depth range."""
        with self.lock:
            snap = self.target.snapshot(time.monotonic(), self.tracks)
            tr = next((t for t in self.tracks if t.tid == self.target.track_id), None)
        if snap["state"] != "acquired" or tr is None or snap["distance_m"] is None:
            return None
        cx = (tr.bbox[0] + tr.bbox[2]) * 0.5
        from .geometry import CX, FOCAL
        bearing = math.atan((CX - cx) / FOCAL)
        a = self.world.rover.theta + bearing
        rng = snap["distance_m"]
        return {
            "x": self.world.rover.x + rng * math.cos(a),
            "y": self.world.rover.y + rng * math.sin(a),
            "bearing": bearing, "range": rng,
        }


class LidarSensor:
    def __init__(self, world, seed: int = 7, hz: float = 15.0):
        self.world = world
        self.seed = int(seed)
        self.hz = float(hz)
        self.seq = 0
        self.ranges: list[float] = []
        self.points = 0
        self.t = 0.0
        self.lock = threading.RLock()
        self.started_at = time.monotonic()
        self._times: list[float] = []

    def update(self, t: float, now: float) -> None:
        rng = random.Random((self.seed * 1_000_003) ^ (self.seq + 1))
        ranges = lidar_scan(self.world, t, 360, rng=rng,
                            noise_base=0.010, noise_rel=0.002,
                            range_min=0.20, range_max=8.0)
        with self.lock:
            self.ranges = ranges
            self.seq += 1
            self.points = sum(1 for r in ranges if r > 0)
            self.t = t
            self._times.append(now)
            if len(self._times) > 30:
                del self._times[:-30]

    def scan(self) -> dict:
        with self.lock:
            return {
                "seq": self.seq,
                "angle_min": -math.pi,
                "angle_increment": TAU / 360.0,
                "range_min": 0.20,
                "range_max": 8.0,
                "z_min": -0.2,
                "z_max": 2.0,
                "ranges": list(self.ranges),
            }

    def info(self) -> dict:
        with self.lock:
            hz = 0.0
            if len(self._times) >= 2:
                span = self._times[-1] - self._times[0]
                if span > 1e-6:
                    hz = (len(self._times) - 1) / span
            return {"seq": self.seq, "points": self.points,
                    "hz": round(hz, 1), "source": "sim", "leveled": False,
                    "calibrated": True, "level_frozen": False,
                    "roll_deg": 0.0, "pitch_deg": 0.0,
                    "z_min": -0.2, "z_max": 2.0, "max_range": 8.0}

    def front(self) -> float | None:
        with self.lock:
            return front_min(self.ranges)

    def xyz_bytes(self) -> bytes:
        import struct
        with self.lock:
            ranges = list(self.ranges)
        out = bytearray()
        inc = TAU / 360.0
        for i, r in enumerate(ranges):
            if r <= 0:
                continue
            a = -math.pi + i * inc
            out += struct.pack("<ffff", r * math.cos(a), r * math.sin(a),
                               0.0, 100.0)
        return bytes(out)

    def rate_hz(self) -> float:
        with self.lock:
            if len(self._times) < 2:
                return 0.0
            span = self._times[-1] - self._times[0]
            return (len(self._times) - 1) / span if span > 1e-6 else 0.0
