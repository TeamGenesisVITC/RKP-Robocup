"""Fusion state machine: camera identity + LiDAR anti-occlusion.

One tick consumes the latest camera status and LiDAR scan snapshots, builds a
fused target, and updates the maintain-distance controller.  It never blocks on
the network: pollers deposit snapshots, the engine tick reads them.
"""

from __future__ import annotations

import copy
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from .controller import FusionController, ratio_from_distance
from .extrinsics import Extrinsics
from .geometry import (
    ScanView,
    associate_camera,
    bearing_from_px,
    camera_bearing_range,
    cluster_scan,
    cluster_to_camera,
    ex_from_bearing,
    front_clearance,
    wrap180,
)


def _num(value, default=None):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _round(value, nd=2):
    return None if value is None else round(float(value), nd)


@dataclass
class FusionConfig:
    hfov_deg: float = 69.4
    bbox_k: float = 1.1
    assoc_gate_deg: float = 25.0
    assoc_gate_m: float = 1.2
    occlusion_timeout_s: float = 3.0
    occl_widen_deg_s: float = 10.0
    occl_max_half_deg: float = 55.0
    occl_range_widen_m_s: float = 0.5
    occl_max_range_gate_m: float = 3.0
    front_sector_deg: float = 30.0
    cluster_gap_deg: float = 5.0
    cluster_jump_m: float = 0.75
    cluster_max_span_deg: float = 20.0
    min_cluster_points: int = 3
    stale_after_s: float = 0.50

    def as_dict(self) -> dict:
        return {
            "hfov_deg": self.hfov_deg,
            "bbox_k": self.bbox_k,
            "assoc_gate_deg": self.assoc_gate_deg,
            "assoc_gate_m": self.assoc_gate_m,
            "occlusion_timeout_s": self.occlusion_timeout_s,
            "front_sector_deg": self.front_sector_deg,
            "cluster_gap_deg": self.cluster_gap_deg,
            "cluster_jump_m": self.cluster_jump_m,
            "cluster_max_span_deg": self.cluster_max_span_deg,
            "min_cluster_points": self.min_cluster_points,
            "stale_after_s": self.stale_after_s,
        }


@dataclass
class _Snapshot:
    payload: dict | None = None
    t: float | None = None
    error: str | None = None
    url: str | None = None
    extra: dict | None = None


class FusionEngine:
    def __init__(self, cfg: FusionConfig, extras: Extrinsics,
                 controller: FusionController, clock=time.monotonic):
        self.cfg = cfg
        self.extrinsics = extras
        self.controller = controller
        self.clock = clock
        self._lock = threading.RLock()
        self._camera = _Snapshot()
        self._lidar = _Snapshot()
        self._last_scan_payload: dict | None = None
        self._last_scan_t: float | None = None
        self._tick_times: deque[float] = deque(maxlen=40)
        self.started_at = clock()
        self._last_tick: float | None = None
        self.state = "LOST"
        self.ever_locked = False
        self.last_cam_t: float | None = None
        self.last_cam_bearing: float | None = None
        self.last_cam_distance: float | None = None
        self.last_cam_distance_src: str | None = None
        self.track_bearing: float | None = None
        self.track_distance: float | None = None
        self.track_metric = False
        self._reason = "starting"
        self._state: dict = {"ok": True, "fusion": {"state": "LOST"}}
        self._build_initial_state()

    # ------------------------------------------------------------------ #
    # snapshot ingestion (called from poller threads)
    # ------------------------------------------------------------------ #
    def ingest_camera(self, payload: dict | None, t: float | None = None,
                      error: str | None = None, url: str | None = None) -> None:
        with self._lock:
            if payload is None and self._camera.payload is not None:
                # Keep the last status for the UI, but mark it stale/errored.
                self._camera.error = error
                self._camera.url = url
                return
            self._camera = _Snapshot(payload=payload,
                                     t=t if t is not None else self.clock(),
                                     error=error, url=url)

    def ingest_lidar(self, scan: dict | None, info: dict | None,
                     t: float | None = None, error: str | None = None,
                     url: str | None = None) -> None:
        with self._lock:
            now = t if t is not None else self.clock()
            if scan is None and self._lidar.payload is not None:
                self._lidar.error = error
                self._lidar.url = url
                return
            self._lidar = _Snapshot(payload=scan, t=now, error=error, url=url,
                                    extra=info or self._lidar.extra or {})
            if scan is not None:
                self._last_scan_payload = scan
                self._last_scan_t = now

    def reset_tracking(self, reason: str = "source changed") -> None:
        """Drop the track when sources change; never mix old/new sensor data."""
        with self._lock:
            self.ever_locked = False
            self.last_cam_t = None
            self.last_cam_bearing = None
            self.last_cam_distance = None
            self.last_cam_distance_src = None
            self.track_bearing = None
            self.track_distance = None
            self.track_metric = False
            self._reason = reason
            self.state = "LOST"
            self.controller.reset()
            self._state = self._build_initial_state()

    def clear_sources(self, reason: str = "source changed") -> None:
        with self._lock:
            self._camera = _Snapshot()
            self._lidar = _Snapshot()
            self._last_scan_payload = None
            self._last_scan_t = None
            self.reset_tracking(reason)

    # ------------------------------------------------------------------ #
    # parsing
    # ------------------------------------------------------------------ #
    def _parse_camera(self, raw: dict | None, t: float | None, now: float,
                      error: str | None) -> dict:
        out = {
            "ok": bool(raw is not None and error is None),
            "fresh": bool(raw is not None and error is None and t is not None
                          and (now - t) <= self.cfg.stale_after_s),
            "age_s": None if t is None else round(max(0.0, now - t), 3),
            "error": error,
            "state": "none",
            "acquired": False,
            "track_id": None,
            "bbox": None,
            "bearing_deg": None,
            "ex": None,
            "ratio": None,
            "distance_m": None,
            "distance_src": None,
            "depth_available": False,
            "frame": None,
            "fps": None,
            "detections": [],
            "source": {},
            "settings": {},
            "pipeline": {},
        }
        if not isinstance(raw, dict):
            return out

        target = raw.get("target") if isinstance(raw.get("target"), dict) else {}
        pipe = raw.get("pipeline") if isinstance(raw.get("pipeline"), dict) else {}
        src = raw.get("source") if isinstance(raw.get("source"), dict) else {}
        out["state"] = str(target.get("state") or "none")
        out["track_id"] = target.get("track_id")
        out["pipeline"] = {
            "fps": _num(pipe.get("fps")),
            "frame_size": pipe.get("frame_size"),
            "detector": (pipe.get("detector") or {}).get("backend")
            if isinstance(pipe.get("detector"), dict) else None,
            "tracker": pipe.get("tracker"),
            "stale": bool(pipe.get("stale")),
        }
        out["fps"] = _num(pipe.get("fps"))
        out["source"] = {
            "kind": src.get("kind"),
            "describe": src.get("describe"),
            "connected": src.get("connected"),
            "depth": bool(src.get("depth")),
            "depth_error": src.get("depth_error"),
        }
        out["settings"] = raw.get("settings") if isinstance(raw.get("settings"), dict) else {}

        fw, fh = 640, 480
        fs = pipe.get("frame_size")
        if isinstance(fs, (list, tuple)) and len(fs) == 2:
            fw, fh = int(_num(fs[0], 640) or 640), int(_num(fs[1], 480) or 480)
        else:
            stream = src.get("stream") if isinstance(src.get("stream"), dict) else {}
            fw = int(_num(stream.get("width"), 640) or 640)
            fh = int(_num(stream.get("height"), 480) or 480)
        out["frame"] = [fw, fh]

        detections = []
        for d in (raw.get("detections") or [])[:20]:
            if not isinstance(d, dict):
                continue
            detections.append({
                "id": d.get("id"),
                "bbox": d.get("bbox"),
                "score": _num(d.get("score")),
                "label": d.get("label"),
                "confirmed": bool(d.get("confirmed")),
                "fresh": bool(d.get("fresh")),
                "is_target": bool(d.get("is_target")),
            })
        out["detections"] = detections

        bbox = target.get("bbox")
        acquired = (out["state"] == "acquired" and isinstance(bbox, (list, tuple))
                    and len(bbox) == 4)
        if acquired:
            try:
                x1, y1, x2, y2 = (float(v) for v in bbox)
            except (TypeError, ValueError):
                acquired = False
        if not acquired:
            out["acquired"] = False
            return out

        w = max(1.0, x2 - x1)
        h = max(0.0, y2 - y1)
        if w <= 0 or h <= 0:
            out["acquired"] = False
            return out

        cx = 0.5 * (x1 + x2)
        bearing = bearing_from_px(cx, fw, self.cfg.hfov_deg)
        ex = max(-1.0, min(1.0, (cx - fw * 0.5) / (fw * 0.5)))
        ratio = h / fh if fh > 0 else 0.0

        depth = target.get("depth") if isinstance(target.get("depth"), dict) else {}
        depth_available = bool(depth.get("available"))
        distance = _num(target.get("distance_m"))
        distance_src = None
        if distance is not None and 0.05 < distance < 25.0:
            distance_src = "depth"
            depth_available = True
        else:
            distance = None
            if ratio > 1e-5:
                est = self.cfg.bbox_k / ratio
                if 0.10 < est < 25.0:
                    distance = est
                    distance_src = "bbox_ratio"
        out.update({
            "acquired": True,
            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "bearing_deg": round(bearing, 3),
            "ex": round(ex, 4),
            "ratio": round(ratio, 4),
            "distance_m": None if distance is None else round(distance, 3),
            "distance_src": distance_src,
            "depth_available": depth_available or distance_src == "depth",
        })
        return out

    def _parse_lidar(self, scan_raw: dict | None, info: dict | None,
                     t: float | None, now: float, error: str | None) -> dict:
        out = {
            "ok": bool(scan_raw is not None and error is None),
            "fresh": bool(scan_raw is not None and error is None and t is not None
                          and (now - t) <= self.cfg.stale_after_s),
            "age_s": None if t is None else round(max(0.0, now - t), 3),
            "error": error,
            "seq": None,
            "hz": None,
            "points": None,
            "clusters": [],
            "front_m": None,
            "front_points": 0,
            "scan": None,
            "source": (info or {}).get("source"),
            "calibrated": (info or {}).get("calibrated"),
            "leveled": (info or {}).get("leveled"),
        }
        if not isinstance(scan_raw, dict):
            return out
        try:
            view = ScanView.from_payload(scan_raw)
        except Exception as exc:
            out["ok"] = False
            out["error"] = error or f"scan parse: {exc}"
            return out

        info = info or {}
        out["seq"] = view.seq if view.seq is not None else info.get("seq")
        out["hz"] = _num(info.get("hz"))
        out["points"] = info.get("points")
        out["scan"] = {
            "angle_min": round(view.angle_min, 6),
            "angle_increment": round(view.angle_increment, 6),
            "range_max": round(view.range_max, 3),
            "ranges": [round(r, 3) for r in view.ranges],
        }
        yaw = self.extrinsics.yaw_offset_deg
        trans = self.extrinsics.translation_m
        clusters = cluster_scan(view, gap_deg=self.cfg.cluster_gap_deg,
                                min_points=self.cfg.min_cluster_points,
                                jump_m=self.cfg.cluster_jump_m,
                                max_span_deg=self.cfg.cluster_max_span_deg)
        out["clusters"] = [cluster_to_camera(c, yaw, trans, self.cfg.hfov_deg)
                           for c in clusters]
        front, n = front_clearance(view, yaw, trans, self.cfg.front_sector_deg)
        out["front_m"] = _round(front, 3)
        out["front_points"] = n
        return out

    # ------------------------------------------------------------------ #
    # state machine
    # ------------------------------------------------------------------ #
    @staticmethod
    def _best_predicted(clusters: list[dict], bearing: float,
                        distance: float | None, use_range: bool,
                        half_deg: float, gate_m: float) -> dict | None:
        res = associate_camera(bearing, distance, clusters, gate_deg=half_deg,
                               gate_m=gate_m, use_range=use_range)
        return res.get("cluster")

    def tick(self, now: float | None = None) -> dict:
        with self._lock:
            now = self.clock() if now is None else now
            self.extrinsics.reload_if_changed()
            dt = (0.001 if self._last_tick is None
                  else max(0.001, min(0.25, now - self._last_tick)))
            self._last_tick = now
            self._tick_times.append(now)

            cam = self._parse_camera(self._camera.payload, self._camera.t, now,
                                     self._camera.error)
            lidar = self._parse_lidar(self._lidar.payload, self._lidar.extra,
                                      self._lidar.t, now, self._lidar.error)
            cam_fresh = bool(cam["fresh"])
            lidar_fresh = bool(lidar["fresh"])
            clusters = lidar["clusters"] if lidar_fresh else []
            front = lidar["front_m"] if lidar_fresh else None

            cam_acquired = bool(cam_fresh and cam["acquired"])
            matched = None
            association = None
            state = "LOST"
            valid = False
            bearing = self.track_bearing
            distance = self.track_distance
            distance_src = "last"
            ratio = None
            ex = 0.0
            metric_ok = False
            occlusion_age = None

            if cam_acquired:
                self.ever_locked = True
                if self._camera.t is not None:
                    self.last_cam_t = max(self.last_cam_t or 0.0, self._camera.t)
                if self.last_cam_t is None:
                    self.last_cam_t = now
                bearing = float(cam["bearing_deg"])
                distance = cam["distance_m"]
                distance_src = cam["distance_src"] or "bbox_ratio"
                ratio = cam["ratio"]
                ex = float(cam["ex"])
                self.last_cam_bearing = bearing
                self.last_cam_distance = distance
                self.last_cam_distance_src = distance_src
                self.track_bearing = bearing
                self.track_distance = distance
                self.track_metric = (distance_src == "depth")

                use_range = (distance_src == "depth" and distance is not None)
                association = associate_camera(
                    bearing, distance, clusters,
                    gate_deg=self.cfg.assoc_gate_deg,
                    gate_m=self.cfg.assoc_gate_m,
                    use_range=use_range,
                )
                matched = association.get("cluster")
                if matched is not None:
                    state = "CAMERA+LIDAR"
                else:
                    state = "CAMERA"
                valid = True
                # Metric mode is camera-depth led; LiDAR-only promotes its range.
                metric_ok = (distance_src == "depth" and distance is not None)
                self._reason = association.get("reason") or "camera"
            else:
                age = (None if self.last_cam_t is None
                       else max(0.0, now - self.last_cam_t))
                occlusion_age = age
                if (self.ever_locked and age is not None
                        and age <= self.cfg.occlusion_timeout_s):
                    half = min(self.cfg.occl_max_half_deg,
                               self.cfg.assoc_gate_deg
                               + self.cfg.occl_widen_deg_s * age)
                    gate_m = min(self.cfg.occl_max_range_gate_m,
                                 self.cfg.assoc_gate_m
                                 + self.cfg.occl_range_widen_m_s * age)
                    if self.track_bearing is not None:
                        use_range = bool(self.track_metric
                                         and self.track_distance is not None)
                        candidate = self._best_predicted(
                            clusters, self.track_bearing, self.track_distance,
                            use_range, half, gate_m)
                        if candidate is not None:
                            cb = float(candidate["bearing_deg"])
                            cr = float(candidate["range_m"])
                            alpha = 0.55
                            if self.track_bearing is None:
                                self.track_bearing = cb
                            else:
                                self.track_bearing = wrap180(
                                    self.track_bearing
                                    + alpha * wrap180(cb - self.track_bearing))
                            if self.track_distance is None:
                                self.track_distance = cr
                            else:
                                self.track_distance = (
                                    (1.0 - alpha) * self.track_distance
                                    + alpha * cr)
                            self.track_metric = True
                            bearing = cb
                            distance = cr
                            distance_src = "lidar"
                            ex = ex_from_bearing(cb, self.cfg.hfov_deg)
                            ratio = ratio_from_distance(cr, self.cfg.bbox_k)
                            metric_ok = True
                            matched = candidate
                            state = "LIDAR_ONLY"
                            valid = True
                            self._reason = "lidar_anti_occlusion"
                        else:
                            state = "LOST"
                            self._reason = ("occlusion_timeout"
                                            if age > 0 else "no_lidar_match")
                    else:
                        state = "LOST"
                        self._reason = "no_camera_bearing"
                else:
                    state = "LOST"
                    self._reason = ("occlusion_timeout" if self.ever_locked
                                    else "waiting_for_camera_target")

            if state == "LOST":
                bearing = self.track_bearing
                distance = self.track_distance
                distance_src = "last"
                ratio = ratio_from_distance(distance, self.cfg.bbox_k) if distance else None
                ex = 0.0
                metric_ok = False
                valid = False

            self.state = state
            control = self.controller.update(
                distance_m=distance, ratio=ratio, ex=ex, dt=dt,
                lost=(state == "LOST"), front_m=front, metric_ok=metric_ok)

            # State used for the driving gate: a valid fused track includes
            # CAMERA, CAMERA+LIDAR and LIDAR_ONLY.  LOST never drives.
            has_track = bool(valid and state in ("CAMERA", "CAMERA+LIDAR", "LIDAR_ONLY"))
            control["has_track"] = has_track

            tick_hz = 0.0
            if len(self._tick_times) >= 2:
                span = self._tick_times[-1] - self._tick_times[0]
                if span > 0:
                    tick_hz = (len(self._tick_times) - 1) / span

            self._state = {
                "ok": True,
                "uptime_s": round(max(0.0, now - self.started_at), 1),
                "engine_hz": round(tick_hz, 2),
                "fusion": {
                    "state": state,
                    "valid": valid,
                    "has_track": has_track,
                    "bearing_deg": _round(bearing, 2),
                    "distance_m": _round(distance, 3),
                    "distance_src": distance_src,
                    "ratio": None if ratio is None else round(float(ratio), 4),
                    "ex": round(float(ex), 4),
                    "track_id": cam.get("track_id") if cam_acquired else None,
                    "occlusion_age_s": _round(occlusion_age, 2),
                    "occlusion_timeout_s": self.cfg.occlusion_timeout_s,
                    "lidar_only": state == "LIDAR_ONLY",
                    "target_cluster_id": (matched or {}).get("id") if matched else None,
                    "target_cluster": matched,
                    "reason": self._reason,
                    "association": {
                        "angle_candidates": (association or {}).get("angle_candidates"),
                        "range_candidates": (association or {}).get("range_candidates"),
                        "range_gated": (association or {}).get("range_gated"),
                        "gate_deg": self.cfg.assoc_gate_deg,
                        "gate_m": self.cfg.assoc_gate_m,
                    },
                    "last_cam_bearing_deg": _round(self.last_cam_bearing, 2),
                    "last_cam_distance_m": _round(self.last_cam_distance, 3),
                    "last_cam_distance_src": self.last_cam_distance_src,
                },
                "camera": {
                    "ok": cam["ok"], "fresh": cam_fresh, "age_s": cam["age_s"],
                    "error": cam["error"],
                    "state": cam["state"], "acquired": cam_acquired,
                    "track_id": cam["track_id"], "bbox": cam["bbox"],
                    "bearing_deg": cam["bearing_deg"], "ex": cam["ex"],
                    "ratio": cam["ratio"], "distance_m": cam["distance_m"],
                    "distance_src": cam["distance_src"],
                    "depth_available": cam["depth_available"],
                    "fps": cam["fps"], "frame": cam["frame"],
                    "detections": cam["detections"], "source": cam["source"],
                    "settings": cam["settings"], "pipeline": cam["pipeline"],
                },
                "lidar": {
                    "ok": lidar["ok"], "fresh": lidar_fresh, "age_s": lidar["age_s"],
                    "error": lidar["error"],
                    "seq": lidar["seq"], "hz": lidar["hz"],
                    "points": lidar["points"], "clusters": lidar["clusters"],
                    "front_m": lidar["front_m"], "front_points": lidar["front_points"],
                    "front_sector_deg": self.cfg.front_sector_deg,
                    "source": lidar["source"], "calibrated": lidar["calibrated"],
                    "leveled": lidar["leveled"],
                    "scan": lidar["scan"] if lidar_fresh else self._stale_scan(),
                },
                "control": control,
                "extrinsics": self.extrinsics.as_dict(),
                "config": self.cfg.as_dict(),
            }
            return self._state

    def _stale_scan(self) -> dict | None:
        if self._last_scan_payload is None:
            return None
        try:
            view = ScanView.from_payload(self._last_scan_payload)
        except Exception:
            return None
        return {
            "angle_min": round(view.angle_min, 6),
            "angle_increment": round(view.angle_increment, 6),
            "range_max": round(view.range_max, 3),
            "ranges": [round(r, 3) for r in view.ranges],
            "stale": True,
        }

    def _build_initial_state(self) -> dict:
        return {
            "ok": True,
            "uptime_s": 0.0,
            "engine_hz": 0.0,
            "fusion": {"state": "LOST", "valid": False, "has_track": False,
                       "reason": self._reason},
            "camera": {"ok": False, "fresh": False, "acquired": False,
                       "state": "none", "detections": []},
            "lidar": {"ok": False, "fresh": False, "clusters": [],
                      "front_m": None, "scan": self._stale_scan()},
            "control": {"left": 0, "right": 0, "command": "STOP",
                        "phase": "LOST", "active_mode": self.controller.mode,
                        "requested_mode": self.controller.mode,
                        "desired_distance_m": self.controller.desired_distance_m,
                        "has_track": False},
            "extrinsics": self.extrinsics.as_dict(),
            "config": self.cfg.as_dict(),
        }

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._state)

    # ------------------------------------------------------------------ #
    # runtime configuration
    # ------------------------------------------------------------------ #
    def set_desired_distance(self, value: float) -> float:
        with self._lock:
            self.controller.desired_distance_m = value
            return self.controller.desired_distance_m

    def set_mode(self, mode: str) -> str:
        with self._lock:
            self.controller.mode = mode
            return self.controller.mode

    def set_extrinsics(self, yaw_offset_deg: float | None = None,
                       translation_m: list[float] | None = None) -> dict:
        with self._lock:
            written = self.extrinsics.write(yaw_offset_deg, translation_m)
            return written


__all__ = ["FusionConfig", "FusionEngine"]
