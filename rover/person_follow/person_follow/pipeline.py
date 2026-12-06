"""Processing pipeline: capture -> detect -> track -> re-ID -> annotate -> encode.

One worker thread owns the source, detector and target state.  HTTP threads
only read a latest-frame slot (bounded) or submit small commands, so a slow
browser can never grow memory on the Orin.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque

import cv2
import numpy as np

from .config import Config
from .depth import sample_depth_for_bbox
from .detector import BaseBackend, Inference, build_backend
from .overlay import annotate, make_placeholder
from .reid import AppearanceEngine, TargetManager, TorsoHistory
from .sources import BaseSource, build_source
from .tracker import IoUTracker, Track, track_from_native
from .types import Detection, FramePacket

log = logging.getLogger(__name__)


def _spec_from_cfg(cfg: Config) -> dict:
    return {
        "kind": cfg.source_kind,
        "url": cfg.source_url,
        "index": int(cfg.webcam_index),
        "path": cfg.video_path,
        "loop": bool(cfg.video_loop),
        "test_cycle": float(cfg.test_cycle_s),
        "rs_width": int(cfg.realsense_width),
        "rs_height": int(cfg.realsense_height),
        "rs_fps": int(cfg.realsense_fps),
        "rs_depth": bool(cfg.realsense_depth),
        "rs_serial": cfg.realsense_serial,
    }


def _empty_target(cfg: Config, modalities: list[str]) -> dict:
    return {
        "state": "none",
        "track_id": None,
        "last_track_id": None,
        "similarity": None,
        "last_similarity": None,
        "lost_seconds": 0.0,
        "enrolled_seconds": 0.0,
        "reid_count": 0,
        "best_reid_score": None,
        "threshold": cfg.similarity_threshold,
        "modalities": modalities,
        "parts": {},
        "bbox": None,
        "distance_m": None,
        "depth": None,
    }


class Pipeline:
    def __init__(self, cfg: Config):
        cfg.validate()
        self.cfg = cfg
        self._lock = threading.RLock()
        self._jpeg_cv = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._started_at = time.monotonic()

        self._source: BaseSource | None = None
        self._source_error: str | None = None
        self._active_spec = _spec_from_cfg(cfg)
        self._pending_spec: dict | None = None

        self._backend: BaseBackend | None = None
        self._requested_detector = cfg.detector
        self._backend_info: dict = {"backend": "starting", "detail": "loading",
                                    "native_tracking": False}
        self._inference_errors = 0
        self._last_error: str | None = None

        self._tracker = IoUTracker(cfg.track_iou, cfg.track_max_age_s,
                                   cfg.track_min_hits)
        self._native_prev: dict[int, tuple[tuple[float, float], float]] = {}
        self._engine: AppearanceEngine | None = None
        self._history = TorsoHistory()
        self._target: TargetManager | None = None
        self._tracks: list[Track] = []

        self._last_proc: np.ndarray | None = None
        self._frame_size = (cfg.proc_width, int(round(cfg.proc_width * 9 / 16)))
        self._last_source_ts = 0.0
        self._placeholder_ts = 0.0
        self._frames = 0
        self._proc_times: deque[float] = deque(maxlen=30)
        self._fps = 0.0

        self._jpeg: bytes | None = None
        self._jpeg_seq = 0
        self._jpeg_ts = 0.0
        self._jpeg_count = 0

        self._pending_enroll: dict | None = None
        self._target_distance_m: float | None = None
        self._target_depth_info: dict | None = None

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._jpeg_cv:
            self._jpeg_cv.notify_all()
        self._thread.join(timeout=6.0)
        with self._lock:
            src = self._source
            self._source = None
        if src is not None:
            try:
                src.close()
            except Exception:
                pass
        log.info("pipeline stopped")

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    # -- source / backend ------------------------------------------------
    def _open_source(self, spec: dict) -> None:
        old = self._source
        self._source = None
        if old is not None:
            try:
                old.close()
            except Exception:
                pass

        try:
            scfg = self.cfg.copy(
                source_kind=spec["kind"],
                source_url=spec["url"],
                webcam_index=int(spec["index"]),
                video_path=spec["path"],
                video_loop=bool(spec["loop"]),
                test_cycle_s=float(spec["test_cycle"]),
                realsense_width=int(spec.get("rs_width", self.cfg.realsense_width)),
                realsense_height=int(spec.get("rs_height", self.cfg.realsense_height)),
                realsense_fps=int(spec.get("rs_fps", self.cfg.realsense_fps)),
                realsense_depth=bool(spec.get("rs_depth", self.cfg.realsense_depth)),
                realsense_serial=str(spec.get("rs_serial", self.cfg.realsense_serial)),
            )
            source = build_source(scfg)
        except Exception as exc:
            self._source_error = f"{type(exc).__name__}: {exc}"
            self._last_error = self._source_error
            log.error("could not open source: %s", exc)
            source = None

        self._source = source
        self._active_spec = dict(spec)
        self._frames = 0
        self._last_source_ts = 0.0
        self._last_proc = None
        self._tracker.reset()
        self._native_prev.clear()
        self._history = TorsoHistory()
        self._tracks = []
        self._target_distance_m = None
        self._target_depth_info = None
        if self._target is not None:
            self._target.clear()
        self._source_error = None if source is not None else self._source_error
        if source is not None:
            try:
                self._source_error = source.status().get("last_error")
            except Exception:
                pass

        self._configure_backend(spec["kind"])
        if self._target is not None and self._engine is not None:
            self._target.history = self._history
        log.info("source: %s -> %s", spec["kind"], self._source.describe()
                 if self._source else "unavailable")

    def _configure_backend(self, source_kind: str) -> None:
        backend = None
        info: dict
        reason = ""
        try:
            backend, reason = build_backend(self._requested_detector, self.cfg,
                                             self._source, source_kind)
            info = backend.status()
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            log.error("detector '%s' unavailable: %s", self._requested_detector, msg)
            reason = f"{self._requested_detector} failed ({msg}); using HOG fallback"
            try:
                backend, _ = build_backend("hog", self.cfg, self._source, source_kind)
                info = backend.status()
            except Exception as exc2:  # pragma: no cover - OpenCV always has HOG
                backend = None
                info = {"backend": "none", "detail": f"no detector: {exc2}",
                        "native_tracking": False}
            self._last_error = msg
        info["requested"] = self._requested_detector
        info["reason"] = reason
        self._backend = backend
        self._backend_info = info
        self._inference_errors = 0

    def _fallback_to_hog(self, reason: str) -> None:
        if self._backend is None or self._backend.name == "hog":
            return
        try:
            self._backend, _ = build_backend("hog", self.cfg, self._source,
                                             self._active_spec["kind"])
            self._backend_info = self._backend.status()
            self._backend_info["requested"] = self._requested_detector
            self._backend_info["reason"] = reason
            self._tracker.reset()
            log.error("switched detector to HOG: %s", reason)
        except Exception as exc:  # pragma: no cover
            self._backend = None
            self._backend_info = {"backend": "none", "detail": str(exc),
                                  "native_tracking": False,
                                  "requested": self._requested_detector,
                                  "reason": reason}

    def _maybe_switch_source(self) -> None:
        with self._lock:
            spec = self._pending_spec
            self._pending_spec = None
        if spec is not None:
            with self._lock:
                self._open_source(spec)

    # -- worker ----------------------------------------------------------
    def _run(self) -> None:
        try:
            try:
                self._engine = AppearanceEngine(
                    use_osnet=self.cfg.use_osnet,
                    use_face=self.cfg.use_face,
                    osnet_model=self.cfg.osnet_model,
                    min_height=self.cfg.reid_min_box_height,
                )
            except Exception as exc:  # very unlikely; keep HSV-only working
                log.error("appearance engine init failed: %s", exc)
                self._engine = AppearanceEngine()
            self._target = TargetManager(self.cfg, self._engine, self._history)
            self._open_source(self._active_spec)
            self._publish(make_placeholder(self._frame_size[0], self._frame_size[1],
                                           "STARTING", "waiting for first frame"),
                          time.monotonic())

            while not self._stop.is_set():
                self._maybe_switch_source()
                loop_t0 = time.monotonic()
                packet = self._read_source()
                if packet is None:
                    self._idle(time.monotonic())
                    continue
                try:
                    self._process(packet)
                except Exception as exc:
                    self._last_error = f"frame processing: {type(exc).__name__}: {exc}"
                    log.exception("frame processing failed")
                    self._stop.wait(0.05)
                    continue
                elapsed = time.monotonic() - loop_t0
                budget = 1.0 / max(0.1, self.cfg.max_proc_fps)
                if elapsed < budget:
                    self._stop.wait(budget - elapsed)
        finally:
            with self._lock:
                src = self._source
                self._source = None
            if src is not None:
                try:
                    src.close()
                except Exception:
                    pass

    def _read_source(self) -> FramePacket | None:
        source = self._source
        if source is None:
            return None
        try:
            packet = source.read_packet()
        except Exception as exc:
            self._source_error = f"{type(exc).__name__}: {exc}"
            self._last_error = self._source_error
            log.warning("source read failed: %s", exc)
            return None
        if packet is not None:
            self._last_source_ts = time.monotonic()
            self._source_error = None
        return packet

    def _idle(self, now: float) -> None:
        source_age = (now - self._last_source_ts) if self._last_source_ts else 1e9
        if self._last_proc is not None and source_age < self.cfg.source_stale_s:
            # A single missed frame: keep the last annotated image on screen.
            self._stop.wait(0.01)
            return

        with self._lock:
            if (self._target is not None and self._target.state == "acquired"
                    and source_age > self.cfg.source_stale_s + self.cfg.target_lost_grace_s):
                self._target.force_lost(now)
            snapshot = (self._target.snapshot(now) if self._target is not None
                        else _empty_target(self.cfg, self._engine.modalities
                                            if self._engine else ["hsv"]))
            snapshot["distance_m"] = None
            snapshot["depth"] = None
            self._target_distance_m = None
            self._target_depth_info = None
            self._fps = 0.0

        if now - self._placeholder_ts < 0.2:
            self._stop.wait(0.05)
            return

        w, h = self._frame_size
        if self._frames == 0:
            title, subtitle = "WAITING FOR CAMERA", self._source_describe()
        else:
            title, subtitle = "SIGNAL LOST - RECONNECTING", self._source_describe()
        detail = self._source_error or self._last_error or ""
        placeholder = make_placeholder(w, h, title, subtitle, detail)
        backend_label = self._backend_info.get("backend", "none")
        placeholder = annotate(placeholder, [], snapshot, backend_label, 0.0,
                               self._source_describe(), stale=True)
        self._publish(placeholder, now)
        self._placeholder_ts = now
        self._stop.wait(0.05)

    def _process(self, packet: FramePacket) -> None:
        frame = packet.color
        if frame is None or frame.size == 0:
            return
        depth = packet.depth
        h, w = frame.shape[:2]
        if w <= 0 or h <= 0:
            return
        scale = min(1.0, self.cfg.proc_width / float(w))
        if scale < 1.0:
            nw = max(2, int(round(w * scale)) // 2 * 2)
            nh = max(2, int(round(h * scale)) // 2 * 2)
            proc = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            proc = np.ascontiguousarray(frame)
        ph, pw = proc.shape[:2]
        now = time.monotonic()
        self._frame_size = (pw, ph)

        inf = Inference([])
        if self._backend is not None:
            try:
                inf = self._backend.infer(proc, self._source, now)
                self._inference_errors = 0
            except Exception as exc:
                self._inference_errors += 1
                self._last_error = f"inference: {type(exc).__name__}: {exc}"
                log.warning("inference failed (%d): %s", self._inference_errors, exc)
                if self._inference_errors >= 3:
                    self._fallback_to_hog(f"runtime inference failures: {exc}")

        if inf.tracked is not None:
            tracks = []
            seen: set[int] = set()
            for tid, det, score in inf.tracked:
                det = det.clipped(pw, ph)
                velocity = (0.0, 0.0)
                if tid > 0:
                    prev = self._native_prev.get(tid)
                    if prev is not None and now > prev[1]:
                        dt = min(now - prev[1], 0.5)
                        velocity = ((det.center[0] - prev[0][0]) / dt,
                                    (det.center[1] - prev[0][1]) / dt)
                    self._native_prev[tid] = (det.center, now)
                    seen.add(tid)
                track = track_from_native(tid, det, score, now)
                track.velocity = velocity
                tracks.append(track)
            for tid in list(self._native_prev):
                if tid not in seen:
                    self._native_prev.pop(tid, None)
            if len(self._native_prev) > 64:
                for tid in list(self._native_prev.keys())[:-64]:
                    self._native_prev.pop(tid, None)
        else:
            self._native_prev.clear()
            tracks = self._tracker.update(inf.detections, now, pw, ph)

        with self._lock:
            self._last_proc = proc
            self._tracks = tracks
            self._history.update(tracks, proc, now, self.cfg.reid_min_box_height)
            if self._target is not None:
                self._target.update(proc, tracks, now)
            self._serve_enroll_command(proc, tracks, now)
            snapshot = (self._target.snapshot(now) if self._target is not None
                        else _empty_target(self.cfg, ["hsv"]))
            target_id = snapshot.get("track_id")
            target_bbox = None
            if target_id is not None:
                t = next((t for t in tracks if t.track_id == target_id), None)
                if t is not None:
                    target_bbox = [round(v, 1) for v in t.bbox.as_list()]

            distance_m = None
            depth_info = None
            if snapshot.get("state") == "acquired" and target_bbox is not None:
                if depth is not None:
                    depth_info = sample_depth_for_bbox(
                        depth, Detection(*target_bbox), frame_size=(pw, ph))
                if depth_info is None:
                    depth_info = {"available": False, "reason": "no depth frame"}
                else:
                    depth_info["available"] = True
                    distance_m = depth_info.get("distance_m")
            self._target_distance_m = distance_m
            self._target_depth_info = depth_info
            snapshot["distance_m"] = distance_m
            snapshot["depth"] = depth_info

        proc_time = time.monotonic()
        self._proc_times.append(proc_time)
        if len(self._proc_times) >= 2:
            span = self._proc_times[-1] - self._proc_times[0]
            self._fps = (len(self._proc_times) - 1) / span if span > 0 else 0.0

        self._frames += 1
        snapshot["bbox"] = target_bbox
        annotated = annotate(
            proc, tracks, snapshot,
            self._backend_info.get("backend", "none"),
            self._fps,
            self._source_describe(),
            stale=False,
        )
        self._publish(annotated, now)

    def _publish(self, frame: np.ndarray, now: float) -> None:
        ok, enc = cv2.imencode(".jpg", frame,
                               [int(cv2.IMWRITE_JPEG_QUALITY),
                                int(self.cfg.jpeg_quality)])
        if not ok:
            return
        data = enc.tobytes()
        with self._jpeg_cv:
            self._jpeg = data
            self._jpeg_seq += 1
            self._jpeg_ts = now
            self._jpeg_count += 1
            self._jpeg_cv.notify_all()

    # -- commands --------------------------------------------------------
    def _serve_enroll_command(self, frame: np.ndarray, tracks: list[Track],
                              now: float) -> None:
        req = self._pending_enroll
        if req is None:
            return
        self._pending_enroll = None
        if self._target is None:
            result = {"ok": False, "error": "pipeline not ready"}
        else:
            result = self._target.enroll(frame, tracks, now,
                                         click=req.get("click"),
                                         track_id=req.get("track_id"))
        req["result"] = result
        req["event"].set()

    def _submit_enroll(self, click=None, track_id=None) -> dict:
        req = {"click": click, "track_id": track_id,
               "event": threading.Event(), "result": None}
        with self._lock:
            if self._pending_enroll is not None:
                return {"ok": False, "error": "another enrollment is pending"}
            self._pending_enroll = req
        if not req["event"].wait(4.0):
            with self._lock:
                if self._pending_enroll is req:
                    self._pending_enroll = None
            return {"ok": False, "error": "pipeline busy/timeout; try again"}
        return req["result"] or {"ok": False, "error": "enrollment failed"}

    # -- public API used by the web layer --------------------------------
    def enroll_at(self, x: float, y: float) -> dict:
        return self._submit_enroll(click=(float(x), float(y)))

    def enroll_track(self, track_id: int) -> dict:
        return self._submit_enroll(track_id=int(track_id))

    def clear_target(self) -> dict:
        with self._lock:
            if self._target is not None:
                self._target.clear()
            self._target_distance_m = None
            self._target_depth_info = None
            req = self._pending_enroll
            self._pending_enroll = None
            if req is not None:
                req["result"] = {"ok": False, "error": "cancelled by clear"}
                req["event"].set()
        return {"ok": True, "state": "none"}

    def request_source(self, payload: dict) -> dict:
        kind = str(payload.get("kind") or self._active_spec["kind"]).lower()
        if kind not in ("http", "webcam", "video", "test", "realsense"):
            return {"ok": False, "error": f"unknown source kind: {kind}"}
        spec = dict(self._active_spec)
        spec["kind"] = kind
        try:
            if "url" in payload and payload["url"] is not None:
                url = str(payload["url"]).strip()
                if not url.lower().startswith(("http://", "https://")):
                    return {"ok": False, "error": "URL must start with http:// or https://"}
                spec["url"] = url
            if "index" in payload and payload["index"] not in (None, ""):
                spec["index"] = int(payload["index"])
                if not 0 <= spec["index"] <= 16:
                    return {"ok": False, "error": "camera index out of range"}
            if "path" in payload and payload["path"] is not None:
                spec["path"] = str(payload["path"])
            if "loop" in payload:
                spec["loop"] = bool(payload["loop"])
            if "test_cycle" in payload and payload["test_cycle"] not in (None, ""):
                spec["test_cycle"] = float(payload["test_cycle"])
                if not 2.0 <= spec["test_cycle"] <= 600.0:
                    return {"ok": False, "error": "test cycle must be 2..600 s"}
            for key, lo, hi in (("rs_width", 160, 1920),
                                ("rs_height", 120, 1080),
                                ("rs_fps", 1, 90)):
                if key in payload and payload[key] not in (None, ""):
                    spec[key] = int(payload[key])
                    if not lo <= spec[key] <= hi:
                        return {"ok": False, "error": f"{key} must be {lo}..{hi}"}
            if "rs_depth" in payload:
                spec["rs_depth"] = bool(payload["rs_depth"])
            if "rs_serial" in payload and payload["rs_serial"] is not None:
                spec["rs_serial"] = str(payload["rs_serial"]).strip()
        except (TypeError, ValueError) as exc:
            return {"ok": False, "error": f"invalid source setting: {exc}"}
        if kind == "video" and not spec["path"]:
            return {"ok": False, "error": "video path is required"}
        with self._lock:
            self._pending_spec = spec
        return {"ok": True, "pending": True, "source": spec}

    def update_settings(self, payload: dict) -> dict:
        limits = {
            "similarity_threshold": (0.05, 1.0),
            "appearance_floor": (0.0, 0.9),
            "conf": (0.05, 0.99),
            "max_proc_fps": (1.0, 60.0),
            "jpeg_quality": (30, 95),
            "click_max_dist_px": (0.0, 500.0),
        }
        changed = {}
        try:
            for key, (lo, hi) in limits.items():
                if key in payload and payload[key] is not None:
                    value = float(payload[key])
                    if not lo <= value <= hi:
                        return {"ok": False, "error": f"{key} must be in [{lo}, {hi}]"}
                    changed[key] = value
        except (TypeError, ValueError) as exc:
            return {"ok": False, "error": f"invalid setting: {exc}"}
        with self._lock:
            for key, value in changed.items():
                setattr(self.cfg, key, int(value) if key in ("jpeg_quality",) else value)
            if "conf" in changed and self._backend is not None and hasattr(self._backend, "conf"):
                self._backend.conf = changed["conf"]
        return {"ok": True, "changed": changed, "settings": self._settings()}

    def _settings(self) -> dict:
        return {
            "similarity_threshold": self.cfg.similarity_threshold,
            "appearance_floor": self.cfg.appearance_floor,
            "conf": self.cfg.conf,
            "max_proc_fps": self.cfg.max_proc_fps,
            "jpeg_quality": self.cfg.jpeg_quality,
            "click_max_dist_px": self.cfg.click_max_dist_px,
            "use_osnet": self.cfg.use_osnet,
            "use_face": self.cfg.use_face,
        }

    def _source_describe(self) -> str:
        if self._source is not None:
            try:
                return self._source.describe()
            except Exception:
                pass
        spec = self._active_spec
        if spec["kind"] == "http":
            return spec["url"]
        if spec["kind"] == "video":
            return spec["path"] or "video"
        if spec["kind"] == "webcam":
            return f"webcam {spec['index']}"
        if spec["kind"] == "realsense":
            return f"RealSense {spec.get('rs_width')}x{spec.get('rs_height')}@{spec.get('rs_fps')}"
        return "synthetic"

    # -- status / stream -------------------------------------------------
    def status(self) -> dict:
        now = time.monotonic()
        with self._lock:
            source_status = None
            if self._source is not None:
                try:
                    source_status = self._source.status()
                except Exception as exc:
                    source_status = {"kind": self._active_spec["kind"],
                                     "connected": False,
                                     "last_error": f"{type(exc).__name__}: {exc}"}
            if source_status is None:
                source_status = {
                    "kind": self._active_spec["kind"],
                    "describe": self._source_describe(),
                    "connected": False,
                    "last_error": self._source_error,
                    "frames": 0,
                    "reconnects": 0,
                }
            snapshot = (self._target.snapshot(now) if self._target is not None
                        else _empty_target(self.cfg,
                                           self._engine.modalities if self._engine else ["hsv"]))
            target_id = snapshot.get("track_id")
            dets = [t.status_dict(now, is_target=(t.track_id == target_id))
                    for t in self._tracks[:50]]
            target_bbox = None
            if target_id is not None:
                t = next((t for t in self._tracks if t.track_id == target_id), None)
                if t is not None:
                    target_bbox = [round(v, 1) for v in t.bbox.as_list()]
            if snapshot.get("state") == "acquired":
                snapshot["distance_m"] = self._target_distance_m
                snapshot["depth"] = self._target_depth_info
            else:
                snapshot["distance_m"] = None
                snapshot["depth"] = None
            w, h = self._frame_size
            data = {
                "ok": True,
                "time": round(time.time(), 3),
                "uptime_s": round(now - self._started_at, 1),
                "source": {
                    **source_status,
                    "spec": dict(self._active_spec),
                    "pending": dict(self._pending_spec) if self._pending_spec else None,
                },
                "pipeline": {
                    "fps": round(self._fps, 2),
                    "frames_processed": self._frames,
                    "frame_size": [w, h],
                    "stale": (now - self._last_source_ts) > self.cfg.source_stale_s
                    if self._last_source_ts else True,
                    "last_error": self._last_error,
                    "detector": dict(self._backend_info),
                    # Same field/type as before; the value now names the
                    # selected native tracker (botsort/bytetrack/tracktrack)
                    # or the IoU fallback.
                    "tracker": (getattr(self._backend, "tracker_name", self.cfg.tracker)
                                if (self._backend is not None
                                    and self._backend.native_tracking) else "iou"),
                },
                "target": {**snapshot, "bbox": target_bbox},
                "appearance": {
                    "modalities": self._engine.modalities if self._engine else ["hsv"],
                    "notes": list(self._engine.notes)[-5:] if self._engine else [],
                },
                "detections": dets,
                "settings": self._settings(),
                "stream": {
                    "frames_published": self._jpeg_count,
                    "last_frame_age_s": round(now - self._jpeg_ts, 3)
                    if self._jpeg_ts else None,
                },
            }
        return data

    def latest_jpeg(self) -> bytes | None:
        with self._jpeg_cv:
            return self._jpeg

    def wait_jpeg(self, last_seq: int, timeout: float = 0.5) -> tuple[int, bytes | None]:
        with self._jpeg_cv:
            if self._jpeg_seq == last_seq:
                self._jpeg_cv.wait(timeout)
            return self._jpeg_seq, self._jpeg

    def jpeg_seq(self) -> int:
        with self._jpeg_cv:
            return self._jpeg_seq
