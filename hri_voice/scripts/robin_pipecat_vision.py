"""Vision + Face ID + Tools runtime for robin_pipecat.py (FastAPI + Pipecat 1.17).

Self-contained: no FastAPI/Pipecat imports here. robin_pipecat.py wires it up, e.g.

    rt = VisionToolsRuntime(llm_url="http://127.0.0.1:8080")
    @app.get("/video_feed")
    async def video_feed():
        return StreamingResponse(rt.mjpeg_stream(), media_type=MJPEG_MEDIA_TYPE)

Reuses the battle-tested pieces from robin_live_demo.py:
  rkp_io.perception.FaceDB, rkp_io.scene_memory.SceneMemory      (WSL rkp_ros2 checkout)
  robin_world.FaceTemporalSmoother                               (2-frame confirm, 3-frame averaged enrolment)
  stream_core.PronunciationStore, stream_core.decode_spelled_name

Camera policy: the laptop camera is opened only while /video_feed has >= 1 viewer or a vision tool asked for a
frame, and released after 1.5 s idle. Face ID (YuNet + SFace) runs at ~6 Hz, decoupled from the 24 FPS display;
the overlay is drawn on a 480w adaptive-quality JPEG while the full 640x480 raw frame is kept for Face ID and the VLM.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import sqlite3
import sys
import threading
import time
import urllib.request
from typing import Optional

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WSL_RKP = r"\\wsl.localhost\sparkle-ros\home\dev\rkp_ros2"
for _p in (HERE, ROOT, WSL_RKP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import robin_world as RW  # noqa: E402
import stream_core as SC  # noqa: E402
from robin_people import (  # noqa: E402
    expand_person_bbox, format_in_view_summary, person_label, select_tracked_person, spatial_position,
)
from rkp_io import perception as PE  # noqa: E402
from rkp_io import scene_memory as SM  # noqa: E402

DEMO_DB = os.path.join(ROOT, "logs", "demo_hri_memory.db")
YUNET_ONNX = os.path.join(ROOT, "models", "face", "face_detection_yunet_2023mar.onnx")
SFACE_ONNX = os.path.join(ROOT, "models", "face", "face_recognition_sface_2021dec.onnx")
MJPEG_MEDIA_TYPE = "multipart/x-mixed-replace; boundary=frame"

TARGET_FPS = 24.0
FACE_PERIOD_S = 0.16            # ~6 Hz Face ID
CAM_IDLE_RELEASE_S = 1.5
CAM_DEMAND_S = 4.0              # how long a tool's frame request keeps the camera open
STREAM_W = 640
PHONE_SILENT_S = 3.0
VLM_W, VLM_Q, VLM_PERIOD_S = 640, 74, 0.20    # pre-cached 640w VLM JPEG (~5 Hz) so turns never encode; capture stays 720p

PLACEHOLDER_NAMES = frozenset({
    "user", "me", "myself", "guest", "person", "unknown", "face", "name", "someone", "speaker",
    "you", "i", "him", "her", "them", "upload", "visitor", "friend", "human", "somebody", "anyone",
})


def _clean_name(name: str) -> str:
    return " ".join(str(name or "").strip().split())


class VisionToolsRuntime:
    def __init__(self, llm_url: str, cam_index: int = 0, *, db_path: str = DEMO_DB,
                 yunet_onnx: str = YUNET_ONNX, sface_onnx: str = SFACE_ONNX, start_thread: bool = True):
        cv2.setNumThreads(2)
        self.llm_url = str(llm_url).rstrip("/")
        self.cam_index = int(cam_index)
        self.db_path = db_path

        self._lock = threading.RLock()                     # runtime state (counters, flags, source)
        self._frame_lock = threading.Lock()                # serialises frame processing (laptop loop vs phone uploads)
        self._frame_cond = threading.Condition(threading.Lock())   # guards last_jpeg / last_raw_frame / _frame_seq
        self._stop = threading.Event()

        self.detector = cv2.FaceDetectorYN.create(yunet_onnx, "", (640, 480), 0.75, 0.3, 10)
        self.recognizer = cv2.FaceRecognizerSF.create(sface_onnx, "")
        self.face_smoother = RW.FaceTemporalSmoother(confirm_frames=2, emb_window=3)
        self.pron = SC.PronunciationStore(db_path)
        self._init_memory()

        self.camera_source = "laptop"
        self.cap: Optional[cv2.VideoCapture] = None
        self._video_clients = 0
        self._cam_demand_until = 0.0
        self._cam_idle_since = 0.0
        self._camera_ok = False
        self._phone_seq = 0
        self._phone_frame_ts = 0.0

        self.last_raw_frame: Optional[np.ndarray] = None
        self.last_jpeg: Optional[bytes] = None
        self._frame_seq = 0
        self._frame_ts = 0.0
        self._stream_quality = 56                          # adaptive 36..58
        self._cached_boxes: list = []
        self._last_face_ts = 0.0
        self._vlm_b64: Optional[str] = None
        self._vlm_b64_ts = 0.0
        self._vlm_b64_bytes = 0
        self._vlm_enc_t = 0.0
        self._seen_names: list[str] = []                    # refreshed at Face ID rate for O(1) snapshots
        self._seen_unknown = 0
        self._tracked_people: list[dict] = []              # sorted left->right, rebuilt at Face ID rate
        self.fps = 0.0
        self._fps_frames, self._fps_t = 0, time.time()

        self.scanning = False
        self.last_scan_ts = 0.0
        self.last_scan_ms = 0.0
        self._last_objects: list = []

        self._cam_thread = threading.Thread(target=self._camera_loop, name="robin-vision-cam", daemon=True)
        if start_thread:
            self._cam_thread.start()

    # ------------------------------------------------------------------ memory
    def _init_memory(self):
        self.face_db = PE.FaceDB(self.db_path, threshold=0.38)
        self.memory = SM.SceneMemory(
            facedb=self.face_db, db_path=self.db_path,
            people_ttl=8.0, object_ttl=120.0, frame_ttl=5.0,
            task="Natural conversation, face enrolment, vision, and pronunciation.",
        )

    # ------------------------------------------------------------------ camera lifecycle
    def _open_cap(self):
        if self.cap is not None:
            return
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.cam_index, backend)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap = cap

    def _release_cap(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
            self.fps = 0.0

    def _camera_lost(self):
        with self._frame_lock:
            self._camera_ok = False
            self._cached_boxes = []
            self._tracked_people = []
            self.memory.update_people([], frame_ok=False)

    def _camera_needed(self) -> bool:
        with self._lock:
            return self._video_clients > 0 or time.time() < self._cam_demand_until

    def _camera_loop(self):
        target_dt = 1.0 / TARGET_FPS
        while not self._stop.is_set():
            if self.camera_source != "laptop":             # phone frames arrive via ingest_phone_frame
                self._release_cap()
                if self._phone_frame_ts and time.time() - self._phone_frame_ts > PHONE_SILENT_S and self._camera_ok:
                    self.fps = 0.0
                    self._camera_lost()
                self._stop.wait(0.05)
                continue
            if not self._camera_needed():
                if self.cap is not None:
                    if not self._cam_idle_since:
                        self._cam_idle_since = time.time()
                    elif time.time() - self._cam_idle_since >= CAM_IDLE_RELEASE_S:
                        self._release_cap()
                        self._cam_idle_since = 0.0
                        self._camera_ok = False
                self._stop.wait(0.08)
                continue
            self._cam_idle_since = 0.0
            if self.cap is None:
                self._open_cap()
            t0 = time.perf_counter()
            ok, frame = self.cap.read()
            if not ok or frame is None:
                self._camera_lost()
                self._stop.wait(0.05)
                continue
            try:
                self._process_frame(frame, flip=False, source="laptop")
            except Exception:
                pass
            rem = target_dt - (time.perf_counter() - t0)
            if rem > 0.001:
                self._stop.wait(rem)
        self._release_cap()

    def request_frame(self, timeout: float = 3.0) -> Optional[np.ndarray]:
        """Wake the camera if it is in standby and return a fresh full-res raw frame (copy), or None."""
        t_req = time.time()
        with self._lock:
            self._cam_demand_until = max(self._cam_demand_until, t_req + CAM_DEMAND_S)
        deadline = time.time() + timeout
        with self._frame_cond:
            while True:
                fresh = self.last_raw_frame is not None and self._frame_ts >= t_req - 0.5
                if fresh:
                    return self.last_raw_frame.copy()
                left = deadline - time.time()
                if left <= 0:
                    return None if self.last_raw_frame is None or time.time() - self._frame_ts > 5.0 \
                        else self.last_raw_frame.copy()
                self._frame_cond.wait(timeout=min(0.25, left))

    def latest_frame_b64(self, max_w: int = VLM_W, quality: int = VLM_Q) -> Optional[str]:
        """Non-blocking snapshot of the latest live camera frame (base64 JPEG) for always-on VLM vision.
        Default size is O(1): returns the JPEG pre-encoded by _process_frame."""
        if (max_w, quality) == (VLM_W, VLM_Q):
            b64, ts = self._vlm_b64, self._vlm_b64_ts
            return b64 if b64 is not None and time.time() - ts <= 3.0 else None
        with self._frame_cond:
            raw = None if (self.last_raw_frame is None or time.time() - self._frame_ts > 3.0) else self.last_raw_frame.copy()
        if raw is None:
            return None
        h, w = raw.shape[:2]
        if w > max_w:
            raw = cv2.resize(raw, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", raw, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return base64.b64encode(jpg.tobytes()).decode("ascii") if ok else None

    def perception_snapshot(self) -> dict:
        """O(1), lock-free view for the turn critical path; never opens the camera."""
        b64, ts = self._vlm_b64, self._vlm_b64_ts
        fresh = b64 is not None and time.time() - ts <= 3.0
        tracked = self._tracked_people                      # atomic reference swap from the Face ID thread
        return {
            "frame_b64": b64 if fresh else None,
            "frame_age_ms": round((time.time() - ts) * 1000.0, 1) if ts else None,
            "frame_bytes": self._vlm_b64_bytes if fresh else 0,
            "recognised_names": list(self._seen_names),
            "unknown_count": self._seen_unknown,
            "camera_source": self.camera_source,
            "camera_open": self.cap is not None,
            "fps": round(self.fps, 1),
            "people_in_view": len(tracked),
            "in_view_summary": format_in_view_summary(tracked),
        }

    def tracked_people(self) -> list[dict]:
        """Live faces sorted left->right: slot, track_id, name, score, position, bbox, area, dist_m, cx."""
        return [dict(p) for p in self._tracked_people]

    def select_person(self, target: str = "closest") -> Optional[dict]:
        """Resolve 'closest' | 'left' | 'right' | 'center' | 'unknown' | slot ('2', 'unknown_2') | known name
        to one tracked face. Falls back to SceneMemory's active track when no boxes are cached yet."""
        tracked = self._tracked_people
        if tracked:
            return select_tracked_person(tracked, target)
        t = str(target or "").strip().lower()
        snap = self.memory.snapshot()
        people = list(snap.people)
        if not people:
            return None
        if t not in ("", "closest", "largest", "nearest", "active", "1"):
            named = next((p for p in people if getattr(p, "name", None)
                          and str(p.name).strip().lower() == t), None)
            if named is None:
                return None
            people = [named]
        act = people[0] if len(people) == 1 else (snap.active or people[0])
        return {"slot": 1, "track_id": getattr(act, "track_id", None), "name": getattr(act, "name", None),
                "score": round(float(getattr(act, "score", 0.0) or 0.0), 2), "position": "center",
                "bbox": None, "area": 0, "dist_m": None, "cx": 0.5}

    def recognised_names(self) -> list[str]:
        snap = self.memory.snapshot()
        return [p.name for p in snap.people if getattr(p, "name", None)]

    # ------------------------------------------------------------------ frame pipeline
    def _process_frame(self, frame: np.ndarray, flip: bool = False, source: Optional[str] = None):
        """24 FPS display path with ~6 Hz YuNet/SFace Face ID + temporal smoothing overlay."""
        with self._frame_lock:
            if source is not None and source != self.camera_source:    # source switched while frame in flight
                return
            if flip:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            frame_ok = float(frame[::8, ::8].mean()) > 5.0
            self._camera_ok = frame_ok

            now_mono = time.perf_counter()
            if not frame_ok:
                self._cached_boxes = []
                self._seen_names, self._seen_unknown = [], 0
                self._tracked_people = []
                self.memory.update_people([], frame_ok=False)
            elif now_mono - self._last_face_ts >= FACE_PERIOD_S:
                self._last_face_ts = now_mono
                self._cached_boxes = self._face_id(frame, w, h)

            if w > STREAM_W:
                sh = max(1, int(round(h * (STREAM_W / float(w)))))
                stream_img = cv2.resize(frame, (STREAM_W, sh), interpolation=cv2.INTER_LINEAR)
                sx, sy = STREAM_W / float(w), sh / float(h)
            else:
                stream_img = frame.copy()
                sx = sy = 1.0
            for x, y, fw, fh, color, label in self._cached_boxes:
                bx, by, bw, bh = int(x * sx), int(y * sy), int(fw * sx), int(fh * sy)
                cv2.rectangle(stream_img, (bx, by), (bx + bw, by + bh), color, 2)
                cv2.rectangle(stream_img, (bx, max(0, by - 20)), (bx + max(bw, 110), by), color, -1)
                cv2.putText(stream_img, label, (bx + 5, max(14, by - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            (15, 15, 15), 1, cv2.LINE_AA)
            vlm_b64 = None
            if now_mono - self._vlm_enc_t >= VLM_PERIOD_S:
                self._vlm_enc_t = now_mono
                vlm_img = cv2.resize(frame, (VLM_W, max(1, int(h * VLM_W / w))), interpolation=cv2.INTER_AREA)                     if w > VLM_W else frame
                ok_v, vbuf = cv2.imencode(".jpg", vlm_img, [int(cv2.IMWRITE_JPEG_QUALITY), VLM_Q])
                if ok_v:
                    vlm_b64 = base64.b64encode(vbuf.tobytes()).decode("ascii")
            ok_jpg, buf = cv2.imencode(".jpg", stream_img, [int(cv2.IMWRITE_JPEG_QUALITY), int(self._stream_quality)])
            with self._frame_cond:
                self.last_raw_frame = frame
                self._frame_ts = time.time()
                if ok_jpg:
                    self.last_jpeg = buf.tobytes()
                    self._frame_seq += 1
                if vlm_b64 is not None:
                    self._vlm_b64, self._vlm_b64_ts, self._vlm_b64_bytes = vlm_b64, self._frame_ts, len(vbuf)
                self._frame_cond.notify_all()

            self._fps_frames += 1
            now = time.time()
            if now - self._fps_t >= 1.0:
                self.fps = self._fps_frames / (now - self._fps_t)
                self._fps_frames, self._fps_t = 0, now

    def _face_id(self, frame: np.ndarray, w: int, h: int) -> list:
        # Run YuNet on <=640w for speed, then scale landmarks back to full 720p for crisp SFace crops
        if w > 640:
            dw, dh = 640, max(1, int(round(h * 640.0 / w)))
            det_img = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_LINEAR)
            sx, sy = w / float(dw), h / float(dh)
        else:
            det_img, dw, dh, sx, sy = frame, w, h, 1.0, 1.0
        self.detector.setInputSize((dw, dh))
        _, raw_faces = self.detector.detect(det_img)
        faces = []
        if raw_faces is not None:
            for rf in raw_faces:
                f = rf.copy()
                if sx != 1.0 or sy != 1.0:
                    f[0::2][:7] *= sx
                    f[1::2][:7] *= sy
                faces.append(f)
        obs = []
        for idx, f in enumerate(faces):
            x, fw = int(f[0]), int(f[2])
            try:
                aligned = self.recognizer.alignCrop(frame, f)
                feat = self.recognizer.feature(aligned).reshape(-1).astype(np.float32)
                n = float(np.linalg.norm(feat))
                emb = (feat / n) if n > 1e-6 else feat
            except Exception:
                emb = None
            est_z = round(max(0.4, min(3.5, 160.0 / max(fw, 1))), 2)
            est_x = round(((x + fw / 2) - w / 2) / (w / 2) * est_z * 0.5, 2)
            obs.append({"person_id": f"p{idx}", "xyz": (est_x, 0.0, est_z), "embedding": emb})
        track_ids = self.memory.update_people(obs, frame_ok=True)
        people = self.memory.snapshot().people
        by_id = {getattr(p, "track_id", None): p for p in people}
        self._seen_names = [p.name for p in people if getattr(p, "name", None)]
        self._seen_unknown = len(people) - len(self._seen_names)
        entries = []
        for idx, f in enumerate(faces):
            x, y, fw, fh = int(f[0]), int(f[1]), int(f[2]), int(f[3])
            tid = track_ids[idx] if idx < len(track_ids) else None
            tr = by_id.get(tid) if tid is not None else None
            raw_name = getattr(tr, "name", None) if tr else None
            raw_score = float(getattr(tr, "score", 0.0) or 0.0) if tr else 0.0
            name, score = self.face_smoother.update(tid if tid is not None else f"idx{idx}", raw_name, raw_score,
                                                    obs[idx].get("embedding"))
            cx = (x + fw / 2.0) / float(max(w, 1))
            entries.append({"track_id": tid, "name": name or None, "score": round(float(score or 0.0), 2),
                            "position": spatial_position(cx), "bbox": [x, y, fw, fh], "area": fw * fh,
                            "dist_m": obs[idx]["xyz"][2], "cx": round(cx, 2), "_cx": cx})
        entries.sort(key=lambda e: e["_cx"])
        for slot, e in enumerate(entries, 1):
            del e["_cx"]
            e["slot"] = slot
        self._tracked_people = entries
        boxes = []
        for e in entries:
            x, y, fw, fh = e["bbox"]
            if e["name"]:
                color, label = (60, 220, 110), f"{e['name']} ({e['score']:.2f})"
            else:
                color = (50, 185, 255)
                label = f"Unknown #{e['slot']}" + (f" ({e['position']})" if len(entries) > 1 else "")
            boxes.append((x, y, fw, fh, color, label))
        return boxes

    # ------------------------------------------------------------------ phone camera
    def set_camera_source(self, source: str) -> dict:
        source = str(source or "").strip().lower()
        if source not in ("laptop", "phone"):
            return {"ok": False, "error": "camera_source must be 'laptop' or 'phone'"}
        with self._frame_lock:
            if source != self.camera_source:
                self.camera_source = source
                self._phone_seq = 0
                self._phone_frame_ts = time.time()          # grace period before a silent phone counts as offline
                self._cached_boxes = []
                self._seen_names, self._seen_unknown = [], 0
                self._tracked_people = []
                self._vlm_b64, self._vlm_b64_ts, self._vlm_b64_bytes = None, 0.0, 0
                self.face_smoother.clear()
        return {"ok": True, "camera_source": self.camera_source}

    def ingest_phone_frame(self, jpeg_bytes: bytes, seq: int = 0) -> dict:
        if self.camera_source != "phone":
            return {"ok": False, "error": "camera_source is not phone"}
        seq = int(seq or 0)
        with self._lock:                                   # pipelined uploads never move backwards
            if seq > 0 and seq <= self._phone_seq:
                return {"ok": True, "dropped": "stale_seq"}
            if seq > 0:
                self._phone_seq = seq
        try:
            frame = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                return {"ok": False, "error": "could not decode JPEG"}
            self._phone_frame_ts = time.time()
            self._process_frame(frame, flip=False, source="phone")
            return {"ok": True, "seq": seq}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    # ------------------------------------------------------------------ MJPEG
    def _wait_jpeg(self, last_seq: int, timeout: float) -> tuple[Optional[bytes], int]:
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            if self._frame_seq == last_seq or self.last_jpeg is None:
                return None, last_seq
            return self.last_jpeg, self._frame_seq

    async def mjpeg_stream(self):
        """Async multipart generator. Opens the camera on connect, lets it idle-release on disconnect."""
        with self._lock:
            self._video_clients += 1
        last_seq = -1
        try:
            while not self._stop.is_set():
                jpg, seq = await asyncio.to_thread(self._wait_jpeg, last_seq, 0.5)
                if jpg is None:
                    continue
                last_seq = seq
                t0 = time.perf_counter()
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode()
                       + b"\r\n\r\n" + jpg + b"\r\n")
                write_ms = (time.perf_counter() - t0) * 1000.0          # backpressure from the client socket
                if write_ms > 38.0 and self._stream_quality > 36:
                    self._stream_quality = max(36, self._stream_quality - 4)
                elif write_ms < 18.0 and self._stream_quality < 58:
                    self._stream_quality = min(58, self._stream_quality + 1)
        finally:
            with self._lock:
                self._video_clients = max(0, self._video_clients - 1)

    # ------------------------------------------------------------------ tools
    def enroll_face(self, name: str, transcript: str = "") -> dict:
        spelled = SC.decode_spelled_name(transcript) if transcript else None
        name = _clean_name(name)
        if (not name or name.lower() in PLACEHOLDER_NAMES) and spelled:
            name = spelled
        if not name or name.lower() in PLACEHOLDER_NAMES:
            return {"ok": False, "error": "need_name"}
        if transcript:
            hay = (transcript + " " + (spelled or "")).lower()
            tokens = [t for t in name.lower().split() if len(t) >= 2]
            if tokens and not any(t in hay for t in tokens):
                return {"ok": False, "error": "name_not_in_transcript"}

        snap = self.memory.snapshot()
        act = snap.active or (snap.people[0] if snap.people else None)
        if act is None and self.request_frame(timeout=2.5) is not None:
            deadline = time.time() + 1.5                    # let ~6 Hz Face ID see the face a few times
            while time.time() < deadline and act is None:
                time.sleep(0.2)
                snap = self.memory.snapshot()
                act = snap.active or (snap.people[0] if snap.people else None)
        if act is None:
            return {"ok": False, "error": "no_face_in_view"}
        known = getattr(act, "name", None)
        if known and known.lower() != name.lower():
            return {"ok": False, "error": "face_already_known", "known_as": known}

        tid = getattr(act, "track_id", None)
        avg = self.face_smoother.averaged_embedding(tid) if tid is not None else None
        ok, pid = False, name
        got = self.memory.enroll_active_person(name, track_id=tid)
        if got:
            ok, pid = True, str(got)
        if avg is not None:
            self.face_db.enroll(pid, avg, pid)              # extra template: the 3-frame mean beats one noisy frame
            ok = True
        elif not ok:
            emb = getattr(act, "embedding", None)
            if emb is not None:
                self.face_db.enroll(pid, emb, pid)
                ok = True
        self.memory.upsert_guest(pid)
        if ok:
            self.face_smoother.clear()
            self._last_face_ts = 0.0
        return {"ok": ok, "name": pid, "multi_frame": avg is not None, "spelled": spelled}

    def describe_appearance(self, frame: Optional[np.ndarray] = None) -> dict:
        """One-shot VLM appearance summary for guest profiles. Never raises."""
        t0 = time.perf_counter()
        try:
            if frame is None:
                frame = self.request_frame(timeout=2.0)
            if frame is None:
                return {"ok": False, "error": "no_camera_frame"}
            fh_, fw_ = frame.shape[:2]
            k = min(1.0, 480.0 / max(fh_, fw_, 1))          # fit in 480x480, keep aspect (person crops are tall)
            small = cv2.resize(frame, (max(1, int(fw_ * k)), max(1, int(fh_ * k))), interpolation=cv2.INTER_AREA) \
                if k < 1.0 else frame
            ok, jpg = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
            if not ok:
                return {"ok": False, "error": "jpeg_encode_failed"}
            b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
            payload = {
                "messages": [
                    {"role": "system", "content": 'Reply with ONE JSON object: {"appearance":"concise clothing/hair/glasses '
                                                  'summary (max 12 words)","is_seated":true/false}. Describe the main person only.'},
                    {"role": "user", "content": [
                        {"type": "text", "text": "Describe the person's appearance."},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]},
                ],
                "max_tokens": 90, "temperature": 0.0, "cache_prompt": True,
                "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"enable_thinking": False}, "stream": False,
            }
            req = urllib.request.Request(self.llm_url + "/v1/chat/completions", data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.load(resp)
            raw_content = str(data["choices"][0]["message"].get("content") or "").strip()
            s_i, e_i = raw_content.find("{"), raw_content.rfind("}")
            parsed = json.loads(raw_content[s_i : e_i + 1] if (s_i >= 0 and e_i > s_i) else "{}")
            appearance = " ".join(str(parsed.get("appearance") or "").split()[:12])
            seated = parsed.get("is_seated")
            is_seated = seated if isinstance(seated, bool) else str(seated).strip().lower() == "true"
            return {"ok": True, "appearance": appearance, "is_seated": is_seated,
                    "ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        except Exception as e:
            return {"ok": False, "error": str(e), "ms": round((time.perf_counter() - t0) * 1000.0, 1)}

    def enroll_person_profile(self, person_id: str, name: str, favorite_drink: Optional[str] = None, *,
                              target: str = "closest", capture_appearance: bool = True,
                              allow_rename: bool = True) -> dict:
        """Enroll the targeted face ('closest', 'left', 'right', 'center', 'unknown', slot '2', or a known name to
        rename) under an explicit person_id/name, save drink & a VLM appearance of ONLY that person's crop."""
        person_id, name = _clean_name(person_id), _clean_name(name)
        favorite_drink = str(favorite_drink or "").strip() or None
        if not name or name.lower() in PLACEHOLDER_NAMES:
            return {"ok": False, "error": "need_name"}
        person_id = person_id or name
        target = str(target or "closest").strip() or "closest"

        sel = self.select_person(target)
        if sel is None and self.request_frame(timeout=2.5) is not None:
            deadline = time.time() + 1.5                    # let ~6 Hz Face ID see the face(s) a few times
            while time.time() < deadline and sel is None:
                time.sleep(0.2)
                sel = self.select_person(target)
        if sel is None:
            if self._tracked_people or self.memory.snapshot().people:
                return {"ok": False, "error": "target_not_found", "target": target,
                        "in_view": format_in_view_summary(self._tracked_people)
                        or ", ".join(person_label(p) for p in self._tracked_people)}
            return {"ok": False, "error": "no_face_in_view"}
        tid = sel.get("track_id")
        act = next((p for p in self.memory.snapshot().people if getattr(p, "track_id", None) == tid), None)
        known = sel.get("name") or (getattr(act, "name", None) if act is not None else None)
        if known and known.lower() not in (name.lower(), person_id.lower()):
            if not allow_rename:
                return {"ok": False, "error": "face_already_known", "known_as": known}
            # Rename existing face rows in SQLite + reload in-memory FaceDB
            try:
                con = sqlite3.connect(self.db_path)
                row = con.execute("SELECT person_id FROM faces WHERE lower(name)=? LIMIT 1", (known.lower(),)).fetchone()
                if row and row[0]:
                    person_id = str(row[0])
                con.execute("UPDATE faces SET name=? WHERE person_id=? OR lower(name)=?", (name, person_id, known.lower()))
                con.execute("UPDATE guests SET name=? WHERE lower(name)=?", (name, known.lower()))
                con.commit()
                con.close()
                if hasattr(self.face_db, "_reload"):
                    self.face_db._reload()
                elif hasattr(self.face_db, "load"):
                    self.face_db.load()
            except Exception:
                pass

        emb = self.face_smoother.averaged_embedding(tid) if tid is not None else None   # up to 3 smoothed frames
        multi = emb is not None
        if emb is None:                                     # sample the live track over ~5 Face ID ticks
            samples, last = [], None
            deadline = time.time() + 5 * FACE_PERIOD_S + 0.1
            while len(samples) < 5:
                tr = next((p for p in self.memory.snapshot().people if getattr(p, "track_id", None) == tid), None)
                e = getattr(tr, "embedding", None) if tr is not None else None
                if e is not None and e is not last:
                    samples.append(np.asarray(e, np.float32).reshape(-1))
                    last = e
                if time.time() >= deadline:
                    break
                time.sleep(FACE_PERIOD_S)
            if not samples and act is not None and getattr(act, "embedding", None) is not None:
                samples = [np.asarray(act.embedding, np.float32).reshape(-1)]
            if samples:
                m = np.mean(np.stack(samples), axis=0)
                n = float(np.linalg.norm(m))
                emb, multi = (m / n if n > 1e-6 else m), len(samples) > 1
        if emb is None:
            return {"ok": False, "error": "no_face_embedding"}

        self.face_db.enroll(person_id, emb, name)
        self.memory.upsert_guest(name, drink=favorite_drink)
        self.face_smoother.clear()
        self._last_face_ts = 0.0

        appearance, is_seated = "", None
        if capture_appearance:
            frame = self.request_frame(timeout=2.0)
            bbox = sel.get("bbox")
            if frame is not None and bbox:                  # crop to THIS person so 2+ people never get mixed up
                fh_, fw_ = frame.shape[:2]
                x0, y0, x1, y1 = expand_person_bbox(bbox, fw_, fh_)
                frame = frame[y0:y1, x0:x1].copy()
            d = self.describe_appearance(frame)
            if d.get("ok"):
                appearance, is_seated = d.get("appearance", ""), d.get("is_seated")
        return {"ok": True, "person_id": person_id, "name": name, "favorite_drink": favorite_drink,
                "appearance": appearance, "is_seated": is_seated,
                "face_embedding_ref": f"vec_{person_id}", "multi_frame": multi,
                "target": target, "slot": sel.get("slot"), "position": sel.get("position"),
                "renamed_from": known if known and known.lower() not in (name.lower(), person_id.lower()) else None}

    def scan_scene(self, question: str = "") -> dict:
        with self._lock:
            if self.scanning:
                return {"ok": False, "error": "scan_in_progress"}
            self.scanning = True
        t0 = time.perf_counter()
        try:
            frame = self.request_frame(timeout=3.0)
            if frame is None:
                return {"ok": False, "error": "no_camera_frame"}
            small = cv2.resize(frame, (480, 360), interpolation=cv2.INTER_AREA)
            _, jpg = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
            q = str(question or "").strip()
            user_text = f"Answer this question directly in 'caption': {q}. Also list visible objects:" if q else "Caption and objects:"
            payload = {
                "messages": [
                    {"role": "system", "content": 'Reply with ONE JSON object: {"caption":"1 short factual sentence","objects":'
                                                  '[{"label":"item","location":"hand|foreground|desk|background"}]}. Max 5 objects. '
                                                  'Only describe what is clearly visible.'},
                    {"role": "user", "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]},
                ],
                "max_tokens": 130, "temperature": 0.0, "cache_prompt": True,
                "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"enable_thinking": False}, "stream": False,
            }
            req = urllib.request.Request(self.llm_url + "/v1/chat/completions", data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.load(resp)
            parsed = json.loads(data["choices"][0]["message"].get("content") or "{}")
            objs = [{"id": f"obj_{i}", "label": str(o["label"]).strip(), "location": str(o.get("location") or "in_view")}
                    for i, o in enumerate((parsed.get("objects") or [])[:5]) if isinstance(o, dict) and o.get("label")]
            caption = str(parsed.get("caption") or "").strip()
            self.memory.update_objects(objs, caption=caption, frame_ok=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.last_scan_ts, self.last_scan_ms = time.time(), dt_ms
                self._last_objects = [o["label"] for o in objs]
            return {"ok": True, "caption": caption, "objects": objs, "ms": round(dt_ms, 1)}
        except Exception as e:
            return {"ok": False, "error": str(e)}
        finally:
            with self._lock:
                self.scanning = False

    def remember_preference(self, name: str = "", drink: str = "", note: str = "") -> dict:
        who = _clean_name(name)
        if not who or who.lower() in PLACEHOLDER_NAMES:
            snap = self.memory.snapshot()
            act = snap.active or (snap.people[0] if snap.people else None)
            who = getattr(act, "name", None) or ""
        if not who:
            return {"ok": False, "error": "no_known_person"}
        drink = str(drink or "").strip() or None
        note = str(note or "").strip() or None
        if not (drink or note):
            return {"ok": False, "error": "nothing_to_remember"}
        g = self.memory.upsert_guest(who, drink=drink, notes=note)
        return {"ok": g is not None, "name": (g or {}).get("name", who), "drink": drink, "note": note}

    def set_pronunciation(self, word: str, phonetic: str) -> dict:
        word, phonetic = str(word or "").strip(), str(phonetic or "").strip()
        if not word or not phonetic:
            return {"ok": False, "error": "missing_word_or_phonetic"}
        self.pron.set(word, phonetic)
        return {"ok": True, "word": word, "phonetic": phonetic}

    def apply_pronunciation(self, text: str) -> str:
        return self.pron.apply(text or "")

    def reset(self) -> dict:
        """Forget faces, guests, pronunciations, objects and tracks (wipes those tables in db_path)."""
        with self._frame_lock:
            try:
                self.memory.close()
            except Exception:
                pass
            try:
                self.face_db.db.close()
            except Exception:
                pass
            with sqlite3.connect(self.db_path) as conn:
                for tbl in ("faces", "guests"):
                    try:
                        conn.execute(f"DELETE FROM {tbl}")
                    except sqlite3.OperationalError:
                        pass
                conn.commit()
            self.pron.clear()
            self._init_memory()
            self.face_smoother.clear()
            self._cached_boxes = []
            self._tracked_people = []
        with self._lock:
            self.last_scan_ts, self.last_scan_ms, self._last_objects = 0.0, 0.0, []
        return {"ok": True}

    # ------------------------------------------------------------------ state
    def _guests(self) -> list:
        return [{"name": g.get("name"), "drink": g.get("drink"), "notes": g.get("notes")} for g in self.memory.guests()]

    def state(self) -> dict:
        snap = self.memory.snapshot()
        with self._lock:
            return {
                "camera_source": self.camera_source,
                "camera_ok": bool(snap.camera_ok and self._camera_ok),
                "camera_open": self.cap is not None,
                "video_clients": self._video_clients,
                "fps": round(self.fps, 1),
                "scanning": self.scanning,
                "scan_age_s": round(time.time() - self.last_scan_ts, 1) if self.last_scan_ts else None,
                "people": [{"id": getattr(p, "track_id", ""), "name": getattr(p, "name", None),
                            "score": round(float(getattr(p, "score", 0.0) or 0.0), 2)} for p in snap.people],
                "tracked_people": self.tracked_people(),
                "in_view_summary": format_in_view_summary(self._tracked_people),
                "guests": self._guests(),
                "objects": [{"label": getattr(o, "label", str(o)), "location": getattr(o, "location", "")} for o in snap.objects],
                "scene_caption": snap.caption or "",
                "pronunciations": self.pron.all(),
            }

    def state_prompt_line(self) -> str:
        """Quiet background context: only recognised people, known guests, and recent scans."""
        snap = self.memory.snapshot()
        parts = []
        if snap.camera_ok and self._camera_ok:
            named = [p.name for p in snap.people if getattr(p, "name", None)]
            if named:
                parts.append("Recognised in front of you: " + ", ".join(named))
        guests = []
        for g in self.memory.guests()[-6:]:
            extra = "; ".join(x for x in (g.get("drink"), g.get("notes")) if x)
            guests.append(f"{g['name']} ({extra})" if extra else str(g["name"]))
        if guests:
            parts.append("Known guests: " + ", ".join(guests))
        with self._lock:
            objs, ts = list(self._last_objects), self.last_scan_ts
        live = [getattr(o, "label", "") for o in snap.objects] or objs
        if ts and live:
            parts.append(f"Last scan ({int(time.time() - ts)}s ago): " + ", ".join(live[:5]))
        return (". ".join(parts) + ".") if parts else ""

    def close(self):
        self._stop.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._cam_thread.is_alive():
            self._cam_thread.join(timeout=2.0)
        self._release_cap()
        try:
            self.memory.close()
        except Exception:
            pass
        try:
            self.face_db.db.close()
        except Exception:
            pass
