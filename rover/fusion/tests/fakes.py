"""Deterministic fake 8099/8098 payloads and HTTP servers for tests."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fusion.controller import FusionController
from fusion.engine import FusionConfig, FusionEngine
from fusion.extrinsics import Extrinsics
from fusion.policy_import import Gains

INC = math.pi / 180.0
AMIN = -math.pi


def test_gains() -> Gains:
    """Predictable, unsaturated gains for unit tests (same policy code)."""
    return Gains(
        desired_ratio=0.55, kp=80.0, ki=0.0, kd=0.0, integral_limit=2.5,
        kt=40.0, kt_d=0.0, deadband=0.05, turn_deadband=0.05,
        max_duty=100.0, turn_scale=0.8, slow_when_turning=0.45,
        smoothing=1.0, stop_dist=0.55, slow_dist=1.2, slow_duty=55.0,
        search_delay=0.4, search_duty=35.0, search_timeout=10.0,
    )


def camera_payload(bbox=(300.0, 180.0, 340.0, 348.0), distance=1.6,
                   depth=True, state="acquired", track_id=7, fw=640, fh=480,
                   detections=None) -> dict:
    """A status payload shaped like 8099 /api/status."""
    dets = detections
    if dets is None:
        dets = [{"id": track_id, "bbox": list(bbox), "score": 0.9,
                 "label": "person", "confirmed": True, "fresh": True,
                 "is_target": state == "acquired"}] if track_id is not None else []
    target = {
        "state": state,
        "track_id": track_id if state == "acquired" else None,
        "last_track_id": track_id,
        "similarity": 0.8 if state == "acquired" else None,
        "last_similarity": 0.8,
        "lost_seconds": 0.2 if state == "lost" else 0.0,
        "enrolled_seconds": 1.0,
        "reid_count": 0,
        "best_reid_score": None,
        "threshold": 0.55,
        "modalities": ["hsv"],
        "parts": {},
        "distance_m": distance if (state == "acquired" and depth) else None,
        "depth": ({"available": True, "distance_m": distance, "valid_pixels": 50}
                  if (state == "acquired" and depth)
                  else {"available": False, "reason": "no depth frame"}),
        "bbox": list(bbox) if state == "acquired" else None,
    }
    return {
        "ok": True,
        "time": 1.0,
        "source": {
            "kind": "realsense",
            "describe": "RealSense D435 [test]",
            "connected": True,
            "depth": depth,
            "depth_error": None,
            "stream": {"width": fw, "height": fh, "fps": 30},
        },
        "pipeline": {
            "fps": 7.0,
            "frames_processed": 10,
            "frame_size": [fw, fh],
            "stale": False,
            "detector": {"backend": "yolo"},
            "tracker": "bytetrack",
        },
        "target": target,
        "detections": dets,
        "settings": {"conf": 0.35, "max_proc_fps": 15.0},
        "stream": {"frames_published": 10, "last_frame_age_s": 0.1},
    }


def scan_payload(points: list[tuple[float, float]], seq=1,
                 range_max=12.0) -> dict:
    """Build /api/scan JSON. ``points`` are (angle_deg CCW, range_m)."""
    ranges = [0.0] * 360
    for angle_deg, rng in points:
        idx = int(round((math.radians(angle_deg) - AMIN) / INC)) % 360
        ranges[idx] = float(rng)
    return {
        "seq": seq,
        "angle_min": AMIN,
        "angle_increment": INC,
        "range_min": 0.05,
        "range_max": range_max,
        "z_min": -0.2,
        "z_max": 2.0,
        "ranges": ranges,
    }


def cluster_points(angle_deg: float, rng: float, width_deg: float = 5.0,
                   step: float = 1.0) -> list[tuple[float, float]]:
    n = max(2, int(width_deg / step) + 1)
    start = angle_deg - width_deg / 2.0
    return [(start + i * step, rng) for i in range(n)]


def info_payload(seq=1) -> dict:
    return {"seq": seq, "points": 120, "hz": 12.1, "source": "L2 test",
            "leveled": True, "calibrated": True, "level_frozen": True,
            "z_min": -0.2, "z_max": 2.0, "max_range": 12.0}


def make_engine(tmpdir: str, *, mode="metric", desired=1.5,
                cfg: FusionConfig | None = None) -> FusionEngine:
    cfg = cfg or FusionConfig(bbox_k=1.1)
    extr = Extrinsics(tmpdir + "/extrinsics.json")
    ctrl = FusionController(test_gains(), desired_distance_m=desired, mode=mode)
    return FusionEngine(cfg, extr, ctrl)


# --------------------------------------------------------------------------- #
# Fake upstream HTTP servers for integration tests
# --------------------------------------------------------------------------- #

class FakeUpstream:
    """One camera+LiDAR pair on ephemeral ports."""

    def __init__(self, camera_payload: dict, points: list[tuple[float, float]],
                 track_id: int = 7, distance: float = 1.6):
        self.camera_payload = camera_payload
        self.scan_payload = scan_payload(points, seq=11)
        self.info_payload = info_payload()
        self.track_id = track_id
        self.distance = distance
        self.online = True
        self.camera_server = None
        self.lidar_server = None
        self.threads: list[threading.Thread] = []
        self.cleared = 0
        self.enrolled = 0

    def start(self):
        outer = self

        class CameraHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _json(self, obj, code=200):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                p = self.path.split("?", 1)[0]
                if not outer.online:
                    self._json({"ok": False, "error": "camera offline"}, 503)
                    return
                if p == "/api/status":
                    self._json(outer.camera_payload)
                elif p == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type",
                                     "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                     b"Content-Length: 5\r\n\r\nFAKE!\r\n")
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    self._json({"ok": False, "error": "not found"}, 404)

            def do_POST(self):
                p = self.path.split("?", 1)[0]
                n = int(self.headers.get("Content-Length") or 0)
                if n:
                    self.rfile.read(n)
                if p == "/api/follow_nearest":
                    self._json({"ok": False, "error": "not found"}, 404)
                elif p == "/api/clear":
                    outer.cleared += 1
                    self._json({"ok": True, "cleared": True})
                elif p == "/api/enroll_track":
                    outer.enrolled += 1
                    self._json({"ok": True, "track_id": outer.track_id})
                else:
                    self._json({"ok": False, "error": "not found"}, 404)

        class LidarHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _json(self, obj, code=200):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                p = self.path.split("?", 1)[0]
                if p == "/api/scan":
                    self._json(outer.scan_payload)
                elif p == "/api/info":
                    self._json(outer.info_payload)
                else:
                    self._json({"ok": False, "error": "not found"}, 404)

        self.camera_server = ThreadingHTTPServer(("127.0.0.1", 0), CameraHandler)
        self.lidar_server = ThreadingHTTPServer(("127.0.0.1", 0), LidarHandler)
        self.camera_server.daemon_threads = True
        self.lidar_server.daemon_threads = True
        for srv in (self.camera_server, self.lidar_server):
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05},
                                 daemon=True)
            t.start()
            self.threads.append(t)
        return self

    @property
    def camera_url(self):
        return f"http://127.0.0.1:{self.camera_server.server_address[1]}"

    @property
    def lidar_url(self):
        return f"http://127.0.0.1:{self.lidar_server.server_address[1]}"

    def stop_camera(self):
        self.online = False
        if self.camera_server is not None:
            self.camera_server.shutdown()
            self.camera_server.server_close()
            self.camera_server = None

    def stop(self):
        for srv in (self.camera_server, self.lidar_server):
            if srv is not None:
                srv.shutdown()
                srv.server_close()
        self.camera_server = None
        self.lidar_server = None
