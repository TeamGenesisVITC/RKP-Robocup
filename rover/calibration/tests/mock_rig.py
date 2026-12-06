"""Mock person-follow status + L2 scan endpoints for calibration tests.

Binds two ephemeral loopback ports (never 8096-8099), so it can run next to
the real stack without a device conflict:

    with MockRig(Scenario(yaw_true=7.5)) as rig:
        # rig.app_url   -> http://127.0.0.1:<ephemeral>
        # rig.lidar_url -> http://127.0.0.1:<ephemeral>
        ...

The fake camera target is drawn at a configurable camera bearing/depth; the
fake 360-bin scan contains a person cluster at
``cam_bearing + yaw_true`` plus distractors (a second person and a wall), so
the bearing tool can be tested end-to-end without hardware.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FRAME_W = 640
FRAME_H = 480
FX = 615.0
CX = 320.0
CY = 240.0


@dataclass
class Scenario:
    yaw_true: float = 7.5          # lidar_bearing - camera_bearing, degrees
    cam_bearing: float = 2.0       # degrees, +left
    depth: float = 3.0             # metres along the optical axis
    present: bool = True
    ex_override: float | None = None
    near_cluster: bool = False     # second person close to the target
    near_offset: float = 9.5       # degrees from the target lidar bearing
    near_range: float = 3.2
    near_half_width: float = 2.4
    wide_target: bool = False      # wall-like target -> ambiguity refusal
    wide_half_width: float = 40.0
    wall: bool = True
    wall_bearing: float = 70.0
    wall_half_width: float = 25.0
    wall_range: float = 7.0
    noise: float = 0.01
    seed: int = 0
    frame_size: tuple[int, int] = (FRAME_W, FRAME_H)
    seq: int = field(default=0, repr=False)


class MockRig:
    def __init__(self, scenario: Scenario | None = None):
        self.scenario = scenario or Scenario()
        self._lock = threading.Lock()
        self._app = None
        self._lidar = None
        self._threads: list[threading.Thread] = []

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> "MockRig":
        app_handler = _make_handler(self, "status")
        lidar_handler = _make_handler(self, "scan")
        self._app = ThreadingHTTPServer(("127.0.0.1", 0), app_handler)
        self._lidar = ThreadingHTTPServer(("127.0.0.1", 0), lidar_handler)
        self._app.daemon_threads = True
        self._lidar.daemon_threads = True
        for server in (self._app, self._lidar):
            thread = threading.Thread(target=server.serve_forever,
                                      kwargs={"poll_interval": 0.02},
                                      daemon=True)
            thread.start()
            self._threads.append(thread)
        return self

    def stop(self) -> None:
        for server in (self._app, self._lidar):
            if server is not None:
                server.shutdown()
                server.server_close()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads.clear()

    def __enter__(self) -> "MockRig":
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.stop()

    @property
    def app_url(self) -> str:
        return f"http://127.0.0.1:{self._app.server_port}"

    @property
    def lidar_url(self) -> str:
        return f"http://127.0.0.1:{self._lidar.server_port}"

    # -- payload builders --------------------------------------------------
    def next_seq(self) -> int:
        with self._lock:
            self.scenario.seq += 1
            return self.scenario.seq

    def status_payload(self) -> dict:
        s = self.scenario
        fw, fh = s.frame_size
        sx = fw / FRAME_W
        cx = CX * sx
        cy = CY * fh / FRAME_H
        fx = FX * sx
        if not s.present:
            target = {
                "state": "none", "track_id": None, "bbox": None,
                "distance_m": None, "depth": None,
            }
        else:
            if s.ex_override is not None:
                u = cx + s.ex_override * cx
            else:
                u = cx - fx * math.tan(math.radians(s.cam_bearing))
            v = cy
            bw = max(30.0, min(420.0, fx * 0.55 / max(s.depth, 0.2)))
            bh = max(60.0, min(470.0, fx * 1.75 / max(s.depth, 0.2)))
            bbox = [u - bw / 2, v - bh / 2, u + bw / 2, v + bh / 2]
            target = {
                "state": "acquired",
                "track_id": 1,
                "bbox": [round(val, 2) for val in bbox],
                "distance_m": s.depth,
                "depth": {
                    "available": True,
                    "distance_m": s.depth,
                    "valid_pixels": 500,
                    "coverage": 0.42,
                    "roi": [0, 0, 0, 0],
                },
            }
        return {
            "ok": True,
            "time": round(time.time(), 3),
            "uptime_s": 12.3,
            "source": {
                "kind": "realsense", "connected": True,
                "device": "Intel RealSense D435", "serial": "MOCK000000",
                "describe": "RealSense D435 [MOCK000000]",
                "depth": True, "stream": {"width": fw, "height": fh,
                                          "fps": 30},
            },
            "pipeline": {
                "fps": 14.8, "frames_processed": 1234,
                "frame_size": [fw, fh], "stale": False,
                "detector": {"backend": "mock"},
            },
            "target": target,
            "detections": [],
            "settings": {},
            "stream": {"frames_published": 100, "last_frame_age_s": 0.03},
        }

    def scan_payload(self) -> dict:
        s = self.scenario
        n = 360
        ranges = [0.0] * n
        inc = 360.0 / n
        person_range = s.depth / max(0.3, math.cos(math.radians(s.cam_bearing)))
        person_bearing = s.cam_bearing + s.yaw_true
        half = (s.wide_half_width if s.wide_target
                else max(1.6, math.degrees(math.atan2(0.24, person_range))))
        self._add_cluster(ranges, inc, person_bearing, half, person_range)
        if s.near_cluster:
            self._add_cluster(ranges, inc, person_bearing + s.near_offset,
                              s.near_half_width, s.near_range)
        if s.wall:
            self._add_cluster(ranges, inc, s.wall_bearing,
                              s.wall_half_width, s.wall_range)
        return {
            "seq": self.next_seq(),
            "angle_min": -math.pi,
            "angle_increment": 2.0 * math.pi / n,
            "range_min": 0.05,
            "range_max": 12.0,
            "z_min": -0.2,
            "z_max": 2.0,
            "ranges": ranges,
        }

    def _add_cluster(self, ranges, inc_deg, centre_deg, half_deg,
                     range_m) -> None:
        s = self.scenario
        rng = _Rng(s.seed + int(centre_deg * 10))
        start = centre_deg - half_deg
        end = centre_deg + half_deg
        lo = int(math.floor((start + 180.0) / inc_deg))
        hi = int(math.floor((end + 180.0) / inc_deg))
        for idx in range(lo, hi + 1):
            angle = (idx * inc_deg) % 360.0 - 180.0
            if abs(((angle - centre_deg + 180.0) % 360.0) - 180.0) > half_deg:
                continue
            if rng.random() < 0.05:
                continue  # L2 dropouts
            value = range_m + rng.uniform(-s.noise, s.noise)
            bin_idx = idx % len(ranges)
            if ranges[bin_idx] == 0.0 or value < ranges[bin_idx]:
                ranges[bin_idx] = round(value, 3)


class _Rng:
    """Tiny deterministic LCG so tests do not depend on numpy."""

    def __init__(self, seed: int):
        self.state = (int(seed) * 2654435761 + 12345) & 0xFFFFFFFF

    def random(self) -> float:
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state / 4294967296.0

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.random()


def _make_handler(rig: MockRig, kind: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if kind == "status" and path in ("/api/status", "/status.json"):
                body = json.dumps(rig.status_payload()).encode()
                self._send(200, body, "application/json")
            elif kind == "scan" and path == "/api/scan":
                body = json.dumps(rig.scan_payload()).encode()
                self._send(200, body, "application/json")
            elif kind == "scan" and path == "/api/info":
                body = json.dumps({"seq": rig.scenario.seq, "points": 3459,
                                   "hz": 12.0, "leveled": True}).encode()
                self._send(200, body, "application/json")
            else:
                self._send(404, b"", "text/plain")

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Ephemeral mock rig for "
                                             "calibration tests")
    ap.add_argument("--yaw", type=float, default=7.5)
    ap.add_argument("--cam-bearing", type=float, default=2.0)
    ap.add_argument("--depth", type=float, default=3.0)
    args = ap.parse_args()
    rig = MockRig(Scenario(yaw_true=args.yaw, cam_bearing=args.cam_bearing,
                           depth=args.depth))
    with rig:
        print(f"mock app   : {rig.app_url}")
        print(f"mock lidar : {rig.lidar_url}")
        print("Ctrl+C to stop.")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
