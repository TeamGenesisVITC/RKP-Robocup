"""Localhost POV demo: maintain-distance policy on the live person tracker.

Serves:
  /                 demo page (LIVE + BENCHMARK tabs)
  /stream           302 -> person_follow MJPEG (port 8099)
  /api/state        policy decision + target info, 10 Hz
  /api/lock         click-to-lock proxy -> 8099 /api/enroll
  /api/clear        proxy -> 8099 /api/clear
  /api/gains        live-adjust desired ratio / max duty
  /api/report       benchmark metrics
  /video            the recorded POV benchmark (demo.mp4, Range supported)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import requests

from policy import FollowPolicy, Gains, load_gains, save_gains

HERE = os.path.dirname(os.path.abspath(__file__))


class Demo:
    def __init__(self, app_url: str, gains_path: str, report_path: str,
                 lidar_url: str = "http://127.0.0.1:8098", rover_url: str = ""):
        self.app = app_url.rstrip("/")
        self.lidar_url = lidar_url.rstrip("/")
        self.rover = rover_url.rstrip("/")
        self.rover_ok = False
        self.gains_path = gains_path
        self.report_path = report_path
        self.gains = load_gains(gains_path) if os.path.exists(gains_path) else Gains()
        self.policy = FollowPolicy(self.gains)
        self.lock = threading.Lock()
        self.last_t = time.monotonic()
        self.frame_size = (640, 360)
        self.front: float | None = None
        self._lidar_t = 0.0
        self.auto_lock = False
        self._auto_t = 0.0
        self.last_state: dict = {"ok": False, "error": "starting"}

    def _poll_lidar(self) -> None:
        now = time.monotonic()
        if now - self._lidar_t < 0.20:
            return
        self._lidar_t = now
        try:
            j = requests.get(self.lidar_url + "/api/scan", timeout=0.35).json()
            inc, amin = j["angle_increment"], j["angle_min"]
            best = None
            for i, r in enumerate(j["ranges"]):
                if r <= 0:
                    continue
                a = (amin + i * inc + math.pi) % (2 * math.pi) - math.pi
                if abs(a) <= math.radians(30):
                    best = r if best is None else min(best, r)
            self.front = best
        except Exception:
            self.front = None

    def report(self) -> dict:
        try:
            with open(self.report_path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def status(self) -> dict:
        r = requests.get(self.app + "/api/status", timeout=0.5)
        r.raise_for_status()
        return r.json()

    def update(self) -> dict:
        now = time.monotonic()
        dt = min(0.5, max(1e-3, now - self.last_t))
        self.last_t = now
        try:
            s = self.status()
        except Exception as exc:
            with self.lock:
                self.policy.reset()
                self.last_state = {"ok": False, "error": f"tracker offline: {exc}"}
                return self.last_state

        t = s.get("target") or {}
        # One-click demo: keep trying to lock the best visible person until it
        # succeeds, then hand over to the policy.
        if self.auto_lock and t.get("state") != "acquired":
            if now - self._auto_t >= 0.4:
                self._auto_t = now
                cands = [d for d in s.get("detections", [])
                         if d.get("confirmed") and d.get("fresh")]
                if cands:
                    best = max(cands, key=lambda d: float(d.get("score") or 0))
                    if self.lock_id(best["id"]).get("ok"):
                        self.auto_lock = False
        pipe = s.get("pipeline") or {}
        fw, fh = pipe.get("frame_size") or [640, 360]
        self.frame_size = (int(fw), int(fh))
        bbox = t.get("bbox")
        lost = (t.get("state") != "acquired") or bbox is None
        ratio = 0.0
        ex = 0.0
        if not lost:
            x1, y1, x2, y2 = [float(v) for v in bbox]
            ratio = max(0.0, (y2 - y1) / fh)
            ex = ((x1 + x2) * 0.5 - fw * 0.5) / (fw * 0.5)
        with self.lock:
            self._poll_lidar()
            l, r, cmd, state, err = self.policy.update(ratio, ex, dt, lost=lost,
                                                       front=self.front)
            g = self.gains
            d_metric = t.get("distance_m")
            d_est = d_metric if d_metric else (g.desired_ratio * 2.0 / ratio if ratio > 1e-5 else None)
            out = {
                "ok": True,
                "target": {
                    "state": t.get("state"), "id": t.get("track_id"), "bbox": bbox,
                    "similarity": t.get("similarity"), "lost_s": t.get("lost_seconds"),
                },
                "obs": {
                    "ratio": round(ratio, 4), "ex": round(ex, 3),
                    "desired": g.desired_ratio,
                    "band": [g.deadband, g.deadband],
                    "error": round(err, 4),
                    "dist_est": round(d_est, 2) if d_est and d_est < 20 else None,
                    "distance_m": round(d_metric, 2) if d_metric else None,
                },
                "lidar": {"ok": self.front is not None,
                          "front": None if self.front is None else round(self.front, 2)},
                "detections": [
                    {"id": d.get("id"), "score": d.get("score"),
                     "is_target": d.get("is_target"), "confirmed": d.get("confirmed"),
                     "fresh": d.get("fresh")}
                    for d in s.get("detections", [])
                ],
                "cmd": {"left": l, "right": r, "label": cmd, "state": state},
                "gains": {k: getattr(g, k) for k in
                          ("desired_ratio", "kp", "ki", "kd", "kt", "kt_d",
                           "deadband", "max_duty")},
                "fps": (pipe.get("fps") or 0),
                "backend": ((pipe.get("detector") or {}).get("backend") or "?"),
                "frame": [fw, fh],
            }
        # Actuate the real rover if one was configured. The ESP32 dead-man stops
        # it 400 ms after the last command, so closing this page is safe.
        ok = False
        if self.rover:
            try:
                requests.get(self.rover + "/drive",
                             params={"l": int(l), "r": int(r)}, timeout=0.20)
                ok = True
            except Exception:
                ok = False
        out["rover"] = {"url": self.rover, "ok": ok}
        self.last_state = out
        return out

    def lock_at(self, nx: float, ny: float) -> dict:
        fw, fh = self.frame_size
        try:
            r = requests.post(self.app + "/api/enroll",
                              json={"x": nx * fw, "y": ny * fh}, timeout=1.0)
            return r.json()
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def lock_id(self, tid: int) -> dict:
        try:
            return requests.post(self.app + "/api/enroll_track",
                                 json={"id": int(tid)}, timeout=1.0).json()
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def lock_nearest(self) -> dict:
        try:
            s = self.status()
            cands = [d for d in s.get("detections", [])
                     if d.get("confirmed") and d.get("fresh")]
            if not cands:
                return {"ok": False, "error": "no people detected - stand in view"}
            best = max(cands, key=lambda d: float(d.get("score") or 0))
            return self.lock_id(best["id"])
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def clear(self) -> dict:
        self.auto_lock = False
        try:
            return requests.post(self.app + "/api/clear", json={}, timeout=1.0).json()
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def follow_nearest(self) -> dict:
        self.auto_lock = True
        self._auto_t = 0.0
        return {"ok": True, "searching": True}

    def set_gains(self, body: dict) -> dict:
        with self.lock:
            if "desired_ratio" in body:
                self.gains.desired_ratio = max(0.30, min(0.80, float(body["desired_ratio"])))
            if "max_duty" in body:
                self.gains.max_duty = max(40.0, min(180.0, float(body["max_duty"])))
            self.policy.reset()
        try:
            save_gains(self.gains, self.gains_path)
        except Exception:
            pass
        return {"ok": True, "desired_ratio": self.gains.desired_ratio,
                "max_duty": self.gains.max_duty}


class Handler(BaseHTTPRequestHandler):
    demo: Demo = None  # type: ignore

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return {}

    def do_GET(self):
        p = urlparse(self.path).path
        if p in ("/", "/index.html"):
            with open(os.path.join(HERE, "demo.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif p == "/api/state":
            self._json(self.demo.update())
        elif p == "/api/report":
            self._json(self.demo.report())
        elif p == "/api/replay":
            self._serve_file(os.path.join(HERE, "replay.json"), "application/json")
        elif p == "/stream":
            self.send_response(302)
            self.send_header("Location", self.demo.app + "/stream")
            self.end_headers()
        elif p == "/video":
            self._serve_file(os.path.join(HERE, "demo.mp4"), "video/mp4")
        else:
            self._json({"error": "not found"}, 404)

    def _serve_file(self, path, ctype):
        if not os.path.exists(path):
            self._json({"error": "missing " + os.path.basename(path)}, 404)
            return
        data = open(path, "rb").read()
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].partition("-")
            start = int(a or 0)
            end = int(b) if b else len(data) - 1
            start = max(0, min(start, len(data) - 1))
            end = max(start, min(end, len(data) - 1))
            chunk = data[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def do_POST(self):
        p = urlparse(self.path).path
        b = self._body()
        if p == "/api/lock":
            self._json(self.demo.lock_at(float(b.get("x", 0.5)), float(b.get("y", 0.5))))
        elif p == "/api/lock_id":
            self._json(self.demo.lock_id(int(b.get("id", -1))))
        elif p == "/api/lock_nearest":
            self._json(self.demo.lock_nearest())
        elif p == "/api/follow_nearest":
            self._json(self.demo.follow_nearest())
        elif p == "/api/clear":
            self._json(self.demo.clear())
        elif p == "/api/gains":
            self._json(self.demo.set_gains(b))
        else:
            self._json({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="http://127.0.0.1:8099")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--gains", default=os.path.join(HERE, "gains.json"))
    ap.add_argument("--report", default=os.path.join(HERE, "report.json"))
    ap.add_argument("--lidar", default="http://127.0.0.1:8098")
    ap.add_argument("--rover", default="", help="e.g. http://rover.local:4010")
    a = ap.parse_args()
    Handler.demo = Demo(a.app, a.gains, a.report, a.lidar, a.rover)
    srv = ThreadingHTTPServer(("0.0.0.0", a.port), Handler)
    print(f"POV demo -> http://localhost:{a.port}/   (tracker {a.app})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
