"""Dashboard + control proxy on port 8096 and process wiring.

Routes
------
GET  /                     dashboard
GET  /api/state            fused target, sensor status, control, memory, rover
GET  /api/config           sources / config / extrinsics / ports
GET  /stream               MJPEG proxy of the camera tracker
POST /api/follow_nearest   proxy 8099 /api/follow_nearest (fallback enroll)
POST /api/clear            proxy 8099 /api/clear
POST /api/desired_distance {"distance_m": 1.5}
POST /api/mode             {"mode": "metric" | "ratio"}
POST /api/extrinsics       {"yaw_offset_deg": 0.0, "translation_m": [x,y,z]}
POST /api/sources          {"camera_url": "...", "lidar_url": "..."}
"""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import requests

from .controller import FusionController
from .engine import FusionConfig, FusionEngine
from .extrinsics import Extrinsics
from .poller import CameraPoller, LidarPoller, Ticker, normalize_url
from .policy_import import Gains, default_gains
from .resources import ResourceMonitor
from .rover import RoverLink

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DASHBOARD = os.path.join(APP_ROOT, "dashboard.html")


def _sanitize(obj):
    """Make a JSON-safe copy (no NaN/Inf), recursively."""
    if isinstance(obj, float):
        return obj if obj == obj and abs(obj) != float("inf") else None
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def _port_of(url: str) -> int | None:
    try:
        parsed = urlparse(url)
        if parsed.port:
            return int(parsed.port)
        return 443 if parsed.scheme == "https" else 80
    except Exception:
        return None


class FusionApp:
    def __init__(self, camera_url: str, lidar_url: str, *, hz: float = 12.5,
                 hfov_deg: float = 69.4, extrinsics_path: str | None = None,
                 gains: Gains | None = None, desired_distance_m: float = 1.5,
                 mode: str = "metric", rover_url: str = "",
                 cfg: FusionConfig | None = None, tracker_port: int | None = None,
                 bridge_port: int | None = None):
        self.camera_url = normalize_url(camera_url)
        self.lidar_url = normalize_url(lidar_url)
        self.hz = max(10.0, min(15.0, float(hz)))
        self.cfg = cfg or FusionConfig(hfov_deg=hfov_deg)
        self.cfg.hfov_deg = float(hfov_deg)
        self.extrinsics = Extrinsics(extrinsics_path or os.path.join(APP_ROOT, "extrinsics.json"))
        self.controller = FusionController(gains or default_gains(),
                                           desired_distance_m=desired_distance_m,
                                           mode=mode)
        self.engine = FusionEngine(self.cfg, self.extrinsics, self.controller)
        self.tracker_port = int(tracker_port or _port_of(self.camera_url) or 8099)
        self.bridge_port = int(bridge_port or _port_of(self.lidar_url) or 8098)
        self.resources = ResourceMonitor(tracker_port=self.tracker_port,
                                         bridge_port=self.bridge_port)
        self.rover = RoverLink(rover_url)
        self.camera_poller = CameraPoller(self.camera_url, self.hz, self.engine)
        self.lidar_poller = LidarPoller(self.lidar_url, self.hz, self.engine)
        self.ticker = Ticker(self.engine, self.hz, on_tick=self._on_tick)
        self.started_at = time.monotonic()
        self.port = 8096
        self._lock = threading.Lock()
        self._started = False

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
        self.camera_poller.start()
        self.lidar_poller.start()
        self.ticker.start()
        self.rover.start()

    def stop(self) -> None:
        self.ticker.stop()
        self.camera_poller.stop()
        self.lidar_poller.stop()
        self.rover.stop()

    def _on_tick(self, state: dict) -> None:
        c = state.get("control") or {}
        self.rover.submit(c.get("left", 0), c.get("right", 0),
                          bool(c.get("has_track")))

    # -- state -----------------------------------------------------------
    def sources(self) -> dict:
        return {
            "camera_url": self.camera_url,
            "lidar_url": self.lidar_url,
            "camera_status_url": self.camera_url + "/api/status",
            "lidar_scan_url": self.lidar_url + "/api/scan",
            "stream_url": "/stream",
            "tracker_port": self.tracker_port,
            "bridge_port": self.bridge_port,
        }

    def state(self) -> dict:
        s = self.engine.snapshot()
        s["resources"] = self.resources.snapshot()
        s["rover"] = self.rover.status()
        s["sources"] = self.sources()
        s["server"] = {
            "ok": True,
            "port": self.port,
            "uptime_s": round(max(0.0, time.monotonic() - self.started_at), 1),
            "hz": self.hz,
            "policy": "follow_demo/policy.py (imported, unmodified)",
            "rover_configured": self.rover.enabled,
            "camera_poller": self.camera_poller.status(),
            "lidar_poller": self.lidar_poller.status(),
            "tick_error": self.ticker.error,
        }
        return _sanitize(s)

    def config(self) -> dict:
        s = self.engine.snapshot()
        return _sanitize({
            "ok": True,
            "sources": self.sources(),
            "config": s.get("config"),
            "extrinsics": s.get("extrinsics"),
            "controller": {
                "mode": self.controller.mode,
                "desired_distance_m": self.controller.desired_distance_m,
                "gains": {
                    "desired_ratio": self.controller.base_gains.desired_ratio,
                    "kp": self.controller.base_gains.kp,
                    "ki": self.controller.base_gains.ki,
                    "kd": self.controller.base_gains.kd,
                    "kt": self.controller.base_gains.kt,
                    "max_duty": self.controller.base_gains.max_duty,
                },
            },
            "rover": self.rover.status(),
            "limits": {
                "fusion_mb": self.resources.fusion_limit_mb,
                "stack_mb": self.resources.stack_limit_mb,
            },
        })

    # -- runtime settings ------------------------------------------------
    def set_sources(self, camera_url: str | None = None,
                    lidar_url: str | None = None) -> dict:
        new_cam = normalize_url(camera_url) if camera_url else self.camera_url
        new_lidar = normalize_url(lidar_url) if lidar_url else self.lidar_url
        cam_changed = new_cam != self.camera_url
        lidar_changed = new_lidar != self.lidar_url
        if not cam_changed and not lidar_changed:
            return {"ok": True, "changed": False, "sources": self.sources()}
        self.camera_poller.set_url(new_cam)
        self.lidar_poller.set_url(new_lidar)
        self.camera_url = new_cam
        self.lidar_url = new_lidar
        self.tracker_port = int(_port_of(new_cam) or 8099)
        self.bridge_port = int(_port_of(new_lidar) or 8098)
        self.resources.set_ports(self.tracker_port, self.bridge_port)
        self.engine.clear_sources("sensor URL changed")
        return {"ok": True, "changed": True, "sources": self.sources()}

    def set_desired_distance(self, value) -> dict:
        v = self.engine.set_desired_distance(value)
        return {"ok": True, "desired_distance_m": v}

    def set_mode(self, mode) -> dict:
        v = self.engine.set_mode(mode)
        return {"ok": True, "mode": v}

    def set_extrinsics(self, body: dict) -> dict:
        yaw = body.get("yaw_offset_deg")
        trans = body.get("translation_m")
        if yaw is not None:
            yaw = float(yaw)
        if trans is not None:
            if not isinstance(trans, (list, tuple)) or len(trans) != 3:
                raise ValueError("translation_m must be [x, y, z]")
            trans = [float(v) for v in trans]
        written = self.engine.set_extrinsics(yaw, trans)
        return {"ok": True, "written": written,
                "extrinsics": self.engine.extrinsics.as_dict()}

    # -- camera proxies --------------------------------------------------
    def _camera_json(self, method: str, path: str, body: dict | None = None,
                     timeout: float = 1.0) -> dict:
        url = self.camera_url + path
        try:
            if method == "POST":
                r = requests.post(url, json=body or {}, timeout=timeout)
            else:
                r = requests.get(url, timeout=timeout)
            try:
                data = r.json()
            except Exception:
                data = {"ok": False, "error": f"non-JSON HTTP {r.status_code}"}
            if not isinstance(data, dict):
                data = {"ok": False, "error": "non-object JSON"}
            data.setdefault("http_status", r.status_code)
            return data
        except Exception as exc:
            return {"ok": False, "error": f"camera {path}: {type(exc).__name__}: {exc}"}

    def follow_nearest(self) -> dict:
        out = self._camera_json("POST", "/api/follow_nearest")
        if out.get("ok") and out.get("http_status", 200) < 300:
            return out
        # 8099 currently exposes enroll_track, not follow_nearest.  Fall back to
        # enrolling the best fresh detection, which is the same intent.
        if out.get("http_status") not in (404, 405, None):
            return out
        status = self._camera_json("GET", "/api/status")
        if not status.get("ok", True):
            return {"ok": False, "error": status.get("error", "camera offline")}
        cands = [d for d in status.get("detections", [])
                 if isinstance(d, dict) and d.get("confirmed") and d.get("fresh")]
        if not cands:
            return {"ok": False,
                    "error": "no people detected - stand in view",
                    "fallback": "enroll_track"}
        best = max(cands, key=lambda d: float(d.get("score") or 0))
        res = self._camera_json("POST", "/api/enroll_track", {"id": best["id"]})
        res["fallback"] = "enroll_track"
        res["track_id"] = best.get("id")
        return res

    def clear_target(self) -> dict:
        out = self._camera_json("POST", "/api/clear", {})
        if out.get("ok"):
            # An explicit clear is not an occlusion: drop the fused track now
            # instead of keeping it alive through the LiDAR anti-occlusion window.
            self.engine.reset_tracking("target cleared")
        return out


class FusionHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(app: FusionApp):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "RKP-Fusion/1.0"

        def log_message(self, *args):
            pass

        def handle_one_request(self):
            # Browsers/curl close keep-alive sockets abruptly; that is normal.
            try:
                super().handle_one_request()
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                self.close_connection = True

        # -- helpers ---------------------------------------------------
        def _json(self, obj, code: int = 200) -> None:
            body = json.dumps(_sanitize(obj), allow_nan=False).encode()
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

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            if n > 1_000_000:
                raise ValueError("request body too large")
            raw = self.rfile.read(n)
            try:
                data = json.loads(raw.decode("utf-8") or "{}")
            except Exception as exc:
                raise ValueError(f"invalid JSON: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError("JSON object expected")
            return data

        def _file(self, path: str, ctype: str) -> None:
            try:
                with open(path, "rb") as fh:
                    body = fh.read()
            except OSError:
                self._json({"ok": False, "error": "dashboard.html missing"}, 500)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except Exception:
                pass

        # -- MJPEG proxy ----------------------------------------------
        def _proxy_stream(self) -> None:
            upstream = app.camera_url + "/stream"
            r = None
            headers_sent = False
            try:
                r = requests.get(upstream, stream=True, timeout=(1.5, 5.0))
                if r.status_code != 200:
                    raise RuntimeError(f"upstream HTTP {r.status_code}")
                ctype = r.headers.get("Content-Type",
                                      "multipart/x-mixed-replace; boundary=frame")
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store, no-cache, max-age=0")
                self.send_header("Pragma", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                headers_sent = True
                for chunk in r.iter_content(chunk_size=8192):
                    if not chunk:
                        continue
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            except Exception as exc:
                if not headers_sent:
                    self._json({"ok": False, "error": f"stream: {exc}"}, 502)
            finally:
                if r is not None:
                    try:
                        r.close()
                    except Exception:
                        pass

        # -- GET -------------------------------------------------------
        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._file(DASHBOARD, "text/html; charset=utf-8")
            elif path == "/api/state":
                self._json(app.state())
            elif path == "/api/config":
                self._json(app.config())
            elif path == "/api/sources":
                self._json({"ok": True, "sources": app.sources()})
            elif path == "/healthz":
                self._json({"ok": True})
            elif path == "/stream":
                self._proxy_stream()
            elif path == "/favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._json({"ok": False, "error": "not found"}, 404)

        # -- POST ------------------------------------------------------
        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._body()
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            try:
                if path == "/api/follow_nearest":
                    self._json(app.follow_nearest())
                elif path == "/api/clear":
                    self._json(app.clear_target())
                elif path in ("/api/desired_distance", "/api/distance"):
                    self._json(app.set_desired_distance(
                        body.get("distance_m", body.get("desired_distance_m"))))
                elif path == "/api/mode":
                    self._json(app.set_mode(body.get("mode")))
                elif path == "/api/extrinsics":
                    self._json(app.set_extrinsics(body))
                elif path == "/api/sources":
                    self._json(app.set_sources(
                        body.get("camera_url") or body.get("app"),
                        body.get("lidar_url") or body.get("lidar")))
                else:
                    self._json({"ok": False, "error": "not found"}, 404)
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
            except Exception as exc:
                self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)

    return Handler


def create_server(app: FusionApp, host: str = "0.0.0.0",
                  port: int = 8096) -> FusionHTTPServer:
    srv = FusionHTTPServer((host, int(port)), make_handler(app))
    srv.app = app  # type: ignore[attr-defined]
    app.port = int(srv.server_address[1])
    return srv


__all__ = ["FusionApp", "FusionHTTPServer", "create_server", "APP_ROOT", "DASHBOARD"]
