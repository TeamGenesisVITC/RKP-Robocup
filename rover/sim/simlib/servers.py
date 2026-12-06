"""HTTP mock servers (camera 8095, LiDAR 8094, dashboard 8093) + runtime loops."""

from __future__ import annotations

import json
import math
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import requests

from .geometry import TAU, wrap
from .metrics import MetricsRecorder
from .perception import LidarSensor, SimCamera
from .render import DASHBOARD_HTML, encode_jpeg, render_pov
from .world import World, build_scenario

DEFAULT_PORTS = {"camera": 8095, "lidar": 8094, "dashboard": 8093}


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", int(port)))
            return True
        except OSError:
            return False


class Runtime:
    def __init__(self, scenario_name: str, seed: int | None = None,
                 camera_hz: float = 30.0, lidar_hz: float = 15.0,
                 world_hz: float = 40.0, metrics_hz: float = 20.0,
                 desired_ratio: float = 0.55, deadband: float = 0.0338,
                 render_hz: float = 15.0):
        self.scenario = build_scenario(scenario_name, seed)
        self.world = World(self.scenario)
        self.camera = SimCamera(self.world)
        self.lidar = LidarSensor(self.world, self.scenario.seed, lidar_hz)
        self.camera_hz = float(camera_hz)
        self.lidar_hz = float(lidar_hz)
        self.world_hz = float(world_hz)
        self.metrics_hz = float(metrics_hz)
        self.render_hz = float(render_hz)
        self.lock = threading.RLock()
        self.control_lock = threading.Lock()
        self.control = {
            "online": False, "healthy": False, "l": 0, "r": 0,
            "state": "--", "label": "--", "front": None, "error": "not started",
            "latency_ms": None, "poll_hz": 0.0, "v": 0.0, "w": 0.0,
            "last_ok": None,
        }
        self.metrics = MetricsRecorder(
            self.world, self.camera, self.lidar, self.get_control,
            desired_ratio, deadband, self.scenario.name, self.scenario.target_pid)
        self.jpeg: bytes | None = None
        self.jpeg_seq = 0
        self.jpeg_cv = threading.Condition()
        self.jpeg_time = 0.0
        self.running = False
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.started_at = time.monotonic()
        self.drive_requests = 0
        self.status_requests = 0
        self.scan_requests = 0
        self._drive_last_t = 0.0
        self._poller: threading.Thread | None = None
        self.policy_url = ""
        self._render_ms = 0.0

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self._stop.clear()
        self.started_at = time.monotonic()
        for fn in (self._world_loop, self._camera_loop, self._lidar_loop,
                   self._metrics_loop):
            th = threading.Thread(target=fn, name=fn.__name__, daemon=True)
            th.start()
            self._threads.append(th)

    def stop(self) -> None:
        self._stop.set()
        self.running = False
        with self.jpeg_cv:
            self.jpeg_cv.notify_all()

    def join(self, timeout: float = 2.0) -> None:
        end = time.monotonic() + timeout
        for th in self._threads:
            th.join(max(0.0, end - time.monotonic()))
        if self._poller is not None:
            self._poller.join(max(0.0, end - time.monotonic()))
        self._threads.clear()

    # -- control ---------------------------------------------------------
    def get_control(self) -> dict:
        with self.control_lock:
            return dict(self.control)

    def set_control(self, **kw) -> None:
        with self.control_lock:
            self.control.update(kw)

    def start_policy_poller(self, policy_url: str, hz: float = 20.0) -> None:
        self.policy_url = policy_url.rstrip("/")
        if self._poller is not None:
            return
        self._poller = threading.Thread(target=self._poll_loop, args=(hz,),
                                        name="_poll_loop", daemon=True)
        self._poller.start()

    def _poll_loop(self, hz: float) -> None:
        sess = requests.Session()
        period = 1.0 / float(hz)
        win_t = time.monotonic()
        win_ok = 0
        while not self._stop.is_set():
            t_start = time.monotonic()
            try:
                r = sess.get(self.policy_url + "/api/state", timeout=0.45)
                r.raise_for_status()
                j = r.json()
                cmd = j.get("cmd") or {}
                lidar = j.get("lidar") or {}
                lat = (time.monotonic() - t_start) * 1000.0
                l = float(cmd.get("left") or 0)
                rr = float(cmd.get("right") or 0)
                with self.control_lock:
                    self.control.update({
                        "online": True,
                        "healthy": bool(j.get("ok")),
                        "l": l, "r": rr,
                        "state": cmd.get("state") or "--",
                        "label": cmd.get("label") or "--",
                        "front": lidar.get("front"),
                        "error": j.get("error"),
                        "latency_ms": round(lat, 2),
                        "v": round((l + rr) * 0.5 / 130.0 * 0.50, 3),
                        "w": round((rr - l) * 0.5 / 130.0 * 1.00, 3),
                        "last_ok": time.time(),
                    })
                win_ok += 1
            except Exception as exc:
                with self.control_lock:
                    self.control.update({"online": False, "healthy": False,
                                         "l": 0, "r": 0, "v": 0.0, "w": 0.0,
                                         "error": f"{type(exc).__name__}: {exc}"})
            now = time.monotonic()
            if now - win_t >= 1.0:
                self.set_control(poll_hz=round(win_ok / (now - win_t), 1))
                win_t, win_ok = now, 0
            sleep_left = period - (time.monotonic() - t_start)
            if sleep_left > 0:
                time.sleep(sleep_left)

    # -- drive / sensors -------------------------------------------------
    def drive(self, l: float, r: float) -> dict:
        now = time.monotonic()
        with self.lock:
            self.world.rover.set_drive(l, r, now)
            self._drive_last_t = now
        self.drive_requests += 1
        return {"ok": True, "l": int(round(l)), "r": int(round(r)),
                "sim": True, "t": round(self.world.t, 2)}

    def enroll_at(self, x: float, y: float) -> dict:
        now = time.monotonic()
        with self.lock:
            return self.camera.target.enroll_at(x, y, self.camera.tracks, now)

    def enroll_track(self, tid: int) -> dict:
        now = time.monotonic()
        with self.lock:
            return self.camera.target.enroll_track(tid, self.camera.tracks, now)

    def clear(self) -> dict:
        with self.lock:
            return self.camera.target.clear()

    def follow_nearest(self) -> dict:
        now = time.monotonic()
        with self.lock:
            return self.camera.target.follow_nearest(self.camera.tracks, now)

    def latest_jpeg(self):
        with self.jpeg_cv:
            return self.jpeg_seq, self.jpeg

    # -- loops -----------------------------------------------------------
    def _world_loop(self) -> None:
        period = 1.0 / self.world_hz
        next_t = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            with self.lock:
                self.world.step(period, now)
            next_t += period
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                if sleep < -0.25:
                    next_t = time.monotonic()

    def _camera_loop(self) -> None:
        period = 1.0 / self.camera_hz
        render_period = 1.0 / self.render_hz
        last_render = 0.0
        next_t = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            with self.lock:
                self.camera.tick(now)
            if now - last_render >= render_period:
                t0 = time.perf_counter()
                with self.lock:
                    status = self.camera.status(now, self.camera_hz)
                    ctrl = self.get_control()
                    front = self.lidar.front()
                    img = render_pov(self.world, self.camera, status, ctrl,
                                     front, self.scenario.name)
                    jpeg = encode_jpeg(img)
                    with self.jpeg_cv:
                        self.jpeg = jpeg
                        self.jpeg_seq += 1
                        self.jpeg_time = now
                        self.jpeg_cv.notify_all()
                self._render_ms = (time.perf_counter() - t0) * 1000.0
                last_render = now
            next_t += period
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            elif sleep < -0.25:
                next_t = time.monotonic()

    def _lidar_loop(self) -> None:
        period = 1.0 / self.lidar_hz
        next_t = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            with self.lock:
                self.lidar.update(self.world.t, now)
            next_t += period
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            elif sleep < -0.25:
                next_t = time.monotonic()

    def _metrics_loop(self) -> None:
        period = 1.0 / self.metrics_hz
        next_t = time.monotonic()
        while not self._stop.is_set():
            self.metrics.tick(self.world.t)
            next_t += period
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            elif sleep < -0.25:
                next_t = time.monotonic()

    # -- dashboard state -------------------------------------------------
    def _fused_estimate(self, cam_est):
        if cam_est is None:
            return None
        scan = self.lidar.scan()
        bearing = cam_est["bearing"]
        amin, inc = scan["angle_min"], scan["angle_increment"]
        best = None
        for i, r in enumerate(scan["ranges"]):
            if r <= 0:
                continue
            rel = wrap(amin + i * inc)
            if abs(wrap(rel - bearing)) <= math.radians(4.0):
                best = r if best is None else min(best, r)
        if best is None:
            return None
        # Reject wildly different returns (e.g. the crate in front of a leg).
        if not (0.45 * cam_est["range"] <= best <= 1.6 * cam_est["range"]):
            return None
        a = self.world.rover.theta + bearing
        return {"x": self.world.rover.x + best * math.cos(a),
                "y": self.world.rover.y + best * math.sin(a),
                "range": best, "bearing": bearing, "method": "vision bearing + lidar range"}

    def simstate(self) -> dict:
        with self.lock:
            w = self.world
            rover = {"x": round(w.rover.x, 3), "y": round(w.rover.y, 3),
                     "theta": round(w.rover.theta, 3),
                     "l": round(w.rover.l, 1), "r": round(w.rover.r, 1),
                     "v": round(w.rover.v, 3), "w": round(w.rover.w, 3)}
            people = []
            for p in w.persons:
                people.append({"pid": p.pid, "role": p.role,
                               "x": round(p.x, 3), "y": round(p.y, 3),
                               "visible": bool(w.camera_visible(p, w.t))})
            obstacles = []
            for o in w.obstacles:
                if hasattr(o, "w"):
                    obstacles.append({"kind": "rect", "name": o.name,
                                      "cx": o.cx, "cy": o.cy, "w": o.w, "h": o.h,
                                      "active": o.active(w.t),
                                      "blocks_camera": o.blocks_camera,
                                      "blocks_lidar": o.blocks_lidar})
                else:
                    obstacles.append({"kind": "circle", "name": o.name,
                                      "cx": o.cx, "cy": o.cy, "r": o.r,
                                      "active": o.active(w.t),
                                      "blocks_camera": o.blocks_camera,
                                      "blocks_lidar": o.blocks_lidar})
            walls = [{"kind": "rect", "name": wl.name, "cx": wl.cx, "cy": wl.cy,
                      "w": wl.w, "h": wl.h, "active": True,
                      "blocks_camera": True, "blocks_lidar": True}
                     for wl in w.walls]
            scan = self.lidar.scan()
            front = self.lidar.front()
            cam_view = self.camera.metrics_view()
            cam_est = self.camera.target_estimate()
            fused = self._fused_estimate(cam_est)
            camera_fps = self.camera.fps()
            camera_frames = self.camera.frames
            lidar_hz = self.lidar.rate_hz()
            lidar_seq = self.lidar.seq
            trails = [
                {"name": "rover", "color": "#8ee6b0",
                 "points": list(self.metrics.trail_rover)},
                {"name": "target", "color": "#ff8a3d",
                 "points": list(self.metrics.trail_target)},
            ]
            metrics = self.metrics.snapshot()
            t = round(w.t, 2)
            title = self.scenario.title
            duration = self.scenario.duration
            criteria = self.scenario.criteria
        ctrl = self.get_control()
        return {
            "ok": True,
            "scenario": self.scenario.name,
            "title": title,
            "duration": duration,
            "t": t,
            "wall_elapsed": round(time.monotonic() - self.started_at, 1),
            "running": self.running,
            "gt": {"rover": rover, "people": people,
                   "obstacles": obstacles, "walls": walls},
            "lidar": {"seq": scan["seq"], "angle_min": scan["angle_min"],
                      "angle_increment": scan["angle_increment"],
                      "ranges": scan["ranges"], "front": front},
            "camera": cam_view,
            "estimates": {"camera": cam_est, "fused": fused},
            "control": ctrl,
            "metrics": metrics,
            "sensors": {
                "camera_fps": round(camera_fps, 2),
                "camera_frames": camera_frames,
                "lidar_hz": round(lidar_hz, 2),
                "lidar_seq": lidar_seq,
                "controller_hz": ctrl.get("poll_hz"),
                "status_latency_ms": metrics.get("status_latency_ms"),
                "rss_mb": metrics.get("rss_mb"),
                "peak_rss_mb": metrics.get("peak_rss_mb"),
                "render_ms": round(self._render_ms, 2),
                "policy_connected": bool(ctrl.get("online")),
            },
            "trails": trails,
            "criteria": criteria,
        }


# ---------------------------------------------------------------------------
# HTTP handlers
# ---------------------------------------------------------------------------
class _Base(BaseHTTPRequestHandler):
    runtime: Runtime = None  # type: ignore

    def log_message(self, *a):
        pass

    def _json(self, obj, code: int = 200):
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

    def _bytes(self, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _body(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return {}


class CameraHandler(_Base):
    def _drive(self, l, r):
        self._json(self.runtime.drive(l, r))

    def do_GET(self):
        p = urlparse(self.path)
        path = p.path
        rt = self.runtime
        if path in ("/api/status", "/status.json"):
            rt.status_requests += 1
            with rt.lock:
                st = rt.camera.status(time.monotonic(), rt.camera_hz)
            st["sim"] = {"scenario": rt.scenario.name, "t": round(rt.world.t, 2)}
            self._json(st)
        elif path in ("/api/frame.jpg", "/snapshot.jpg"):
            _seq, jpeg = rt.latest_jpeg()
            if jpeg is None:
                self._json({"ok": False, "error": "no frame yet"}, 503)
            else:
                self._bytes(jpeg, "image/jpeg")
        elif path in ("/stream", "/video"):
            self._stream()
        elif path == "/drive":
            q = parse_qs(p.query)
            try:
                l = float(q.get("l", [0])[0])
                r = float(q.get("r", [0])[0])
            except ValueError:
                self._json({"ok": False, "error": "l and r must be numbers"}, 400)
                return
            self._drive(l, r)
        elif path in ("/healthz", "/api/health"):
            self._json({"ok": True, "sim": True})
        else:
            self._json({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        b = self._body()
        rt = self.runtime
        if path == "/drive":
            self._drive(float(b.get("l", 0)), float(b.get("r", 0)))
        elif path == "/api/enroll":
            x, y = b.get("x"), b.get("y")
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                self._json({"ok": False, "error": "x and y numbers required"}, 400)
                return
            self._json(rt.enroll_at(float(x), float(y)))
        elif path == "/api/enroll_track":
            tid = b.get("id")
            if not isinstance(tid, (int, float)):
                self._json({"ok": False, "error": "id required"}, 400)
                return
            self._json(rt.enroll_track(int(tid)))
        elif path == "/api/clear":
            self._json(rt.clear())
        elif path == "/api/follow_nearest":
            self._json(rt.follow_nearest())
        else:
            self._json({"ok": False, "error": "not found"}, 404)

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        seq = -1
        try:
            while self.runtime.running:
                with self.runtime.jpeg_cv:
                    if self.runtime.jpeg_seq == seq:
                        self.runtime.jpeg_cv.wait(0.5)
                    seq = self.runtime.jpeg_seq
                    jpeg = self.runtime.jpeg
                if jpeg is None:
                    continue
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


class LidarHandler(_Base):
    def do_GET(self):
        path = urlparse(self.path).path
        rt = self.runtime
        if path == "/api/scan":
            rt.scan_requests += 1
            self._json(rt.lidar.scan())
        elif path == "/api/info":
            self._json(rt.lidar.info())
        elif path == "/api/frame":
            body = rt.lidar.xyz_bytes()
            self._bytes(body, "application/octet-stream", {
                "X-Seq": str(rt.lidar.seq),
                "X-Count": str(rt.lidar.points),
            })
        elif path in ("/healthz", "/api/health"):
            self._json({"ok": True, "sim": True})
        elif path in ("/", "/index.html"):
            self._json({"ok": True, "sim": True,
                        "endpoints": ["/api/scan", "/api/info", "/api/frame"]})
        else:
            self._json({"ok": False, "error": "not found"}, 404)


class DashboardHandler(_Base):
    def do_GET(self):
        path = urlparse(self.path).path
        rt = self.runtime
        if path in ("/", "/index.html"):
            self._bytes(DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/simstate":
            self._json(rt.simstate())
        elif path in ("/camera.jpg", "/api/frame.jpg"):
            _seq, jpeg = rt.latest_jpeg()
            if jpeg is None:
                self._json({"ok": False, "error": "no frame yet"}, 503)
            else:
                self._bytes(jpeg, "image/jpeg")
        elif path == "/healthz":
            self._json({"ok": True, "sim": True})
        else:
            self._json({"ok": False, "error": "not found"}, 404)


def _make_server(port: int, handler) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), handler)
    srv.daemon_threads = True
    return srv


def start_servers(runtime: Runtime, ports: dict | None = None) -> dict:
    """Bind the three HTTP servers.  Raises OSError if a port is taken."""
    ports = {**DEFAULT_PORTS, **(ports or {})}
    for name, port in ports.items():
        if not port_free(port):
            raise OSError(f"port {port} ({name}) is already in use")
    out = {}
    for name, handler in (("camera", CameraHandler), ("lidar", LidarHandler),
                          ("dashboard", DashboardHandler)):
        cls = type(f"{name.title()}Handler", (handler,), {"runtime": runtime})
        srv = _make_server(ports[name], cls)
        th = threading.Thread(target=srv.serve_forever, name=f"http_{name}",
                              daemon=True)
        th.start()
        out[name] = {"server": srv, "thread": th,
                     "port": srv.server_address[1]}
    return out


def stop_servers(servers: dict) -> None:
    for entry in servers.values():
        try:
            entry["server"].shutdown()
        except Exception:
            pass
        try:
            entry["server"].server_close()
        except Exception:
            pass
        try:
            entry["thread"].join(timeout=1.0)
        except Exception:
            pass
