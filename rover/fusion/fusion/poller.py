"""Non-blocking JSON pollers for the camera tracker and LiDAR bridge.

Each source has its own thread and its own HTTP session, so a slow camera can
never stall the LiDAR feed (or the control tick).  Base URLs can be changed at
runtime; in-flight responses from an old URL are discarded.
"""

from __future__ import annotations

import json
import threading
import time
from urllib.parse import urlparse

import requests

from .engine import FusionEngine


def normalize_url(url: str) -> str:
    u = str(url or "").strip().rstrip("/")
    parsed = urlparse(u)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid base URL: {url!r}")
    if any(ch.isspace() for ch in u):
        raise ValueError("URL must not contain whitespace")
    return u


class JsonPoller(threading.Thread):
    """Poll ``base + path`` at a fixed rate and hand the JSON to a callback."""

    def __init__(self, name: str, base_url: str, path: str, hz: float,
                 callback, timeout: float = 0.60):
        super().__init__(name=f"poll-{name}", daemon=True)
        self.name = name
        self.base_url = normalize_url(base_url)
        self.path = path
        self.period = 1.0 / max(1.0, min(30.0, float(hz)))
        self.callback = callback
        self.timeout = timeout
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._url = self.base_url
        self._generation = 0
        self._last_ok_t: float | None = None
        self._last_error: str | None = None
        self._polls = 0
        self._errors = 0
        self._session = requests.Session()

    # -- configuration ---------------------------------------------------
    def set_url(self, url: str) -> bool:
        new = normalize_url(url)
        with self._lock:
            if new == self._url:
                return False
            self._url = new
            self._generation += 1
            self._last_error = None
        return True

    def status(self) -> dict:
        with self._lock:
            return {
                "name": self.name,
                "url": self._url,
                "polls": self._polls,
                "errors": self._errors,
                "last_ok_age_s": (None if self._last_ok_t is None
                                  else round(max(0.0, time.monotonic()
                                                 - self._last_ok_t), 2)),
                "last_error": self._last_error,
            }

    # -- loop ------------------------------------------------------------
    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            with self._lock:
                url = self._url
                gen = self._generation
            try:
                r = self._session.get(url + self.path, timeout=self.timeout)
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                payload = r.json()
                if not isinstance(payload, dict):
                    raise RuntimeError("JSON is not an object")
            except Exception as exc:
                now = time.monotonic()
                with self._lock:
                    self._polls += 1
                    self._errors += 1
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    if gen != self._generation:
                        continue
                self.callback(None, now, self._last_error, url)
            else:
                now = time.monotonic()
                with self._lock:
                    self._polls += 1
                    self._last_ok_t = now
                    self._last_error = None
                    if gen != self._generation:
                        continue
                self.callback(payload, now, None, url)
            elapsed = time.monotonic() - t0
            delay = self.period - elapsed
            if delay > 0:
                self._stop.wait(delay)


class LidarPoller(JsonPoller):
    """Poll /api/scan and /api/info, then deposit both into the engine."""

    def __init__(self, base_url: str, hz: float, engine: FusionEngine,
                 timeout: float = 0.60):
        self._engine = engine
        self._last_info: dict | None = None
        super().__init__("lidar", base_url, "/api/scan", hz,
                         self._deliver, timeout=timeout)

    def _deliver(self, scan, t, error, url) -> None:
        if scan is None:
            self._engine.ingest_lidar(None, None, t=t, error=error, url=url)
            return
        info: dict | None = None
        try:
            r = self._session.get(url + "/api/info", timeout=self.timeout)
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict):
                    info = self._last_info = data
        except Exception:
            info = self._last_info
        if info is None:
            info = self._last_info
        self._engine.ingest_lidar(scan, info, t=t, error=None, url=url)


class CameraPoller(JsonPoller):
    def __init__(self, base_url: str, hz: float, engine: FusionEngine,
                 timeout: float = 0.60):
        super().__init__("camera", base_url, "/api/status", hz,
                         engine.ingest_camera, timeout=timeout)


class Ticker(threading.Thread):
    """Run ``engine.tick`` at a fixed rate and hand the state to a callback."""

    def __init__(self, engine: FusionEngine, hz: float, on_tick=None):
        super().__init__(name="fusion-tick", daemon=True)
        self.engine = engine
        self.period = 1.0 / max(1.0, min(60.0, float(hz)))
        self.on_tick = on_tick
        self._stop = threading.Event()
        self.error: str | None = None

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                state = self.engine.tick()
                self.error = None
                if self.on_tick is not None:
                    self.on_tick(state)
            except Exception as exc:  # never kill the control loop
                self.error = f"{type(exc).__name__}: {exc}"
            delay = self.period - (time.monotonic() - t0)
            if delay > 0:
                self._stop.wait(delay)


__all__ = ["normalize_url", "JsonPoller", "CameraPoller", "LidarPoller", "Ticker"]
