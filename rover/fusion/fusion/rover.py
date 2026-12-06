"""Optional 10 Hz rover link with a dead-man-safe gate.

Actuation is OFF unless ``--rover`` is explicitly configured.  When enabled,
``/drive?l=&r=`` is sent at 10 Hz *only while a fused track exists*
(CAMERA / CAMERA+LIDAR / LIDAR_ONLY).  On LOST the link stops sending, so the
ESP32's 400 ms dead-man stops the motors; stale duties are never transmitted.
A final zero is sent on shutdown only if a track was active.
"""

from __future__ import annotations

import threading
import time
from urllib.parse import urlparse

import requests


class RoverLink:
    def __init__(self, url: str = "", hz: float = 10.0,
                 stale_after_s: float = 0.60, timeout_s: float = 0.20):
        url = str(url or "").strip().rstrip("/")
        if url:
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError(f"invalid rover URL: {url!r}")
        self.url = url
        self.enabled = bool(url)
        self.drive_url = (url if url.endswith("/drive") else url + "/drive") if url else ""
        self.period = 1.0 / max(1.0, min(50.0, float(hz)))
        self.stale_after_s = max(0.2, float(stale_after_s))
        self.timeout_s = max(0.05, float(timeout_s))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._l = 0
        self._r = 0
        self._t: float | None = None
        self._has_track = False
        self._method = "POST"
        self._sent = 0
        self._skipped_no_track = 0
        self._skipped_stale = 0
        self._last_ok: bool | None = None
        self._last_error: str | None = None
        self._last_sent_t: float | None = None
        self._last_duties: tuple[int, int] | None = None

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="rover-link",
                                        daemon=True)
        self._thread.start()

    def submit(self, left: int, right: int, has_track: bool) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._l = max(-180, min(180, int(left)))
            self._r = max(-180, min(180, int(right)))
            self._t = time.monotonic()
            self._has_track = bool(has_track)

    def _run(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            with self._lock:
                l, r = self._l, self._r
                t = self._t
                has_track = self._has_track
            now = time.monotonic()
            if not has_track:
                with self._lock:
                    self._skipped_no_track += 1
            elif t is None or (now - t) > self.stale_after_s:
                with self._lock:
                    self._skipped_stale += 1
            else:
                self._send(l, r)
            delay = self.period - (time.monotonic() - t0)
            if delay > 0:
                self._stop.wait(delay)

    def _send(self, l: int, r: int) -> None:
        params = {"l": int(l), "r": int(r)}
        ok = False
        err = None
        try:
            if self._method == "POST":
                resp = requests.post(self.drive_url, params=params,
                                     json={"l": int(l), "r": int(r)},
                                     timeout=self.timeout_s)
                if resp.status_code in (404, 405):
                    self._method = "GET"
                    resp = requests.get(self.drive_url, params=params,
                                        timeout=self.timeout_s)
            else:
                resp = requests.get(self.drive_url, params=params,
                                    timeout=self.timeout_s)
            ok = 200 <= resp.status_code < 300
            if not ok:
                err = f"HTTP {resp.status_code}"
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        with self._lock:
            self._last_ok = ok
            self._last_error = err
            if ok:
                self._sent += 1
                self._last_sent_t = time.monotonic()
                self._last_duties = (int(l), int(r))

    def status(self) -> dict:
        with self._lock:
            now = time.monotonic()
            return {
                "enabled": self.enabled,
                "url": self.url,
                "method": self._method if self.enabled else None,
                "sending": bool(self.enabled and self._has_track
                                and self._t is not None
                                and (now - self._t) <= self.stale_after_s),
                "has_track": self._has_track,
                "sent": self._sent,
                "skipped_no_track": self._skipped_no_track,
                "skipped_stale": self._skipped_stale,
                "last_ok": self._last_ok,
                "last_error": self._last_error,
                "last_sent_age_s": (None if self._last_sent_t is None
                                    else round(max(0.0, now - self._last_sent_t), 2)),
                "last_duties": list(self._last_duties) if self._last_duties else None,
                "stale_after_s": self.stale_after_s,
            }

    def stop(self) -> None:
        with self._lock:
            was_active = bool(self._has_track)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.enabled and was_active:
            try:
                if self._method == "GET":
                    requests.get(self.drive_url, params={"l": 0, "r": 0},
                                 timeout=self.timeout_s)
                else:
                    requests.post(self.drive_url, params={"l": 0, "r": 0},
                                  json={"l": 0, "r": 0}, timeout=self.timeout_s)
            except Exception:
                pass


__all__ = ["RoverLink"]
