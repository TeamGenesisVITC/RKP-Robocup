"""Hot-reloadable camera <-> LiDAR extrinsics.

File schema (``fusion/extrinsics.json``)::

    {
      "yaw_offset_deg": 0.0,
      "translation_m": [0.0, 0.0, 0.0],
      "updated": "2026-12-02T09:00:00+00:00"
    }

``yaw_offset_deg`` is the LiDAR yaw in the camera frame, CCW positive (ROS
convention).  A point at LiDAR angle ``a`` gets camera bearing
``-(a + yaw_offset_deg)``.  Translation is the LiDAR origin in the camera
frame in metres; the 2D point is rotated and translated before bearing/range
association.
"""

from __future__ import annotations

import json
import math
import os
import threading
from datetime import datetime, timezone
from typing import Sequence


def _finite(x, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class Extrinsics:
    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self._lock = threading.RLock()
        self.yaw_offset_deg = 0.0
        self.translation_m = [0.0, 0.0, 0.0]
        self.updated: str | None = None
        self.source = "default"
        self.error: str | None = None
        self.mtime_ns: int | None = None
        self.reloaded_at: float | None = None
        self.extra: dict = {}
        self._stamp: tuple[int, int] | None = None
        self.reload_if_changed(force=True)

    # -- reading ---------------------------------------------------------
    def reload_if_changed(self, force: bool = False) -> bool:
        """Read the file when its (mtime_ns, size) changes.  Never raises."""
        with self._lock:
            try:
                st = os.stat(self.path)
            except OSError:
                if force or self._stamp is not None:
                    self.yaw_offset_deg = 0.0
                    self.translation_m = [0.0, 0.0, 0.0]
                    self.updated = None
                    self.source = "default"
                    self.error = None
                    self.mtime_ns = None
                    self.reloaded_at = None
                    self.extra = {}
                    self._stamp = None
                return force
            stamp = (int(st.st_mtime_ns), int(st.st_size))
            if not force and stamp == self._stamp:
                return False
            self._stamp = stamp
            self.mtime_ns = stamp[0]
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if not isinstance(data, dict):
                    raise ValueError("extrinsics JSON must be an object")
                yaw = _wrap180(_finite(data.get("yaw_offset_deg", 0.0)))
                raw_t = data.get("translation_m", [0.0, 0.0, 0.0])
                if not isinstance(raw_t, (list, tuple)) or len(raw_t) != 3:
                    raise ValueError("translation_m must be [x, y, z]")
                trans = [_finite(v) for v in raw_t]
                self.yaw_offset_deg = yaw
                self.translation_m = trans
                self.updated = (str(data.get("updated")) if data.get("updated")
                                else None)
                self.extra = {k: v for k, v in data.items()
                              if k not in ("yaw_offset_deg", "translation_m",
                                           "updated")}
                self.source = "file"
                self.error = None
            except Exception as exc:  # fail soft, keep last good values
                self.error = f"{type(exc).__name__}: {exc}"
                self.source = "file (invalid, using last good)"
            self.reloaded_at = datetime.now(timezone.utc).timestamp()
            return True

    # -- writing ---------------------------------------------------------
    def write(self, yaw_offset_deg: float | None = None,
              translation_m: Sequence[float] | None = None) -> dict:
        """Atomically write the file (used by the dashboard / calibration)."""
        with self._lock:
            yaw = self.yaw_offset_deg if yaw_offset_deg is None else yaw_offset_deg
            trans = (list(self.translation_m) if translation_m is None
                     else list(translation_m))
            yaw_f = _finite(yaw)
            if abs(yaw_f) > 3600.0:
                raise ValueError("yaw_offset_deg out of range")
            if len(trans) != 3 or any(not math.isfinite(_finite(v, float("nan")))
                                      for v in trans):
                raise ValueError("translation_m must be three finite numbers")
            # Preserve extra fields written by the calibration tool (e.g. a
            # "source" tag); the dashboard yaw write must not erase them.
            payload = dict(self.extra)
            payload.update({
                "yaw_offset_deg": round(_wrap180(yaw_f), 4),
                "translation_m": [round(float(v), 4) for v in trans],
                "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
            parent = os.path.dirname(self.path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
                fh.write("\n")
            os.replace(tmp, self.path)
            self._stamp = None
            self.reload_if_changed(force=True)
            return payload

    def as_dict(self) -> dict:
        with self._lock:
            return {
                "path": self.path,
                "yaw_offset_deg": round(self.yaw_offset_deg, 4),
                "translation_m": [round(float(v), 4) for v in self.translation_m],
                "updated": self.updated,
                "source": self.source,
                "error": self.error,
                "mtime_ns": self.mtime_ns,
            }


__all__ = ["Extrinsics"]
