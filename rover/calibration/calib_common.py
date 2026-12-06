"""Shared helpers for camera <-> LiDAR calibration tools.

Coordinate conventions used everywhere in this folder
-----------------------------------------------------
Rover / LiDAR world (both tools agree on this):
    +X forward, +Y left, +Z up.  A bearing is ``atan2(y, x)`` in degrees:
    0 = straight ahead, +90 = left, -90 = right.

D435 optical frame (only used while building the camera cloud):
    +X right, +Y down, +Z forward (into the scene).

The D435 optical cloud is converted to the rover frame with

    x_rover =  z_opt
    y_rover = -x_opt
    z_rover = -y_opt

before any registration.

Extrinsics semantics (shared schema, consumed by the fusion dashboard):

    yaw_offset_deg     : LiDAR yaw in the camera frame, CCW positive (ROS).
                         A LiDAR angle ``a`` becomes camera bearing
                         ``-(a + yaw_offset_deg)`` in the fused output, which
                         is right-positive.
    translation_m      : LiDAR origin in the camera frame, metres.

Internally the calibration tools estimate the inverse, camera -> LiDAR:

    p_lidar = R_cam_to_lidar @ p_camera + t_cam_to_lidar

and convert at the boundary:

    yaw_offset_deg = -yaw(R_cam_to_lidar)
    translation_m  = -R_cam_to_lidar.T @ t_cam_to_lidar

For the yaw-only bearing tool the translation is [0, 0, 0] because a single
bearing cannot observe it.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_SOURCES = ("bearing", "icp")


class CalibError(RuntimeError):
    """A user-actionable calibration failure."""


class BusyError(CalibError):
    """The D435 is owned by another process (normally the tracker on 8099)."""


# ---------------------------------------------------------------------------
# small math helpers
# ---------------------------------------------------------------------------
def wrap_deg(angle: float) -> float:
    """Wrap an angle to (-180, 180]."""
    return (float(angle) + 180.0) % 360.0 - 180.0


def ang_diff_deg(a: float, b: float) -> float:
    """Signed shortest rotation from ``b`` to ``a`` in degrees."""
    return wrap_deg(float(a) - float(b))


def deg(rad: float) -> float:
    return float(rad) * 180.0 / math.pi


def rad(degrees: float) -> float:
    return float(degrees) * math.pi / 180.0


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def rot_z(yaw_deg: float):
    """3x3 rotation about +Z (row-vector convention, p' = R @ p)."""
    import numpy as np

    c, s = math.cos(rad(yaw_deg)), math.sin(rad(yaw_deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def shared_yaw_from_cam_to_lidar(yaw_deg: float) -> float:
    """Convert camera->LiDAR yaw to the fusion schema (LiDAR-in-camera, CCW+)."""
    return -wrap_deg(yaw_deg)


def shared_translation_from_cam_to_lidar(yaw_deg: float, translation_m,
                                         rotation=None) -> list[float]:
    """LiDAR origin in the camera frame from a camera->LiDAR transform."""
    import numpy as np

    R = (np.asarray(rotation, dtype=float) if rotation is not None
         else rot_z(yaw_deg))
    t = np.asarray(translation_m, dtype=float)
    return (-(R.T @ t)).tolist()


# ---------------------------------------------------------------------------
# HTTP (stdlib only; the bearing tool has no third-party requirements)
# ---------------------------------------------------------------------------
def http_get_bytes(url: str, timeout: float = 2.5) -> bytes:
    req = urllib.request.Request(url, headers={"Cache-Control": "no-store"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        raise CalibError(f"HTTP {exc.code} from {url}") from exc
    except urllib.error.URLError as exc:
        raise CalibError(f"cannot reach {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise CalibError(f"timeout after {timeout:.1f}s talking to {url}") from exc


def http_get_json(url: str, timeout: float = 2.5) -> dict:
    raw = http_get_bytes(url, timeout=timeout)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CalibError(f"invalid JSON from {url}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CalibError(f"expected a JSON object from {url}")
    return payload


def join_url(base: str, path: str) -> str:
    return base.rstrip("/") + path


# ---------------------------------------------------------------------------
# extrinsics schema
# ---------------------------------------------------------------------------
def iso_now() -> str:
    return (datetime.now(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z"))


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_extrinsics_path() -> Path:
    return repo_root() / "fusion" / "extrinsics.json"


def make_extrinsics(yaw_offset_deg: float, translation_m, source: str) -> dict:
    """Validate and build the shared-schema dict (no I/O)."""
    if source not in SCHEMA_SOURCES:
        raise ValueError(f"source must be one of {SCHEMA_SOURCES}")
    yaw = float(yaw_offset_deg)
    if not math.isfinite(yaw):
        raise CalibError("yaw offset is not finite")
    if not (-180.0 <= yaw <= 180.0):
        raise CalibError(f"yaw offset {yaw:.3f} deg outside [-180, 180]")
    try:
        t = [float(v) for v in translation_m]
    except (TypeError, ValueError) as exc:
        raise CalibError(f"translation_m must be three numbers: {exc}") from exc
    if len(t) != 3 or not all(math.isfinite(v) for v in t):
        raise CalibError("translation_m must be three finite numbers")
    return {
        "yaw_offset_deg": round(yaw, 4),
        "translation_m": [round(v, 5) for v in t],
        "updated": iso_now(),
        "source": source,
    }


def load_extrinsics(path: str | os.PathLike) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    validate_extrinsics(payload)
    return payload


def validate_extrinsics(payload: dict) -> None:
    if not isinstance(payload, dict):
        raise CalibError("extrinsics file is not a JSON object")
    missing = {"yaw_offset_deg", "translation_m", "updated", "source"} - payload.keys()
    if missing:
        raise CalibError(f"extrinsics missing keys: {sorted(missing)}")
    if payload["source"] not in SCHEMA_SOURCES:
        raise CalibError(f"unexpected source {payload['source']!r}")
    make_extrinsics(payload["yaw_offset_deg"], payload["translation_m"],
                    payload["source"])


def write_extrinsics(path: str | os.PathLike, yaw_offset_deg: float,
                     translation_m, source: str, dry_run: bool = False) -> dict:
    """Atomically write the shared schema. Returns the payload."""
    payload = make_extrinsics(yaw_offset_deg, translation_m, source)
    if dry_run:
        return payload
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".extrinsics.", suffix=".tmp",
                               dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return payload
