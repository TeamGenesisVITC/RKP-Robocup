"""Pure 2D geometry: camera bearings, scan segmentation, extrinsics, gating.

Conventions
-----------
* ``bearing_deg`` in the fused output is positive to the RIGHT of the camera
  axis, matching the policy's normalised ``ex`` (bbox centre right -> ex > 0).
* A raw LiDAR scan follows the ROS convention: angle 0 = forward, positive =
  counter-clockwise (left).  A LiDAR point ``(x, y)`` (x forward, y left) is
  rotated by ``yaw_offset_deg`` (CCW positive) and translated by
  ``translation_m`` into the camera frame.  The camera-frame bearing is then
  ``atan2(-y, x)`` so that right is positive.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

TAU = 2.0 * math.pi


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def wrap180(deg: float) -> float:
    """Wrap an angle in degrees to (-180, 180]."""
    return (deg + 180.0) % 360.0 - 180.0


def wrap_pi(rad: float) -> float:
    """Wrap an angle in radians to (-pi, pi]."""
    return (rad + math.pi) % TAU - math.pi


def focal_px(width: float, hfov_deg: float) -> float:
    """Horizontal focal length for a rectilinear camera."""
    hfov = math.radians(max(1.0, min(170.0, float(hfov_deg))))
    return (float(width) * 0.5) / math.tan(hfov * 0.5)


def bearing_from_px(px: float, width: float, hfov_deg: float) -> float:
    """Bearing in degrees (right positive) of an image column."""
    if width <= 0:
        return 0.0
    return math.degrees(math.atan2(float(px) - width * 0.5,
                                   focal_px(width, hfov_deg)))


def ex_from_bearing(bearing_deg: float, hfov_deg: float) -> float:
    """Normalised image-plane offset (-1 left .. +1 right) for a bearing."""
    half = math.tan(math.radians(max(1.0, min(170.0, hfov_deg))) * 0.5)
    if half <= 1e-9:
        return 0.0
    return _clamp(math.tan(math.radians(bearing_deg)) / half, -1.0, 1.0)


def bearing_from_ex(ex: float, hfov_deg: float) -> float:
    half = math.tan(math.radians(max(1.0, min(170.0, hfov_deg))) * 0.5)
    return math.degrees(math.atan2(_clamp(ex, -1.0, 1.0) * half, 1.0))


def sensor_xy(range_m: float, angle_ccw_rad: float) -> tuple[float, float]:
    return range_m * math.cos(angle_ccw_rad), range_m * math.sin(angle_ccw_rad)


def to_camera_xy(x: float, y: float, yaw_offset_deg: float,
                 translation_m: Sequence[float] = (0.0, 0.0, 0.0)) -> tuple[float, float]:
    """Rotate a LiDAR point into the camera frame and translate it."""
    yaw = math.radians(yaw_offset_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    tx = float(translation_m[0]) if len(translation_m) > 0 else 0.0
    ty = float(translation_m[1]) if len(translation_m) > 1 else 0.0
    return c * x - s * y + tx, s * x + c * y + ty


def camera_bearing_range(x_cam: float, y_cam: float) -> tuple[float, float]:
    """Camera-frame point -> (bearing right-positive deg, planar range m)."""
    return math.degrees(math.atan2(-y_cam, x_cam)), math.hypot(x_cam, y_cam)


# --------------------------------------------------------------------------- #
# Scan view / clustering
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ScanView:
    angle_min: float
    angle_increment: float
    ranges: tuple[float, ...]
    range_min: float = 0.05
    range_max: float = 12.0
    seq: int | None = None

    @property
    def n(self) -> int:
        return len(self.ranges)

    @classmethod
    def from_payload(cls, payload: dict) -> "ScanView":
        if not isinstance(payload, dict):
            raise ValueError("scan payload is not an object")
        ranges = payload.get("ranges")
        if not isinstance(ranges, list) or len(ranges) < 24:
            raise ValueError("scan has no usable ranges[]")
        inc = float(payload.get("angle_increment") or 0.0)
        amin = float(payload.get("angle_min") or 0.0)
        if not math.isfinite(inc) or abs(inc) < 1e-6:
            raise ValueError("invalid angle_increment")
        if not math.isfinite(amin):
            raise ValueError("invalid angle_min")
        cleaned: list[float] = []
        for v in ranges[:4096]:
            try:
                f = float(v)
            except (TypeError, ValueError):
                f = 0.0
            cleaned.append(f if math.isfinite(f) else 0.0)
        rmin = float(payload.get("range_min") or 0.05)
        rmax = float(payload.get("range_max") or 12.0)
        if not math.isfinite(rmin) or rmin < 0.0:
            rmin = 0.05
        if not math.isfinite(rmax) or rmax <= rmin:
            rmax = 12.0
        seq = payload.get("seq")
        return cls(angle_min=amin, angle_increment=inc, ranges=tuple(cleaned),
                   range_min=rmin, range_max=rmax,
                   seq=int(seq) if isinstance(seq, (int, float)) else None)

    def valid_samples(self) -> Iterable[tuple[int, float, float]]:
        """Yield (index, angle_ccw_rad, range_m) for finite in-band returns."""
        for i, r in enumerate(self.ranges):
            if r <= 0.0 or not math.isfinite(r):
                continue
            if r < self.range_min or r > self.range_max:
                continue
            yield i, wrap_pi(self.angle_min + i * self.angle_increment), r

    def point_camera(self, index: int, range_m: float, yaw_offset_deg: float,
                     translation_m: Sequence[float]) -> tuple[float, float, float]:
        """Camera-frame (x, y, bearing_deg_right) for one scan index."""
        ang = wrap_pi(self.angle_min + index * self.angle_increment)
        x, y = sensor_xy(range_m, ang)
        xc, yc = to_camera_xy(x, y, yaw_offset_deg, translation_m)
        return xc, yc, math.degrees(math.atan2(-yc, xc))


@dataclass
class Cluster:
    id: int
    points: int
    raw_bearing_deg: float      # LiDAR CCW, before extrinsics
    range_m: float              # median range in the cluster
    min_range_m: float
    max_range_m: float
    span_deg: float
    first_index: int
    last_index: int


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def _circular_mean(angles: list[float]) -> float:
    if not angles:
        return 0.0
    s = sum(math.sin(a) for a in angles)
    c = sum(math.cos(a) for a in angles)
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return angles[0]
    return math.atan2(s, c)


def cluster_scan(scan: ScanView, gap_deg: float = 5.0,
                 min_points: int = 3, jump_m: float = 0.75,
                 max_span_deg: float = 20.0) -> list[Cluster]:
    """Segment valid scan runs into compact angular clusters.

    A run continues while the index gap to the previous valid sample is at most
    ``gap_deg`` **and** the radial jump is at most ``jump_m`` (a person in front
    of a wall is a sharp jump).  Runs that meet across the -pi/+pi seam are
    merged.  Long walls are cut into ``max_span_deg`` chunks so a 160-degree
    wall does not become one unusable "cluster".  Clusters with fewer than
    ``min_points`` returns are discarded.
    """
    samples = list(scan.valid_samples())
    if not samples:
        return []
    gap_rad = math.radians(max(0.25, float(gap_deg)))
    gap_steps = max(1, int(round(gap_rad / abs(scan.angle_increment))))
    jump = max(0.05, float(jump_m))

    runs: list[list[tuple[int, float, float]]] = []
    for sample in samples:
        if (runs and sample[0] - runs[-1][-1][0] <= gap_steps
                and abs(sample[2] - runs[-1][-1][2]) <= jump):
            runs[-1].append(sample)
        else:
            runs.append([sample])

    # Merge the first and last run when the scan wraps through +/-pi.
    if len(runs) > 1:
        first, last = runs[0], runs[-1]
        if first[0][0] == 0 and last[-1][0] == scan.n - 1:
            seam_gap = (first[0][1] + TAU) - last[-1][1]
            if (0.0 < seam_gap <= gap_rad
                    and abs(first[0][2] - last[-1][2]) <= jump):
                runs[0] = last + first
                runs.pop()

    max_span = math.radians(max(2.0, float(max_span_deg))) if max_span_deg else 0.0
    if max_span > 0.0:
        chunks: list[list[tuple[int, float, float]]] = []
        for run in runs:
            current: list[tuple[int, float, float]] = []
            for sample in run:
                if not current:
                    current = [sample]
                    continue
                span = abs(wrap_pi(sample[1] - current[0][1]))
                if span > max_span:
                    chunks.append(current)
                    current = [sample]
                else:
                    current.append(sample)
            if current:
                chunks.append(current)
        runs = chunks

    clusters: list[Cluster] = []
    for run in runs:
        if len(run) < max(1, int(min_points)):
            continue
        angles = [a for _, a, _ in run]
        ranges = [r for _, _, r in run]
        mean_a = _circular_mean(angles)
        devs = [wrap_pi(a - mean_a) for a in angles]
        span = math.degrees(max(devs) - min(devs)) if devs else 0.0
        clusters.append(Cluster(
            id=len(clusters),
            points=len(run),
            raw_bearing_deg=math.degrees(mean_a),
            range_m=_median(ranges),
            min_range_m=min(ranges),
            max_range_m=max(ranges),
            span_deg=span,
            first_index=run[0][0],
            last_index=run[-1][0],
        ))
    return clusters


def cluster_to_camera(cluster: Cluster, yaw_offset_deg: float,
                      translation_m: Sequence[float],
                      hfov_deg: float) -> dict:
    """Transform a LiDAR-frame cluster into the camera frame."""
    x, y = sensor_xy(cluster.range_m, math.radians(cluster.raw_bearing_deg))
    xc, yc = to_camera_xy(x, y, yaw_offset_deg, translation_m)
    bearing, rng = camera_bearing_range(xc, yc)
    return {
        "id": cluster.id,
        "points": cluster.points,
        "raw_bearing_deg": round(math.degrees(wrap_pi(math.radians(cluster.raw_bearing_deg))), 2),
        "bearing_deg": round(bearing, 2),
        "range_m": round(rng, 3),
        "min_range_m": round(cluster.min_range_m, 3),
        "max_range_m": round(cluster.max_range_m, 3),
        "span_deg": round(cluster.span_deg, 2),
        "ex": round(ex_from_bearing(bearing, hfov_deg), 3),
        "x_m": round(xc, 3),
        "y_m": round(yc, 3),
        "first_index": cluster.first_index,
        "last_index": cluster.last_index,
    }


def front_clearance(scan: ScanView, yaw_offset_deg: float,
                    translation_m: Sequence[float],
                    half_angle_deg: float = 30.0) -> tuple[float | None, int]:
    """Minimum range in the forward sector, after extrinsics."""
    half = abs(float(half_angle_deg))
    best: float | None = None
    n = 0
    for index, _angle, r in scan.valid_samples():
        xc, yc, bearing = scan.point_camera(index, r, yaw_offset_deg, translation_m)
        if abs(bearing) <= half:
            n += 1
            rng = math.hypot(xc, yc)
            if best is None or rng < best:
                best = rng
    return best, n


# --------------------------------------------------------------------------- #
# Association
# --------------------------------------------------------------------------- #

def associate_camera(cam_bearing_deg: float, cam_distance_m: float | None,
                     clusters: Sequence[dict], gate_deg: float = 25.0,
                     gate_m: float = 1.2, use_range: bool = True) -> dict:
    """Gate camera bearing/range against LiDAR clusters.

    ``clusters`` are camera-frame cluster dicts (``bearing_deg`` right
    positive, ``range_m``).  The best candidate minimises normalised angular
    error plus normalised range error.
    """
    angle_cands: list[dict] = []
    for c in clusters:
        try:
            diff = abs(wrap180(float(c["bearing_deg"]) - float(cam_bearing_deg)))
        except (KeyError, TypeError, ValueError):
            continue
        d = dict(c)
        d["angle_error_deg"] = round(diff, 3)
        angle_cands.append(d)
    angle_cands = [c for c in angle_cands if c["angle_error_deg"] <= gate_deg]

    range_gated = bool(use_range and cam_distance_m is not None)
    if range_gated:
        cands = [c for c in angle_cands
                 if abs(float(c["range_m"]) - float(cam_distance_m)) <= gate_m]
        for c in cands:
            c["range_error_m"] = round(abs(float(c["range_m"]) - float(cam_distance_m)), 3)
    else:
        cands = angle_cands

    if not cands:
        reason = "angle_gate" if not angle_cands else "range_gate"
        return {"cluster": None, "reason": reason,
                "angle_candidates": len(angle_cands),
                "range_candidates": 0, "range_gated": range_gated}

    def score(c: dict) -> float:
        s = c["angle_error_deg"] / max(1e-6, gate_deg)
        if range_gated:
            s += c.get("range_error_m", 0.0) / max(1e-6, gate_m)
        return s

    best = min(cands, key=score)
    return {"cluster": best, "reason": "matched",
            "angle_candidates": len(angle_cands),
            "range_candidates": len(cands), "range_gated": range_gated}


__all__ = [
    "TAU", "wrap180", "wrap_pi", "focal_px", "bearing_from_px",
    "ex_from_bearing", "bearing_from_ex", "sensor_xy", "to_camera_xy",
    "camera_bearing_range", "ScanView", "Cluster", "cluster_scan",
    "cluster_to_camera", "front_clearance", "associate_camera",
]
