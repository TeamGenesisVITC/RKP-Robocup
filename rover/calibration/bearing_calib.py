#!/usr/bin/env python3
"""Bearing-only camera <-> LiDAR yaw calibration.

Works with the *live* stack and does not touch the D435:

    person_follow app  ->  http://127.0.0.1:8099/api/status
    L2 live viewer     ->  http://127.0.0.1:8098/api/scan

Procedure
---------
1. Put the rover on a clear patch of floor with the camera roughly level.
2. Stand on the camera's optical axis (the bbox centre must be near the
   frame centre; ``ex ~= 0``) at a known-ish range (2-4 m is ideal) and hold
   still, facing the rover.
3. Run this tool.  It waits for the tracker to acquire you, captures ~3 s of
   status + 360-degree LiDAR scans, finds the LiDAR cluster nearest the
   camera depth/bearing, and reports the yaw offset with a confidence score.
4. The result is written to the shared schema consumed by the fusion
   dashboard (``fusion/extrinsics.json`` by default), with translation zero.
   The dashboard's ``yaw_offset_deg`` is LiDAR-in-camera (CCW positive), so
   the tool writes the negative of its internal camera->LiDAR yaw; see
   ``calib_common.py`` for the exact conversion.

Exit codes: 0 ok, 2 refused/ambiguous, 3 endpoint failure, 4 usage.

No ROS 2, no Open3D, no pyrealsense2; stdlib only.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from dataclasses import dataclass

from calib_common import (
    CalibError,
    ang_diff_deg,
    clamp,
    deg,
    default_extrinsics_path,
    http_get_json,
    join_url,
    rad,
    shared_yaw_from_cam_to_lidar,
    wrap_deg,
    write_extrinsics,
)

EXIT_OK = 0
EXIT_REFUSED = 2
EXIT_ENDPOINT = 3
EXIT_USAGE = 4

# Nominal D435 colour intrinsics at 640x480.  The app does not publish
# intrinsics yet, so these are scaled by the processed frame size and can be
# overridden on the command line.
NOMINAL_FX_640 = 615.0
NOMINAL_CX_640 = 320.0
NOMINAL_CY_480 = 240.0
NOMINAL_W = 640.0
NOMINAL_H = 480.0


# ---------------------------------------------------------------------------
# LiDAR scan handling
# ---------------------------------------------------------------------------
@dataclass
class Scan:
    seq: int
    angle_min: float          # radians
    angle_increment: float    # radians
    range_min: float
    range_max: float
    ranges: list[float]

    @property
    def inc_deg(self) -> float:
        return deg(self.angle_increment)


@dataclass
class Cluster:
    bearing: float            # degrees, +left
    range_m: float            # median range of members
    spread_deg: float         # angular standard deviation
    radial_std_m: float
    points: int
    angles: list[float]       # member bearings, degrees


def parse_scan(payload: dict) -> Scan:
    try:
        ranges = [float(v) for v in payload["ranges"]]
        seq = int(payload.get("seq", 0))
        angle_min = float(payload["angle_min"])
        inc = float(payload["angle_increment"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibError(f"malformed /api/scan payload: {exc}") from exc
    if not ranges or inc == 0.0:
        raise CalibError("malformed /api/scan payload: empty ranges / zero increment")
    return Scan(
        seq=seq,
        angle_min=angle_min,
        angle_increment=inc,
        range_min=float(payload.get("range_min", 0.05)),
        range_max=float(payload.get("range_max", 12.0)),
        ranges=ranges,
    )


def _circular_mean_deg(angles: list[float]) -> float:
    s = sum(math.sin(rad(a)) for a in angles)
    c = sum(math.cos(rad(a)) for a in angles)
    if abs(s) < 1e-15 and abs(c) < 1e-15:
        return angles[0]
    return wrap_deg(deg(math.atan2(s, c)))


def clusters_from_scan(scan: Scan, gap_deg: float = 2.0,
                       min_points: int = 3, min_range: float = 0.25) -> list[Cluster]:
    """Group occupied polar bins into contiguous angular clusters.

    The L2 viewer serves a 360-bin min-range scan (1 deg bins).  A person is
    a short run of occupied bins; a wall is a long run.  Bins are merged
    across the +/-180 deg seam when the gap is small.
    """
    n = len(scan.ranges)
    occ: list[tuple[int, float]] = []
    for i, r in enumerate(scan.ranges):
        if math.isfinite(r) and min_range <= r <= scan.range_max * 1.0001:
            occ.append((i, r))
    if not occ:
        return []

    runs: list[list[tuple[int, float]]] = []
    cur: list[tuple[int, float]] = []
    for i, r in occ:
        if cur and (i - cur[-1][0]) * scan.inc_deg > gap_deg:
            runs.append(cur)
            cur = []
        cur.append((i, r))
    if cur:
        runs.append(cur)

    if len(runs) > 1:
        first, last = runs[0], runs[-1]
        wrap_gap = (n - last[-1][0] + first[0][0]) * scan.inc_deg
        if wrap_gap <= gap_deg:
            runs = runs[1:-1] + [last + first]

    clusters: list[Cluster] = []
    for run in runs:
        if len(run) < min_points:
            continue
        angles = [wrap_deg(deg(scan.angle_min) + i * scan.inc_deg)
                  for i, _ in run]
        ranges = [r for _, r in run]
        bearing = _circular_mean_deg(angles)
        spread = math.sqrt(sum(ang_diff_deg(a, bearing) ** 2 for a in angles)
                           / len(angles))
        clusters.append(Cluster(
            bearing=bearing,
            range_m=float(statistics.median(ranges)),
            spread_deg=spread,
            radial_std_m=float(statistics.pstdev(ranges)),
            points=len(run),
            angles=angles,
        ))
    return clusters


def separation_deg(cluster: Cluster, others: list[Cluster]) -> float:
    """Smallest angular gap from ``cluster`` to any other cluster."""
    best = 180.0
    for other in others:
        if other is cluster:
            continue
        # Cheap early reject, then exact nearest member angle.
        if abs(ang_diff_deg(other.bearing, cluster.bearing)) > 90.0:
            continue
        gap = min(abs(ang_diff_deg(a, b))
                  for a in cluster.angles for b in other.angles)
        best = min(best, gap)
    return best


def analyse_scan(scan: Scan, cam_bearing: float, cam_range_m: float,
                 gate_deg: float = 25.0, min_points: int = 4,
                 gap_deg: float = 2.0) -> dict:
    """Pick the cluster closest to the camera bearing/depth.

    ``cam_range_m`` is the depth-box median (distance along the optical
    axis), so the expected radial LiDAR range is depth / cos(bearing).
    """
    cos_b = max(0.3, math.cos(rad(cam_bearing)))
    expected_range = cam_range_m / cos_b
    clusters = clusters_from_scan(scan, gap_deg=gap_deg,
                                  min_points=min_points)
    if not clusters:
        return {"ok": False, "reason": "no LiDAR clusters in the scan"}

    lo = max(0.20, expected_range * 0.45 - 0.30)
    hi = expected_range * 1.55 + 0.30
    candidates = [c for c in clusters
                  if abs(ang_diff_deg(c.bearing, cam_bearing)) <= gate_deg
                  and lo <= c.range_m <= hi]
    if not candidates:
        nearest = min(clusters,
                      key=lambda c: abs(ang_diff_deg(c.bearing, cam_bearing)))
        return {
            "ok": False,
            "reason": (f"no cluster within {gate_deg:.0f} deg / "
                       f"{lo:.1f}-{hi:.1f} m of the camera target "
                       f"(nearest: {ang_diff_deg(nearest.bearing, cam_bearing):+.1f} deg, "
                       f"{nearest.range_m:.2f} m)"),
            "clusters": len(clusters),
        }

    def score(c: Cluster) -> float:
        db = abs(ang_diff_deg(c.bearing, cam_bearing)) / max(gate_deg, 1.0)
        dr = abs(c.range_m - expected_range) / max(0.5, 0.18 * expected_range)
        return db * db + dr * dr

    chosen = min(candidates, key=score)
    sep = separation_deg(chosen, clusters)
    rel_err = abs(chosen.range_m - expected_range) / max(expected_range, 0.1)
    yaw = wrap_deg(chosen.bearing - cam_bearing)
    return {
        "ok": True,
        "yaw": yaw,
        "cluster_bearing": chosen.bearing,
        "cluster_range": chosen.range_m,
        "expected_range": expected_range,
        "separation": sep,
        "spread": chosen.spread_deg,
        "radial_std": chosen.radial_std_m,
        "points": chosen.points,
        "rel_range_error": rel_err,
        "clusters": len(clusters),
    }


# ---------------------------------------------------------------------------
# camera status handling
# ---------------------------------------------------------------------------
def intrinsics_for(frame_w: int, frame_h: int, fx_override: float | None,
                   cx_override: float | None,
                   cy_override: float | None) -> tuple[float, float, float]:
    sx = frame_w / NOMINAL_W
    sy = frame_h / NOMINAL_H
    fx = fx_override if fx_override is not None else NOMINAL_FX_640 * sx
    cx = cx_override if cx_override is not None else NOMINAL_CX_640 * sx
    cy = cy_override if cy_override is not None else NOMINAL_CY_480 * sy
    if fx <= 0:
        raise CalibError("fx must be positive")
    return fx, cx, cy


def target_state(status: dict, fx: float, cx: float, cy: float,
                 max_ex: float, fallback_range: float | None) -> dict:
    """Extract bbox centre, normalised offsets and camera depth from status."""
    pipeline = status.get("pipeline") or {}
    size = pipeline.get("frame_size") or [int(NOMINAL_W), int(NOMINAL_H)]
    try:
        fw, fh = int(size[0]), int(size[1])
    except (TypeError, ValueError, IndexError):
        fw, fh = int(NOMINAL_W), int(NOMINAL_H)

    target = status.get("target") or {}
    state = target.get("state")
    bbox = target.get("bbox")
    info = {
        "state": state,
        "frame_size": (fw, fh),
        "bbox": bbox,
        "ex": None,
        "ey": None,
        "bearing": None,
        "depth_m": None,
        "depth_source": None,
        "centered": False,
        "error": None,
    }
    if state != "acquired" or not bbox or len(bbox) != 4:
        info["error"] = f"target state={state!r}; waiting for an acquired target"
        return info
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        info["error"] = "malformed target bbox"
        return info
    if x2 <= x1 or y2 <= y1:
        info["error"] = "empty target bbox"
        return info

    u, v = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    ex = (u - cx) / cx
    ey = (v - cy) / cy
    bearing = deg(math.atan2(cx - u, fx))

    depth_m = None
    depth_source = None
    depth_info = target.get("depth") or {}
    for key in ("distance_m",):
        try:
            value = depth_info.get(key)
        except AttributeError:
            value = None
        if value is not None and math.isfinite(float(value)) and float(value) > 0:
            depth_m = float(value)
            depth_source = "depth"
            break
    if depth_m is None:
        value = target.get("distance_m")
        if value is not None and math.isfinite(float(value)) and float(value) > 0:
            depth_m = float(value)
            depth_source = "depth"
    if depth_m is None and fallback_range is not None:
        depth_m = float(fallback_range)
        depth_source = "cli-range"

    info.update({
        "ex": ex,
        "ey": ey,
        "bearing": bearing,
        "depth_m": depth_m,
        "depth_source": depth_source,
        "centered": abs(ex) <= max_ex,
    })
    if not info["centered"]:
        info["error"] = (f"target is off the optical axis (ex={ex:+.2f}, "
                         f"limit {max_ex:.2f})")
    elif depth_m is None:
        info["error"] = ("target has no metric depth; enable the D435 depth "
                         "stream or pass --range")
    return info


# ---------------------------------------------------------------------------
# capture + aggregation
# ---------------------------------------------------------------------------
def wait_for_position(app_url: str, args, fx: float, cx: float, cy: float,
                      deadline: float) -> dict:
    last_note = 0.0
    last_error = None
    while time.monotonic() < deadline:
        try:
            status = http_get_json(join_url(app_url, "/api/status"),
                                   timeout=args.timeout)
        except CalibError as exc:
            raise CalibError(
                f"{exc}. Is the person-follow app running at {app_url}?") from exc
        info = target_state(status, fx, cx, cy, args.max_ex, args.range)
        if info["centered"] and info["depth_m"] is not None:
            return info
        last_error = info["error"]
        now = time.monotonic()
        if now - last_note >= 1.0:
            print(f"  waiting: {last_error}")
            last_note = now
        time.sleep(0.10)
    raise CalibError("target was not ready before the wait timeout: "
                     f"{last_error}")


def capture(app_url: str, lidar_url: str, args, fx: float, cx: float,
            cy: float, first: dict) -> dict:
    status_url = join_url(app_url, "/api/status")
    scan_url = join_url(lidar_url, "/api/scan")

    t0 = time.monotonic()
    deadline = t0 + args.seconds
    next_print = t0
    last_seq = None
    stale = 0
    cam_samples: list[dict] = []
    scan_results: list[dict] = []
    rejected = {"off_axis": 0, "no_depth": 0, "no_target": 0,
                "no_cluster": 0, "endpoint": 0}

    latest = first
    while time.monotonic() < deadline:
        try:
            latest = target_state(
                http_get_json(status_url, timeout=args.timeout),
                fx, cx, cy, args.max_ex, args.range)
        except CalibError:
            rejected["endpoint"] += 1
            time.sleep(0.12)
            continue

        if latest.get("state") != "acquired":
            rejected["no_target"] += 1
        elif not latest.get("centered"):
            rejected["off_axis"] += 1
        elif latest.get("depth_m") is None:
            rejected["no_depth"] += 1
        else:
            cam_samples.append({
                "t": time.monotonic() - t0,
                "bearing": latest["bearing"],
                "depth": latest["depth_m"],
                "ex": latest["ex"],
                "ey": latest["ey"],
                "source": latest["depth_source"],
            })
            try:
                scan = parse_scan(http_get_json(scan_url,
                                                timeout=args.timeout))
                if last_seq is not None and scan.seq == last_seq:
                    stale += 1
                else:
                    stale = 0
                last_seq = scan.seq
                result = analyse_scan(
                    scan,
                    cam_bearing=latest["bearing"],
                    cam_range_m=latest["depth_m"],
                    gate_deg=args.gate_deg,
                    min_points=args.min_points,
                    gap_deg=args.gap_deg,
                )
                if result.get("ok"):
                    result.update({
                        "t": time.monotonic() - t0,
                        "seq": scan.seq,
                        "cam_bearing": latest["bearing"],
                        "cam_depth": latest["depth_m"],
                        "ex": latest["ex"],
                    })
                    scan_results.append(result)
                else:
                    rejected["no_cluster"] += 1
            except CalibError as exc:
                rejected["endpoint"] += 1
                if args.verbose:
                    print(f"  scan error: {exc}")

        now = time.monotonic()
        if now >= next_print:
            ex = latest.get("ex")
            depth = latest.get("depth_m")
            ex_s = f"{ex:+.2f}" if ex is not None else "  ? "
            d_s = f"{depth:.2f}" if depth is not None else " ? "
            last = scan_results[-1] if scan_results else None
            lidar_s = (f"lidar={last['cluster_bearing']:+.1f} deg "
                       f"{last['cluster_range']:.2f} m" if last else
                       "lidar=waiting")
            print(f"  t={now - t0:4.1f}s ex={ex_s} depth={d_s} m "
                  f"{lidar_s}  samples={len(scan_results)}")
            next_print = now + 0.75

        time.sleep(0.08)

    if stale >= 5:
        raise CalibError(
            "the LiDAR scan sequence did not advance; /api/scan is stale "
            f"(seq={last_seq}). Check the L2 viewer.")

    return {"camera": cam_samples, "scans": scan_results,
            "rejected": rejected}


def aggregate(capture_data: dict, args) -> dict:
    scans = capture_data["scans"]
    cams = capture_data["camera"]
    if not scans:
        return {
            "ok": False,
            "reasons": ["no usable camera/LiDAR pairs were captured"],
            "warnings": [],
            "counts": {"scans": 0, "camera": len(cams)},
            "rejected": capture_data["rejected"],
        }

    yaws = [s["yaw"] for s in scans]
    cam_bearings = [s["cam_bearing"] for s in scans]
    cam_depths = [s["cam_depth"] for s in scans]
    exs = [s["ex"] for s in scans]
    seps = [s["separation"] for s in scans]
    spreads = [s["spread"] for s in scans]
    rels = [s["rel_range_error"] for s in scans]
    npts = [s["points"] for s in scans]

    yaw = float(statistics.median(yaws))
    mad = float(statistics.median(abs(y - yaw) for y in yaws))
    cam_bearing = float(statistics.median(cam_bearings))
    depth = float(statistics.median(cam_depths))
    ex = float(statistics.median(exs))
    sep = float(statistics.median(seps))
    spread = float(statistics.median(spreads))
    rel = float(statistics.median(rels))
    points = int(statistics.median(npts))

    center_score = clamp(1.0 - abs(ex) / max(args.max_ex, 1e-6), 0.0, 1.0)
    sep_score = clamp((sep - args.min_separation)
                      / max(args.warn_separation - args.min_separation, 1e-6),
                      0.0, 1.0)
    spread_score = clamp((args.max_spread - spread)
                         / max(args.max_spread - 4.0, 1e-6), 0.0, 1.0)
    range_score = clamp((args.max_range_error - rel)
                        / max(args.max_range_error - 0.05, 1e-6), 0.0, 1.0)
    stability = clamp(1.0 - mad / 3.0, 0.0, 1.0)
    depth_score = 1.0 if any(c["source"] == "depth" for c in cams) else 0.55
    confidence = (0.15 * center_score + 0.30 * sep_score
                  + 0.20 * spread_score + 0.20 * range_score
                  + 0.10 * stability + 0.05 * depth_score)

    reasons: list[str] = []
    warnings: list[str] = []
    if len(scans) < 4:
        reasons.append(f"only {len(scans)} usable scan(s); need at least 4")
    if points < args.min_points:
        reasons.append(f"target cluster has only {points} LiDAR points")
    if sep < args.min_separation:
        reasons.append(f"ambiguous scene: nearest other cluster is only "
                       f"{sep:.1f} deg away (min {args.min_separation:.1f})")
    elif sep < args.warn_separation:
        warnings.append(f"cluster separation is marginal ({sep:.1f} deg)")
    if spread > args.max_spread:
        reasons.append(f"target cluster is too wide ({spread:.1f} deg spread); "
                       "likely a wall, not a person")
    elif spread > args.warn_spread:
        warnings.append(f"target cluster is wide ({spread:.1f} deg spread)")
    if rel > args.max_range_error:
        reasons.append(f"LiDAR/camera range disagree by {rel * 100:.0f}% "
                       f"(max {args.max_range_error * 100:.0f}%)")
    elif rel > args.warn_range_error:
        warnings.append(f"LiDAR/camera range disagree by {rel * 100:.0f}%")
    if mad > 2.0:
        warnings.append(f"yaw estimate is unstable (MAD {mad:.2f} deg)")
    if abs(ex) > 0.05:
        warnings.append(f"operator was {abs(ex):.2f} of half-width off axis")
    if confidence < 0.35:
        reasons.append(f"confidence too low ({confidence:.2f})")
    elif confidence < args.min_confidence:
        warnings.append(f"confidence below target ({confidence:.2f} < "
                        f"{args.min_confidence:.2f})")
    if not any(c["source"] == "depth" for c in cams):
        warnings.append("depth was not available; range came from --range "
                        "(bearing is still valid, range agreement is not)")

    return {
        "ok": not reasons,
        "yaw": yaw,
        "mad": mad,
        "cam_bearing": cam_bearing,
        "depth": depth,
        "ex": ex,
        "separation": sep,
        "spread": spread,
        "range_error": rel,
        "points": points,
        "confidence": confidence,
        "reasons": reasons,
        "warnings": warnings,
        "counts": {
            "scans": len(scans),
            "camera": len(cams),
            "yaw_min": min(yaws),
            "yaw_max": max(yaws),
        },
        "rejected": capture_data["rejected"],
    }


def confidence_label(value: float) -> str:
    if value >= 0.75:
        return "high"
    if value >= 0.55:
        return "medium"
    if value >= 0.35:
        return "low"
    return "very low"


def print_report(result: dict) -> None:
    shared_yaw = shared_yaw_from_cam_to_lidar(result["yaw"])
    lidar_bearing = result["cam_bearing"] + result["yaw"]
    print()
    print("Bearing calibration summary")
    print("---------------------------")
    print(f"  camera bearing : {result['cam_bearing']:+.2f} deg "
          f"(left+, depth {result['depth']:.2f} m, ex {result['ex']:+.3f})")
    print(f"  lidar bearing  : {lidar_bearing:+.2f} deg (left+)")
    print(f"  yaw cam->lidar : {result['yaw']:+.2f} deg "
          f"(median over {result['counts']['scans']} scans, "
          f"MAD {result['mad']:.2f} deg)")
    print(f"  shared yaw     : {shared_yaw:+.2f} deg "
          f"(fusion schema, LiDAR yaw in camera frame, CCW+)")
    print(f"  cluster sep.   : {result['separation']:.1f} deg")
    print(f"  angular spread : {result['spread']:.1f} deg "
          f"({result['points']} points)")
    print(f"  range error    : {result['range_error'] * 100:.1f}%")
    print(f"  confidence     : {result['confidence']:.2f} "
          f"({confidence_label(result['confidence'])})")
    print(f"  rejected frames: {result['rejected']}")
    if result["warnings"]:
        print("  warnings:")
        for warning in result["warnings"]:
            print(f"    - {warning}")
    if result["reasons"]:
        print("  refusals:")
        for reason in result["reasons"]:
            print(f"    - {reason}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Bearing-only camera <-> LiDAR yaw calibration "
                    "(works against the live 8099/8098 endpoints).")
    p.add_argument("--app", default="http://127.0.0.1:8099",
                   help="person-follow app base URL (default: %(default)s)")
    p.add_argument("--lidar", default="http://127.0.0.1:8098",
                   help="L2 live viewer base URL (default: %(default)s)")
    p.add_argument("--out", default=str(default_extrinsics_path()),
                   help="extrinsics JSON output (default: %(default)s)")
    p.add_argument("--seconds", type=float, default=3.0,
                   help="capture duration after the operator is centred "
                        "(default: %(default)s)")
    p.add_argument("--wait-seconds", type=float, default=30.0,
                   help="how long to wait for a centred target "
                        "(default: %(default)s)")
    p.add_argument("--dry-run", action="store_true",
                   help="compute and print, but do not write the file")
    p.add_argument("--allow-ambiguous", action="store_true",
                   help="write even if the scene/confidence checks fail "
                        "(not recommended)")
    p.add_argument("--range", type=float, default=None, metavar="METRES",
                   help="known operator range, used if the app reports no depth")
    p.add_argument("--fx", type=float, default=None,
                   help="camera focal length in pixels (default: nominal D435 "
                        "615 px at 640 wide, scaled)")
    p.add_argument("--cx", type=float, default=None,
                   help="principal point u in pixels (default: scaled 320)")
    p.add_argument("--cy", type=float, default=None,
                   help="principal point v in pixels (default: scaled 240)")
    p.add_argument("--max-ex", type=float, default=0.10,
                   help="max |ex| (fraction of half-width) from the optical "
                        "axis (default: %(default)s)")
    p.add_argument("--gate-deg", type=float, default=25.0,
                   help="LiDAR search half-window around the camera bearing "
                        "(default: %(default)s)")
    p.add_argument("--gap-deg", type=float, default=2.0,
                   help="max angular gap between bins of one cluster "
                        "(default: %(default)s)")
    p.add_argument("--min-points", type=int, default=4,
                   help="minimum bins in a cluster (default: %(default)s)")
    p.add_argument("--min-separation", type=float, default=5.0,
                   help="refuse if another cluster is closer than this many "
                        "degrees (default: %(default)s)")
    p.add_argument("--warn-separation", type=float, default=10.0,
                   help="warn below this cluster separation (default: %(default)s)")
    p.add_argument("--max-spread", type=float, default=20.0,
                   help="refuse clusters wider than this angular spread "
                        "(default: %(default)s)")
    p.add_argument("--warn-spread", type=float, default=12.0,
                   help="warn above this angular spread (default: %(default)s)")
    p.add_argument("--max-range-error", type=float, default=0.40,
                   help="refuse if LiDAR/camera range differ by more than this "
                        "fraction (default: %(default)s)")
    p.add_argument("--warn-range-error", type=float, default=0.25,
                   help="warn above this relative range error "
                        "(default: %(default)s)")
    p.add_argument("--min-confidence", type=float, default=0.55,
                   help="warn below this confidence (default: %(default)s)")
    p.add_argument("--timeout", type=float, default=2.5,
                   help="HTTP timeout in seconds (default: %(default)s)")
    p.add_argument("--verbose", action="store_true")
    return p


def validate_args(args) -> None:
    if args.seconds <= 0.3:
        raise CalibError("--seconds must be > 0.3")
    if args.wait_seconds < 0:
        raise CalibError("--wait-seconds must be >= 0")
    if not (0.01 <= args.max_ex <= 0.9):
        raise CalibError("--max-ex must be in [0.01, 0.9]")
    if args.gate_deg < 5.0:
        raise CalibError("--gate-deg must be >= 5")
    if args.min_points < 2:
        raise CalibError("--min-points must be >= 2")
    if args.min_separation < 0 or args.warn_separation < args.min_separation:
        raise CalibError("need 0 <= min-separation <= warn-separation")
    if args.max_spread <= args.warn_spread:
        raise CalibError("--max-spread must be greater than --warn-spread")
    if not (0.0 < args.warn_range_error < args.max_range_error):
        raise CalibError("need 0 < warn-range-error < max-range-error")
    if args.range is not None and args.range <= 0:
        raise CalibError("--range must be positive")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validate_args(args)

        print("Bearing calibration")
        print("-------------------")
        print(f"  app   : {args.app}")
        print(f"  lidar : {args.lidar}")
        print(f"  out   : {args.out}"
              + ("  (dry run)" if args.dry_run else ""))
        print()
        print("Stand on the camera axis, centred in the frame, 2-4 m away.")
        print("Hold still and keep facing the rover...")

        status = http_get_json(join_url(args.app, "/api/status"),
                               timeout=args.timeout)
        pipeline = status.get("pipeline") or {}
        size = pipeline.get("frame_size") or [int(NOMINAL_W), int(NOMINAL_H)]
        fw, fh = int(size[0]), int(size[1])
        fx, cx, cy = intrinsics_for(fw, fh, args.fx, args.cx, args.cy)
        if args.fx is None:
            print(f"  intrinsics: nominal fx={fx:.1f}px at {fw}x{fh} "
                  f"(override with --fx/--cx if needed)")

        # Fail fast if the LiDAR endpoint is down or malformed.
        try:
            probe = parse_scan(http_get_json(join_url(args.lidar, "/api/scan"),
                                             timeout=args.timeout))
        except CalibError as exc:
            raise CalibError(
                f"{exc}. Is the L2 viewer running at {args.lidar}?") from exc
        if probe.range_max <= 0:
            raise CalibError("LiDAR scan reports a non-positive range_max")

        deadline = time.monotonic() + args.wait_seconds
        first = wait_for_position(args.app, args, fx, cx, cy, deadline)
        print(f"  acquired at ex={first['ex']:+.3f}, "
              f"depth={first['depth_m']:.2f} m; capturing "
              f"{args.seconds:.1f}s...")

        captured = capture(args.app, args.lidar, args, fx, cx, cy, first)
        result = aggregate(captured, args)
        print_report(result)

        if not result["ok"] and not args.allow_ambiguous:
            print("RESULT: REFUSED (see refusals above)")
            print("Move to a clearer spot, keep the target on the optical "
                  "axis, and retry. --allow-ambiguous forces a write.")
            return EXIT_REFUSED

        if not result["ok"]:
            print("WARNING: forcing a write despite refusals "
                  "(--allow-ambiguous).")

        payload = write_extrinsics(
            args.out, shared_yaw_from_cam_to_lidar(result["yaw"]),
            [0.0, 0.0, 0.0], source="bearing", dry_run=args.dry_run)
        if args.dry_run:
            print()
            print("Would write:")
            print(f'  {{"yaw_offset_deg": {payload["yaw_offset_deg"]}, '
                  f'"translation_m": [0.0, 0.0, 0.0], '
                  f'"updated": "{payload["updated"]}", "source": "bearing"}}')
        else:
            print(f"RESULT: WROTE {args.out} "
                  f"(yaw_offset_deg={payload['yaw_offset_deg']:+.3f})")
        return EXIT_OK

    except CalibError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ENDPOINT
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
