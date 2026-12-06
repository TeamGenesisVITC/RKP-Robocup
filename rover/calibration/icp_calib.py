#!/usr/bin/env python3
"""Full 6-DoF camera <-> LiDAR ICP calibration (D435 + L2).

Inputs
------
* D435 colour+depth via ``pyrealsense2`` (depth is deprojected to a 3D cloud
  in the camera optical frame, then rotated into the rover frame).
* L2 xyz cloud via ``http://127.0.0.1:8098/api/frame`` (little-endian float32
  ``x y z intensity`` records, already leveled by the live viewer).

The tool downsamples both clouds, runs a coarse yaw search followed by a
robust trimmed point-to-point ICP (Kabsch/SVD, numpy/scipy only -- no
Open3D), validates the result, and writes the shared extrinsics schema:

    {"yaw_offset_deg": ..., "translation_m": [x, y, z],
     "updated": ..., "source": "icp"}

The internal solve is camera -> LiDAR.  The dashboard schema is the inverse
(LiDAR yaw in the camera frame, CCW positive; LiDAR origin in the camera
frame), so the tool converts at the boundary:
``yaw_offset_deg = -yaw_cam_to_lidar`` and
``translation_m = -R_cam_to_lidar.T @ t_cam_to_lidar``.

The full rotation matrix and residuals are kept in ``icp_last_result.json``
next to this script for diagnostics.

IMPORTANT -- the D435 is normally owned by the tracker on 8099.  This tool
detects that and exits with a clear message; it never stops the tracker.
Sequence:

    stop the 8099 tracker (Ctrl+C in its console)
    python icp_calib.py --lidar http://127.0.0.1:8098 --out ..\\fusion\\extrinsics.json
    restart the tracker (python run.py --source realsense --port 8099)

Use ``--synthetic`` to validate the ICP math with no hardware at all.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from calib_common import (
    BusyError,
    CalibError,
    ang_diff_deg,
    clamp,
    default_extrinsics_path,
    deg,
    http_get_bytes,
    http_get_json,
    iso_now,
    join_url,
    rad,
    rot_z,
    shared_translation_from_cam_to_lidar,
    shared_yaw_from_cam_to_lidar,
    write_extrinsics,
)

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_ENDPOINT = 3
EXIT_BUSY = 5
EXIT_NO_DEVICE = 6
EXIT_VALIDATION = 7

# optical (+X right, +Y down, +Z forward) -> rover (+X fwd, +Y left, +Z up)
OPTICAL_TO_ROVER = np.array([[0.0, 0.0, 1.0],
                             [-1.0, 0.0, 0.0],
                             [0.0, -1.0, 0.0]], dtype=float)


# ---------------------------------------------------------------------------
# point-cloud utilities
# ---------------------------------------------------------------------------
def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """Mean of points per voxel (deterministic, no external deps)."""
    if len(points) == 0 or voxel <= 0:
        return points
    keys = np.floor(points / float(voxel)).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    count = int(inverse.max()) + 1
    sums = np.zeros((count, 3), dtype=float)
    np.add.at(sums, inverse, points)
    counts = np.bincount(inverse, minlength=count).astype(float)
    return sums / counts[:, None]


class _BruteForceNN:
    """Fallback NN when scipy is unavailable (chunked, memory bounded)."""

    def __init__(self, points: np.ndarray):
        self.points = np.asarray(points, dtype=float)

    def query(self, queries: np.ndarray):
        queries = np.asarray(queries, dtype=float)
        best_d = np.full(len(queries), np.inf)
        best_i = np.zeros(len(queries), dtype=int)
        for start in range(0, len(queries), 512):
            block = queries[start:start + 512]
            d2 = ((block[:, None, :] - self.points[None, :, :]) ** 2).sum(2)
            idx = d2.argmin(1)
            best_i[start:start + len(block)] = idx
            best_d[start:start + len(block)] = np.sqrt(d2[np.arange(len(block)), idx])
        return best_d, best_i


def make_nn(points: np.ndarray):
    try:
        from scipy.spatial import cKDTree  # optional but present on this rig
        return cKDTree(points)
    except Exception:
        return _BruteForceNN(points)


def nn_query(tree, queries: np.ndarray):
    try:
        return tree.query(queries, workers=-1)
    except TypeError:
        return tree.query(queries)


def kabsch(P: np.ndarray, Q: np.ndarray, weights: np.ndarray | None = None):
    """Least-squares R, t with Q ~= P @ R.T + t."""
    if weights is None:
        weights = np.ones(len(P), dtype=float)
    w = np.asarray(weights, dtype=float)
    total = float(w.sum())
    if total <= 0 or len(P) < 3:
        raise CalibError("not enough correspondences for Kabsch")
    pc = (P * w[:, None]).sum(0) / total
    qc = (Q * w[:, None]).sum(0) / total
    H = (P - pc).T @ ((Q - qc) * w[:, None])
    U, S, Vt = np.linalg.svd(H)
    d = float(np.sign(np.linalg.det(Vt.T @ U.T)))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = qc - R @ pc
    return R, t


def rotation_angle_deg(R: np.ndarray) -> float:
    value = clamp((float(np.trace(R)) - 1.0) / 2.0, -1.0, 1.0)
    return deg(math.acos(value))


def rotation_angles(R: np.ndarray) -> tuple[float, float, float]:
    yaw = deg(math.atan2(float(R[1, 0]), float(R[0, 0])))
    pitch = deg(math.asin(clamp(-float(R[2, 0]), -1.0, 1.0)))
    roll = deg(math.atan2(float(R[2, 1]), float(R[2, 2])))
    return yaw, pitch, roll


def cloud_flatness(points: np.ndarray) -> float:
    """Smallest/largest covariance eigenvalue (0 = perfectly planar)."""
    if len(points) < 10:
        return 0.0
    centred = points - points.mean(0)
    cov = centred.T @ centred / len(points)
    eig = np.linalg.eigvalsh(cov)
    if eig[-1] <= 0:
        return 0.0
    return float(max(eig[0], 0.0) / eig[-1])


def trim(points: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if len(points) == 0:
        return points
    r = np.linalg.norm(points[:, :2], axis=1)
    keep = (r >= lo) & (r <= hi) & np.isfinite(points).all(1)
    return points[keep]


# ---------------------------------------------------------------------------
# ICP core
# ---------------------------------------------------------------------------
def coarse_yaw_search(src: np.ndarray, dst: np.ndarray, tree,
                      step_deg: float = 10.0, fov_half_deg: float = 45.0,
                      trim_fraction: float = 0.70,
                      refine_iters: int = 6) -> list[dict]:
    """Score yaw hypotheses with a short centroid-init ICP.

    The camera sees a forward wedge while the L2 sees 360 deg, so for each
    hypothesis only LiDAR points inside that wedge are used to initialise
    the translation.  A handful of large-gate ICP iterations then removes
    the centroid bias; the score is the trimmed median NN residual plus an
    overlap penalty.  Refining every hypothesis is what keeps an asymmetric
    room from being matched at a wrong-but-similar-looking yaw.
    """
    src_mean = src.mean(0)
    bearings = np.degrees(np.arctan2(dst[:, 1], dst[:, 0]))
    results: list[dict] = []
    yaws = np.arange(-180.0, 180.0, float(step_deg))
    for yaw in yaws:
        R = rot_z(float(yaw))
        mask = np.abs(((bearings - yaw + 180.0) % 360.0) - 180.0) <= fov_half_deg
        wedge = dst[mask]
        if len(wedge) < 50:
            continue
        t = wedge.mean(0) - R @ src_mean
        try:
            R, t, _ = icp_point_to_point(
                src, dst, tree, R, t, max_dist=1.5,
                iterations=refine_iters, trim_fraction=trim_fraction,
                huber=0.20)
        except CalibError:
            continue
        metrics = compute_metrics(src, dst, tree, R, t, inlier_thresh=0.25)
        if not math.isfinite(metrics["residual_median_m"]):
            continue
        score = (metrics["residual_median_m"]
                 + 0.5 * (1.0 - metrics["inlier_ratio"]))
        results.append({
            "score": float(score),
            "yaw": float(yaw),
            "t": t,
            "refined_yaw": float(rotation_angles(R)[0]),
            "ratio": metrics["inlier_ratio"],
        })
    results.sort(key=lambda item: item["score"])
    return results


def icp_point_to_point(src: np.ndarray, dst: np.ndarray, tree,
                       R: np.ndarray, t: np.ndarray, max_dist: float,
                       iterations: int, trim_fraction: float,
                       huber: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Robust trimmed point-to-point ICP with Huber weights."""
    last_delta = float("inf")
    used = 0
    for _ in range(int(iterations)):
        q = src @ R.T + t
        d, idx = nn_query(tree, q)
        mask = np.isfinite(d) & (d < max_dist)
        count = int(mask.sum())
        if count < 30:
            break
        candidates = np.flatnonzero(mask)
        order = candidates[np.argsort(d[candidates])]
        keep = order[:max(20, int(len(order) * trim_fraction))]
        if len(keep) < 20:
            break
        dd = d[keep]
        weights = 1.0 / np.maximum(1.0, (dd / max(huber, 1e-6)) ** 2)
        R_new, t_new = kabsch(src[keep], dst[idx[keep]], weights)
        delta_t = float(np.linalg.norm(t_new - t))
        delta_r = rotation_angle_deg(R_new @ R.T)
        R, t = R_new, t_new
        used += 1
        last_delta = max(delta_t, math.radians(delta_r) * 0.5)
        if last_delta < 1e-4:
            break
    return R, t, used


def compute_metrics(src: np.ndarray, dst: np.ndarray, tree,
                    R: np.ndarray, t: np.ndarray,
                    inlier_thresh: float,
                    stats_thresh: float | None = None) -> dict:
    q = src @ R.T + t
    d, _ = nn_query(tree, q)
    d = np.asarray(d, dtype=float)
    finite = np.isfinite(d)
    inliers = finite & (d < inlier_thresh)
    n = int(inliers.sum())
    # Residual statistics use a wider gate so a bad solution cannot hide by
    # only counting correspondences below the inlier threshold.
    gate = max(float(stats_thresh or inlier_thresh), float(inlier_thresh))
    stats = d[finite & (d < gate)]
    return {
        "inliers": n,
        "inlier_ratio": float(n / max(len(src), 1)),
        "residual_median_m": float(np.median(stats)) if len(stats) else float("inf"),
        "residual_rmse_m": float(np.sqrt(np.mean(stats ** 2))) if len(stats) else float("inf"),
        "residual_p90_m": float(np.percentile(stats, 90)) if len(stats) else float("inf"),
    }


def run_icp(src: np.ndarray, dst: np.ndarray, opts,
            verbose: bool = False) -> dict:
    """Downsample, coarse search, multi-start robust ICP, validation."""
    src = voxel_downsample(np.asarray(src, dtype=float), opts.voxel)
    dst = voxel_downsample(np.asarray(dst, dtype=float), opts.voxel)
    if len(src) < opts.min_inliers // 2 or len(dst) < 100:
        raise CalibError(
            f"clouds too small after downsampling (camera={len(src)}, "
            f"lidar={len(dst)})")

    tree = make_nn(dst)
    candidates = coarse_yaw_search(
        src, dst, tree, step_deg=opts.coarse_step,
        fov_half_deg=opts.coarse_fov, trim_fraction=opts.trim)
    if not candidates:
        raise CalibError("coarse yaw search found no plausible overlap")
    if verbose:
        print("  coarse yaw candidates (score, yaw):")
        for c in candidates[:5]:
            print(f"    {c['score']:.3f} m  yaw={c['yaw']:+.0f} deg")

    stages = (1.20, 0.60, 0.30, 0.18)
    best = None
    tried: list[dict] = []
    for cand in candidates[:max(1, opts.coarse_top)]:
        R = rot_z(cand["yaw"])
        t = np.array(cand["t"], dtype=float)
        iterations = 0
        for max_dist in stages:
            R, t, used = icp_point_to_point(
                src, dst, tree, R, t, max_dist=max_dist,
                iterations=opts.iterations, trim_fraction=opts.trim,
                huber=max(0.05, max_dist * 0.5))
            iterations += used
        metrics = compute_metrics(
            src, dst, tree, R, t, inlier_thresh=opts.inlier_thresh,
            stats_thresh=max(0.30, 2.0 * opts.inlier_thresh))
        score = metrics["residual_median_m"] + 0.5 * (1.0 - metrics["inlier_ratio"])
        entry = {
            "score": float(score),
            "seed_yaw": float(cand["yaw"]),
            "R": R,
            "t": t,
            "iterations": iterations,
            "metrics": metrics,
        }
        tried.append({
            "yaw": float(rotation_angles(R)[0]),
            "score": float(score),
        })
        if verbose:
            print(f"  ICP from yaw={cand['yaw']:+.0f}: "
                  f"median={metrics['residual_median_m']:.3f} m "
                  f"inliers={metrics['inliers']} ({metrics['inlier_ratio']:.2f})")
        if best is None or entry["score"] < best["score"]:
            best = entry

    R, t = best["R"], best["t"]
    yaw, pitch, roll = rotation_angles(R)
    yaw = (yaw + 180.0) % 360.0 - 180.0
    metrics = best["metrics"]
    rivals = [item for item in tried
              if abs(ang_diff_deg(item["yaw"], yaw)) > 5.0
              and item["score"] - best["score"] < 0.04]
    # Internal solve is camera -> LiDAR.  The shared schema is the inverse:
    # LiDAR yaw in the camera frame (CCW+) and LiDAR origin in the camera
    # frame.
    shared_yaw = shared_yaw_from_cam_to_lidar(yaw)
    shared_t = shared_translation_from_cam_to_lidar(yaw, t, rotation=R)
    result = {
        "yaw_cam_to_lidar_deg": float(yaw),
        "translation_cam_to_lidar_m": [float(v) for v in t],
        "yaw_offset_deg": float(shared_yaw),
        "translation_m": [float(v) for v in shared_t],
        "pitch_deg": float(pitch),
        "roll_deg": float(roll),
        "translation_norm_m": float(np.linalg.norm(t)),
        "rotation_matrix": [[float(v) for v in row] for row in R],
        "tilt_deg": rotation_angle_deg(rot_z(-yaw) @ R),
        "flatness": cloud_flatness(src),
        "cam_points": int(len(src)),
        "lidar_points": int(len(dst)),
        "voxel_m": float(opts.voxel),
        "iterations": int(best["iterations"]),
        "seed_yaw_deg": float(best["seed_yaw"]),
        "coarse": [{"score": c["score"], "yaw": c["yaw"],
                    "refined_yaw": c["refined_yaw"]}
                   for c in candidates[:5]],
        "rivals": rivals,
        **metrics,
    }
    return result


def validate_result(result: dict, opts) -> tuple[list[str], list[str]]:
    reasons: list[str] = []
    warnings: list[str] = []

    if not all(math.isfinite(v) for v in
               [result["yaw_cam_to_lidar_deg"], result["yaw_offset_deg"],
                result["pitch_deg"], result["roll_deg"],
                *result["translation_cam_to_lidar_m"],
                *result["translation_m"]]):
        reasons.append("non-finite transform")
        return reasons, warnings
    if result["inliers"] < opts.min_inliers:
        reasons.append(f"too few overlapping points ({result['inliers']} < "
                       f"{opts.min_inliers})")
    elif result["inliers"] < 2 * opts.min_inliers:
        warnings.append(f"only {result['inliers']} overlapping points")
    if result["inlier_ratio"] < 0.20:
        reasons.append(f"low overlap ratio ({result['inlier_ratio']:.2f})")
    elif result["inlier_ratio"] < 0.35:
        warnings.append(f"low overlap ratio ({result['inlier_ratio']:.2f})")
    if result["residual_median_m"] > opts.max_residual:
        reasons.append(f"high residual: median "
                       f"{result['residual_median_m']:.3f} m > "
                       f"{opts.max_residual:.3f} m")
    elif result["residual_median_m"] > 0.7 * opts.max_residual:
        warnings.append(f"residual is close to the limit "
                        f"({result['residual_median_m']:.3f} m)")
    if result["residual_rmse_m"] > opts.max_rmse:
        reasons.append(f"high RMSE: {result['residual_rmse_m']:.3f} m > "
                       f"{opts.max_rmse:.3f} m")
    if result["translation_norm_m"] > opts.max_translation:
        reasons.append(f"implausible translation: "
                       f"{result['translation_norm_m']:.3f} m > "
                       f"{opts.max_translation:.3f} m")
    elif result["translation_norm_m"] > 0.7 * opts.max_translation:
        warnings.append("translation is close to the plausibility limit")
    if result["tilt_deg"] > opts.max_tilt:
        reasons.append(f"implausible tilt: {result['tilt_deg']:.1f} deg > "
                       f"{opts.max_tilt:.1f} deg (both frames are level)")
    elif result["tilt_deg"] > 0.7 * opts.max_tilt:
        warnings.append(f"tilt is close to the limit ({result['tilt_deg']:.1f} deg)")
    if result["flatness"] < 1e-3:
        reasons.append("degenerate geometry: camera cloud is nearly planar "
                       f"(flatness {result['flatness']:.1e})")
    elif result["flatness"] < 1e-2:
        warnings.append(f"weak 3D structure (flatness {result['flatness']:.1e})")
    if abs(abs(result["yaw_cam_to_lidar_deg"]) - 180.0) < 1.0:
        warnings.append("yaw is near +/-180 deg; verify the mounting direction")
    if result.get("rivals"):
        warnings.append(
            "coarse yaw search found a rival solution at "
            + ", ".join(f"{r['yaw']:+.1f} deg" for r in result["rivals"])
            + "; verify the result")
    return reasons, warnings


# ---------------------------------------------------------------------------
# hardware capture
# ---------------------------------------------------------------------------
def check_device_busy(app_url: str, timeout: float) -> None:
    """Refuse early when the tracker on 8099 currently owns the D435."""
    try:
        status = http_get_json(join_url(app_url, "/api/status"),
                               timeout=timeout)
    except CalibError:
        return  # tracker not running: good
    source = status.get("source") or {}
    if source.get("kind") == "realsense" and source.get("connected"):
        serial = source.get("serial") or "?"
        raise BusyError(
            f"the D435 is busy: the tracker at {app_url} has it open "
            f"(serial {serial}).\n"
            "Stop the 8099 tracker first, then run this tool, then restart it:\n"
            "  1) stop the tracker (Ctrl+C in its console)\n"
            f"  2) python icp_calib.py --lidar ... --out ...\n"
            "  3) restart the tracker (python run.py --source realsense --port 8099)\n"
            "This tool will not stop it for you.")


def capture_camera_cloud(opts, verbose: bool = False) -> tuple[np.ndarray, dict]:
    """Deproject D435 depth into a camera-frame cloud, then rover frame."""
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise CalibError(
            "pyrealsense2 is not installed. Install it with "
            "`python -m pip install pyrealsense2`.") from exc

    ctx = rs.context()
    devices = list(ctx.query_devices())
    if not devices:
        raise CalibError("no RealSense device found; is the D435 connected?")
    serial = devices[0].get_info(rs.camera_info.serial_number)

    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, opts.width, opts.height,
                      rs.format.z16, opts.fps)
    use_color = not opts.no_color
    if use_color:
        cfg.enable_stream(rs.stream.color, opts.width, opts.height,
                          rs.format.bgr8, opts.fps)
    try:
        profile = pipe.start(cfg)
    except RuntimeError as exc:
        msg = str(exc)
        low = msg.lower()
        if any(key in low for key in ("busy", "in use", "failed to open",
                                      "couldn't resolve", "errno",
                                      "xio", "no device")):
            raise BusyError(
                f"the D435 could not be opened ({msg}). It is most likely "
                "still owned by the tracker on 8099.\n"
                "Stop the 8099 tracker, run this tool, then restart it. "
                "This tool will not stop it for you.") from exc
        raise CalibError(f"could not start RealSense pipeline: {msg}") from exc

    rng = np.random.default_rng(opts.seed)
    chunks: list[np.ndarray] = []
    color_seen = False
    sample_dt = 1.0 / max(opts.sample_hz, 0.1)
    last_sample = 0.0
    frames_seen = 0
    intr = None
    try:
        sensor = profile.get_device().first_depth_sensor()
        depth_scale = float(sensor.get_depth_scale())
        t0 = time.monotonic()
        while time.monotonic() - t0 < opts.seconds:
            frames = pipe.wait_for_frames(timeout_ms=5000)
            frames_seen += 1
            if use_color and frames.get_color_frame():
                color_seen = True
            now = time.monotonic()
            if now - last_sample < sample_dt:
                continue
            last_sample = now
            depth_frame = frames.get_depth_frame()
            if not depth_frame:
                continue
            if intr is None:
                intr = depth_frame.profile.as_video_stream_profile().get_intrinsics()
            depth = np.asanyarray(depth_frame.get_data())
            h, w = depth.shape[:2]
            step = max(1, int(opts.stride))
            vv, uu = np.mgrid[0:h:step, 0:w:step]
            z = depth[::step, ::step].astype(np.float32) * depth_scale
            valid = (np.isfinite(z) & (z > opts.min_range)
                     & (z < opts.max_range))
            if not valid.any():
                continue
            x = (uu - intr.cx) * z / intr.fx
            y = (vv - intr.cy) * z / intr.fy
            # Keep the central part of the optical FOV; edges are noisy and
            # have poor depth coverage.
            keep = (valid
                    & (np.abs(x) <= z * math.tan(rad(35.0)))
                    & (np.abs(y) <= z * math.tan(rad(25.0))))
            if not keep.any():
                continue
            optical = np.column_stack([x[keep], y[keep], z[keep]])
            rover = optical @ OPTICAL_TO_ROVER.T
            if len(rover) > opts.max_frame_points:
                pick = rng.choice(len(rover), opts.max_frame_points,
                                  replace=False)
                rover = rover[pick]
            chunks.append(rover)
    finally:
        pipe.stop()

    if not chunks:
        raise CalibError("no valid depth points captured; is the depth "
                         "stream enabled and the scene within range?")
    cloud = np.vstack(chunks)
    meta = {
        "serial": serial,
        "frames_seen": frames_seen,
        "points_raw": int(len(cloud)),
        "color_seen": color_seen,
        "depth_scale_m": depth_scale,
        "intrinsics": None,
    }
    if intr is not None:
        meta["intrinsics"] = {
            "width": int(intr.width), "height": int(intr.height),
            "fx": float(intr.fx), "fy": float(intr.fy),
            "cx": float(intr.cx), "cy": float(intr.cy),
        }
    if use_color and not color_seen:
        print("warning: no colour frames arrived; used depth only",
              file=sys.stderr)
    if verbose:
        print(f"  camera: {meta['points_raw']} points from "
              f"{frames_seen} frames (serial {serial})")
    return cloud, meta


def fetch_lidar_cloud(opts, verbose: bool = False) -> tuple[np.ndarray, dict]:
    url = join_url(opts.lidar, "/api/frame")
    raw = http_get_bytes(url, timeout=opts.timeout)
    if len(raw) == 0:
        raise CalibError(f"{url} returned an empty frame; is the L2 streaming?")
    if len(raw) % 16 != 0:
        raise CalibError(f"{url} returned {len(raw)} bytes, not a multiple "
                         "of 16 (float32 x,y,z,intensity records)")
    arr = np.frombuffer(raw, dtype="<f4").reshape(-1, 4)
    pts = arr[:, :3].astype(float)
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) == 0:
        raise CalibError("LiDAR frame contains no finite points")
    before = len(pts)
    pts = trim(pts, opts.min_range, opts.max_range)
    keep_z = (pts[:, 2] >= opts.z_min) & (pts[:, 2] <= opts.z_max)
    pts = pts[keep_z]
    if len(pts) == 0:
        raise CalibError("LiDAR frame is empty after range/z filtering")
    if verbose:
        print(f"  lidar: {len(pts)}/{before} points after "
              f"{opts.min_range}-{opts.max_range} m / z filter")
    return pts, {"points_raw": int(before), "points_used": int(len(pts))}


# ---------------------------------------------------------------------------
# synthetic validation
# ---------------------------------------------------------------------------
def _sample_box_surface(rng: np.random.Generator, n: int, centre, size) -> np.ndarray:
    """Sample n points uniformly on the 6 faces of an axis-aligned box."""
    centre = np.asarray(centre, dtype=float)
    half = np.asarray(size, dtype=float) / 2.0
    axis = rng.integers(0, 3, size=n)
    face = rng.integers(0, 2, size=n)
    uv = rng.random((n, 2)) * 2.0 - 1.0
    pts = np.empty((n, 3), dtype=float)
    other = [(1, 2), (0, 2), (0, 1)]
    for ax in range(3):
        mask = axis == ax
        if not mask.any():
            continue
        j, k = other[ax]
        pts[mask, ax] = (face[mask] * 2.0 - 1.0) * half[ax]
        pts[mask, j] = uv[mask, 0] * half[j]
        pts[mask, k] = uv[mask, 1] * half[k]
    return pts + centre


def synthetic_clouds(yaw_deg: float, translation, seed: int = 0,
                     noise: float = 0.008, outlier_frac: float = 0.02,
                     n_room: int = 30000) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build an asymmetric room seen by a 360 deg LiDAR and a forward camera.

    LiDAR points live in the LiDAR frame.  Camera points are the same room
    observed through a +/-28 deg horizontal, +/-22 deg vertical frustum,
    expressed in the rover/camera frame.  The ground-truth transform maps
    camera -> lidar: p_lidar = Rz(yaw) @ p_cam + translation.

    The scene deliberately contains non-symmetric crates at different
    ranges and heights so a coarse yaw search cannot pass by matching a
    rotationally symmetric floor/wall.
    """
    rng = np.random.default_rng(seed)

    n_room = max(n_room, 8000)
    n_floor = int(n_room * 0.15)
    n_wall = int(n_room * 0.15)
    n_boxes = n_room - n_floor - n_wall

    # A finite floor patch and three finite walls.  Bounded surfaces stop the
    # camera wedge from sliding freely along an infinite plane.
    floor = np.column_stack([
        rng.uniform(0.3, 6.0, n_floor),
        rng.uniform(-3.0, 3.0, n_floor),
        np.full(n_floor, -1.0)])
    nw = max(3, n_wall // 3)
    back = np.column_stack([
        np.full(nw, 6.0), rng.uniform(-3.0, 3.0, nw),
        rng.uniform(-1.0, 1.5, nw)])
    left = np.column_stack([
        rng.uniform(0.0, 6.0, nw), np.full(nw, 3.0),
        rng.uniform(-1.0, 1.5, nw)])
    right = np.column_stack([
        rng.uniform(0.0, 6.0, n_wall - 2 * nw), np.full(n_wall - 2 * nw, -3.0),
        rng.uniform(-1.0, 1.5, n_wall - 2 * nw)])

    # Crates filling the forward view at distinct ranges/heights.  Corners and
    # different top faces are the features that make yaw observable.
    crates = [
        ((1.8, 0.1, -0.45), (0.8, 0.8, 1.1)),
        ((2.6, 1.1, -0.55), (0.7, 0.6, 0.9)),
        ((3.0, -1.0, -0.60), (1.0, 0.8, 0.8)),
        ((4.2, 0.5, 0.00), (0.9, 1.0, 2.0)),
        ((1.4, -1.2, -0.60), (0.6, 0.6, 0.8)),
        ((2.0, 1.8, 0.10), (0.5, 0.5, 2.2)),
        ((3.8, -1.7, -0.30), (0.8, 0.9, 1.4)),
        ((5.0, 1.0, -0.40), (0.8, 0.8, 1.2)),
        ((4.5, -0.4, -0.80), (1.0, 0.6, 0.4)),
        ((1.0, -0.2, -0.80), (0.5, 0.4, 0.4)),
        ((4.6, 1.9, -0.20), (0.7, 0.7, 1.6)),
        ((2.3, -0.2, -0.55), (0.5, 0.5, 0.9)),
        ((5.2, -1.5, -0.35), (0.6, 0.7, 1.3)),
        ((3.3, 1.6, -0.65), (0.6, 0.6, 0.7)),
    ]
    per = max(30, n_boxes // len(crates))
    parts = []
    remaining = n_boxes
    for index, (centre, size) in enumerate(crates):
        count = per if index < len(crates) - 1 else remaining
        count = min(count, remaining)
        if count <= 0:
            break
        parts.append(_sample_box_surface(rng, count, centre, size))
        remaining -= count
    boxes = np.vstack(parts)
    room = np.vstack([floor, back, left, right, boxes])
    room += rng.normal(0.0, noise, room.shape)

    R = rot_z(yaw_deg)
    t = np.asarray(translation, dtype=float)
    # ``room`` is already expressed in the LiDAR frame; the camera view is
    # the inverse transform of it.
    lidar = room

    # LiDAR outliers (glass, dust, multipath).
    n_out = int(len(lidar) * outlier_frac)
    outliers = np.column_stack([
        rng.uniform(-6.0, 6.0, n_out),
        rng.uniform(-6.0, 6.0, n_out),
        rng.uniform(-1.5, 2.0, n_out)])
    lidar = np.vstack([lidar, outliers])

    # Camera view: transform the same room back into the camera frame and
    # keep a forward frustum.
    cam_all = (room - t) @ R
    fwd, lat, up = cam_all[:, 0], cam_all[:, 1], cam_all[:, 2]
    horiz = np.degrees(np.arctan2(np.abs(lat), fwd))
    vert = np.degrees(np.arctan2(np.abs(up),
                                 np.hypot(fwd, lat)))
    visible = ((fwd >= 0.45) & (fwd <= 6.0)
               & (horiz <= 28.0) & (vert <= 22.0))
    cam = cam_all[visible]
    if len(cam) < 500:
        raise CalibError("synthetic camera view has too few points")
    cam = cam + rng.normal(0.0, noise, cam.shape)
    n_cam_out = max(5, int(len(cam) * 0.01))
    cam_out = np.column_stack([
        rng.uniform(0.6, 5.0, n_cam_out),
        rng.uniform(-2.0, 2.0, n_cam_out),
        rng.uniform(-1.0, 1.0, n_cam_out)])
    cam = np.vstack([cam, cam_out])

    truth = {
        "yaw_deg": float(yaw_deg),
        "translation": [float(v) for v in t],
        "cam_points": int(len(cam)),
        "lidar_points": int(len(lidar)),
    }
    return cam, lidar, truth


def run_synthetic(opts, verbose: bool = False) -> int:
    cases = [
        (8.0, [0.12, -0.05, 0.06]),
        (-22.0, [-0.10, 0.14, 0.02]),
        (45.0, [0.20, 0.05, -0.04]),
    ]
    print("ICP synthetic validation")
    print("------------------------")
    passed = 0
    for index, (yaw_true, t_true) in enumerate(cases, 1):
        cam, lidar, truth = synthetic_clouds(
            yaw_true, t_true, seed=opts.seed + index,
            noise=opts.synth_noise)
        result = run_icp(cam, lidar, opts, verbose=verbose)
        reasons, warnings = validate_result(result, opts)
        yaw_err = abs(ang_diff_deg(result["yaw_cam_to_lidar_deg"], yaw_true))
        t_err = float(np.linalg.norm(
            np.asarray(result["translation_cam_to_lidar_m"])
            - np.asarray(t_true)))
        ok = (not reasons and yaw_err <= 0.75 and t_err <= 0.08)
        passed += int(ok)
        print(f"case {index}: true cam->lidar yaw={yaw_true:+.1f} deg  "
              f"t_cam_in_lidar={np.round(t_true, 3).tolist()}")
        print(f"  recovered cam->lidar yaw="
              f"{result['yaw_cam_to_lidar_deg']:+.3f} deg "
              f"(err {yaw_err:.3f}), "
              f"t={np.round(result['translation_cam_to_lidar_m'], 3).tolist()} "
              f"(err {t_err:.3f} m)")
        print(f"  shared schema: yaw_offset_deg="
              f"{result['yaw_offset_deg']:+.3f}, "
              f"translation_m="
              f"{np.round(result['translation_m'], 3).tolist()}")
        print(f"  inliers={result['inliers']} "
              f"({result['inlier_ratio']:.2f}), "
              f"median={result['residual_median_m']:.4f} m, "
              f"rmse={result['residual_rmse_m']:.4f} m, "
              f"tilt={result['tilt_deg']:.2f} deg")
        if warnings:
            for warning in warnings:
                print(f"  warning: {warning}")
        if reasons:
            for reason in reasons:
                print(f"  FAIL: {reason}")
        print(f"  {'PASS' if ok else 'FAIL'}")
    print()
    print(f"RESULT: {passed}/{len(cases)} synthetic cases passed")
    return EXIT_OK if passed == len(cases) else 1


# ---------------------------------------------------------------------------
# real calibration
# ---------------------------------------------------------------------------
def run_real(opts) -> int:
    print("Camera <-> LiDAR ICP calibration")
    print("--------------------------------")
    print(f"  app   : {opts.app}")
    print(f"  lidar : {opts.lidar}")
    print(f"  out   : {opts.out}"
          + ("  (dry run)" if opts.dry_run else ""))
    print()
    print("The scene must be static and have depth structure")
    print("(floor + walls + furniture). Keep people out of the view.")

    check_device_busy(opts.app, opts.timeout)

    print("Capturing D435 depth cloud...")
    cam_cloud, cam_meta = capture_camera_cloud(opts, verbose=opts.verbose)
    print(f"  captured {len(cam_cloud)} camera points")

    print("Fetching L2 cloud from /api/frame...")
    lidar_cloud, lidar_meta = fetch_lidar_cloud(opts, verbose=opts.verbose)
    print(f"  captured {len(lidar_cloud)} LiDAR points")

    print("Running coarse yaw search + robust ICP...")
    t0 = time.monotonic()
    result = run_icp(cam_cloud, lidar_cloud, opts, verbose=opts.verbose)
    elapsed = time.monotonic() - t0
    reasons, warnings = validate_result(result, opts)

    print()
    print("ICP summary")
    print("-----------")
    print(f"  cam->lidar yaw      : "
          f"{result['yaw_cam_to_lidar_deg']:+.2f} deg (left+)")
    print(f"  shared yaw_offset   : {result['yaw_offset_deg']:+.2f} deg "
          f"(fusion schema, LiDAR yaw in camera frame, CCW+)")
    print(f"  tilt (pitch/roll)   : {result['tilt_deg']:.2f} deg "
          f"(pitch {result['pitch_deg']:+.2f}, roll {result['roll_deg']:+.2f})")
    print(f"  shared translation  : "
          f"[{result['translation_m'][0]:+.3f}, "
          f"{result['translation_m'][1]:+.3f}, "
          f"{result['translation_m'][2]:+.3f}] m "
          f"(LiDAR origin in camera)")
    print(f"  cam->lidar translation: "
          f"[{result['translation_cam_to_lidar_m'][0]:+.3f}, "
          f"{result['translation_cam_to_lidar_m'][1]:+.3f}, "
          f"{result['translation_cam_to_lidar_m'][2]:+.3f}] m "
          f"(camera origin in LiDAR)")
    print(f"  overlap             : {result['inliers']} points "
          f"({result['inlier_ratio'] * 100:.1f}% of camera cloud)")
    print(f"  residual            : median {result['residual_median_m']:.3f} m, "
          f"RMSE {result['residual_rmse_m']:.3f} m")
    print(f"  clouds              : camera {result['cam_points']}, "
          f"lidar {result['lidar_points']} (voxel {result['voxel_m']:.3f} m)")
    print(f"  solve time          : {elapsed:.2f}s")
    if warnings:
        print("  warnings:")
        for warning in warnings:
            print(f"    - {warning}")
    if reasons:
        print("  refusals:")
        for reason in reasons:
            print(f"    - {reason}")

    report = {
        "ok": not reasons,
        "updated": iso_now(),
        "source": "icp",
        "reasons": reasons,
        "warnings": warnings,
        "camera": cam_meta,
        "lidar": lidar_meta,
        **result,
    }
    if not opts.dry_run:
        report_path = Path(opts.report).expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        print(f"  report              : {report_path}")

    if reasons:
        print("RESULT: REFUSED (degenerate or implausible solution)")
        return EXIT_VALIDATION

    payload = write_extrinsics(
        opts.out, result["yaw_offset_deg"], result["translation_m"],
        source="icp", dry_run=opts.dry_run)
    if opts.dry_run:
        print()
        print("Would write:")
        print(json.dumps(payload, indent=2))
    else:
        print(f"RESULT: WROTE {opts.out} "
              f"(yaw_offset_deg={payload['yaw_offset_deg']:+.3f})")
    return EXIT_OK


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Full 6-DoF D435 <-> L2 ICP calibration (or --synthetic).")
    p.add_argument("--app", default="http://127.0.0.1:8099",
                   help="person-follow app URL used only for busy detection "
                        "(default: %(default)s)")
    p.add_argument("--lidar", default="http://127.0.0.1:8098",
                   help="L2 live viewer base URL (default: %(default)s)")
    p.add_argument("--out", default=str(default_extrinsics_path()),
                   help="extrinsics JSON output (default: %(default)s)")
    p.add_argument("--report", default=str(Path(__file__).resolve().parent
                                           / "icp_last_result.json"),
                   help="diagnostic report path (default: %(default)s)")
    p.add_argument("--synthetic", action="store_true",
                   help="validate the ICP math on generated clouds; no hardware")
    p.add_argument("--dry-run", action="store_true",
                   help="compute and print, but do not write the extrinsics file")
    p.add_argument("--seconds", type=float, default=5.0,
                   help="camera capture duration (default: %(default)s)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--stride", type=int, default=3,
                   help="depth pixel stride (default: %(default)s)")
    p.add_argument("--sample-hz", type=float, default=5.0,
                   help="camera clouds per second (default: %(default)s)")
    p.add_argument("--max-frame-points", type=int, default=6000,
                   help="random cap per camera sample (default: %(default)s)")
    p.add_argument("--no-color", action="store_true",
                   help="do not request the colour stream")
    p.add_argument("--min-range", type=float, default=0.4,
                   help="minimum range for camera and LiDAR points "
                        "(default: %(default)s)")
    p.add_argument("--max-range", type=float, default=8.0,
                   help="maximum range for camera and LiDAR points "
                        "(default: %(default)s)")
    p.add_argument("--z-min", type=float, default=-0.35,
                   help="LiDAR z floor relative to the sensor (default: %(default)s)")
    p.add_argument("--z-max", type=float, default=2.2,
                   help="LiDAR z ceiling relative to the sensor (default: %(default)s)")
    p.add_argument("--voxel", type=float, default=0.06,
                   help="voxel size for both clouds (default: %(default)s)")
    p.add_argument("--coarse-step", type=float, default=10.0,
                   help="coarse yaw search step in degrees (default: %(default)s)")
    p.add_argument("--coarse-fov", type=float, default=45.0,
                   help="forward wedge half-width used for coarse translation "
                        "init (default: %(default)s)")
    p.add_argument("--coarse-top", type=int, default=3,
                   help="ICP seeds refined from the coarse search (default: %(default)s)")
    p.add_argument("--trim", type=float, default=0.70,
                   help="fraction of correspondences kept per iteration "
                        "(default: %(default)s)")
    p.add_argument("--iterations", type=int, default=40,
                   help="ICP iterations per distance stage (default: %(default)s)")
    p.add_argument("--inlier-thresh", type=float, default=0.15,
                   help="final inlier distance threshold (default: %(default)s)")
    p.add_argument("--min-inliers", type=int, default=250,
                   help="refuse below this many overlapping points "
                        "(default: %(default)s)")
    p.add_argument("--max-residual", type=float, default=0.15,
                   help="refuse above this median residual (default: %(default)s)")
    p.add_argument("--max-rmse", type=float, default=0.25,
                   help="refuse above this RMSE (default: %(default)s)")
    p.add_argument("--max-translation", type=float, default=1.0,
                   help="refuse translations longer than this (default: %(default)s)")
    p.add_argument("--max-tilt", type=float, default=12.0,
                   help="refuse pitch/roll beyond this (default: %(default)s)")
    p.add_argument("--seed", type=int, default=0,
                   help="RNG seed (synthetic and camera subsampling)")
    p.add_argument("--synth-noise", type=float, default=0.008,
                   help="synthetic point noise in metres (default: %(default)s)")
    p.add_argument("--timeout", type=float, default=3.0,
                   help="HTTP timeout in seconds (default: %(default)s)")
    p.add_argument("--verbose", action="store_true")
    return p


def validate_args(args) -> None:
    if args.seconds <= 0.5:
        raise CalibError("--seconds must be > 0.5")
    if args.voxel <= 0:
        raise CalibError("--voxel must be positive")
    if not (0.0 < args.trim <= 1.0):
        raise CalibError("--trim must be in (0, 1]")
    if args.max_range <= args.min_range:
        raise CalibError("--max-range must exceed --min-range")
    if args.z_max <= args.z_min:
        raise CalibError("--z-max must exceed --z-min")
    if args.coarse_step <= 0 or args.coarse_step > 45:
        raise CalibError("--coarse-step must be in (0, 45]")
    if args.min_inliers < 20:
        raise CalibError("--min-inliers must be >= 20")
    if args.max_tilt <= 0 or args.max_translation <= 0:
        raise CalibError("--max-tilt/--max-translation must be positive")
    if args.max_residual <= 0 or args.max_rmse <= 0:
        raise CalibError("--max-residual/--max-rmse must be positive")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validate_args(args)
        if args.synthetic:
            return run_synthetic(args, verbose=args.verbose)
        return run_real(args)
    except BusyError as exc:
        print(f"DEVICE BUSY: {exc}", file=sys.stderr)
        return EXIT_BUSY
    except CalibError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ENDPOINT
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
