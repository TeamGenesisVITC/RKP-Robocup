"""Depth sampling helpers for RGB-D sources.

The pipeline works in resized processing coordinates, while the depth stream
is aligned to the full-resolution colour frame.  ``sample_depth_for_bbox``
accepts the target box in processing coordinates plus the processing frame
size and maps it onto the depth map before taking the median.

Only valid metric samples are used: ``0`` (RealSense "no reading"), ``NaN``
and values outside ``min_depth_m..max_depth_m`` are ignored.  Everything is
fail-soft: a missing depth map or an empty box returns ``None`` rather than
raising.
"""

from __future__ import annotations

import math

import numpy as np


def _clip_bbox(bbox, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Return integer (x1, y1, x2, y2) clipped to the image, or None."""
    try:
        x1, y1, x2, y2 = (float(v) for v in (bbox.x1, bbox.y1, bbox.x2, bbox.y2))
    except (AttributeError, TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    x1 = int(math.floor(min(max(x1, 0.0), width)))
    y1 = int(math.floor(min(max(y1, 0.0), height)))
    x2 = int(math.ceil(min(max(x2, 0.0), width)))
    y2 = int(math.ceil(min(max(y2, 0.0), height)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def sample_depth_bbox(depth: np.ndarray | None, bbox,
                      min_depth_m: float = 0.10,
                      max_depth_m: float = 10.0,
                      min_valid_pixels: int = 5) -> dict | None:
    """Median depth inside ``bbox`` (box coordinates already in depth pixels).

    Returns ``{"distance_m": float | None, "valid_pixels": int,
    "roi": [x1, y1, x2, y2], "coverage": float}`` or ``None`` when there is no
    usable depth image at all.
    """
    if depth is None or getattr(depth, "size", 0) == 0:
        return None
    h, w = depth.shape[:2]
    roi_px = _clip_bbox(bbox, w, h)
    if roi_px is None:
        return None
    x1, y1, x2, y2 = roi_px
    patch = np.asarray(depth[y1:y2, x1:x2], dtype=np.float32)
    if patch.size == 0:
        return None
    valid = np.isfinite(patch) & (patch > min_depth_m) & (patch < max_depth_m)
    n_valid = int(np.count_nonzero(valid))
    result = {
        "distance_m": None,
        "valid_pixels": n_valid,
        "roi": [x1, y1, x2, y2],
        "coverage": round(n_valid / float(patch.size), 3),
    }
    if n_valid < max(1, int(min_valid_pixels)):
        return result
    result["distance_m"] = round(float(np.median(patch[valid])), 3)
    return result


def sample_depth_for_bbox(depth: np.ndarray | None, bbox,
                          frame_size: tuple[int, int] | None = None,
                          **kwargs) -> dict | None:
    """Sample depth for a box expressed in a possibly resized frame.

    ``frame_size`` is ``(width, height)`` of the frame the bbox belongs to.
    When omitted the depth map is assumed to share the bbox coordinate grid.
    """
    if depth is None or getattr(depth, "size", 0) == 0:
        return None
    h, w = depth.shape[:2]
    if frame_size is not None:
        fw, fh = int(frame_size[0]), int(frame_size[1])
        if fw <= 0 or fh <= 0:
            return None
        sx, sy = w / float(fw), h / float(fh)
        if abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6:
            try:
                bbox = type(bbox)(
                    bbox.x1 * sx, bbox.y1 * sy, bbox.x2 * sx, bbox.y2 * sy,
                    score=getattr(bbox, "score", 1.0),
                    label=getattr(bbox, "label", "person"),
                )
            except (TypeError, AttributeError, ValueError):
                return None
    return sample_depth_bbox(depth, bbox, **kwargs)
