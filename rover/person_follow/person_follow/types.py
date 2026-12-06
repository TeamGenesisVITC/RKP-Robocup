"""Small shared value objects."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FramePacket:
    """One colour frame and, when the sensor provides it, an aligned depth map.

    ``depth`` is a float32 array in **metres** with the same pixel grid as
    ``color``; invalid pixels are ``0`` or ``NaN``.  Sources that only deliver
    colour leave it ``None``.  Keeping the pair together avoids mixing a colour
    frame with the depth frame from a different capture.
    """

    color: np.ndarray
    depth: np.ndarray | None = None
    timestamp: float = 0.0
    depth_scale: float | None = None


@dataclass
class Detection:
    """Axis-aligned detection in frame pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0
    label: str = "person"

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    def clipped(self, frame_w: int, frame_h: int) -> "Detection":
        return Detection(
            x1=min(max(self.x1, 0.0), frame_w),
            y1=min(max(self.y1, 0.0), frame_h),
            x2=min(max(self.x2, 0.0), frame_w),
            y2=min(max(self.y2, 0.0), frame_h),
            score=self.score,
            label=self.label,
        )

    def as_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


def iou(a: Detection, b: Detection) -> float:
    """Intersection over union of two detections."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0
