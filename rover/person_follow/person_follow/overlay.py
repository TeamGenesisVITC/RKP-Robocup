"""Frame annotation: track boxes, target highlight and status banner."""

from __future__ import annotations

import time

import cv2
import numpy as np

from .tracker import Track

FONT = cv2.FONT_HERSHEY_SIMPLEX

_COLOR_OTHER = (80, 205, 90)
_COLOR_TENTATIVE = (150, 150, 150)
_COLOR_TARGET = (0, 150, 255)
_COLOR_LOST = (60, 60, 230)
_COLOR_TEXT = (240, 240, 240)


def _text(img: np.ndarray, text: str, org: tuple[int, int], scale: float,
          color: tuple[int, int, int], thickness: int = 1) -> None:
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def _label(img: np.ndarray, text: str, x: int, y: int,
           color: tuple[int, int, int], dark_text: bool = False) -> None:
    scale = 0.5
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    y = max(y, th + base + 2)
    x = max(0, min(x, img.shape[1] - tw - 8))
    cv2.rectangle(img, (x, y - th - base - 4), (x + tw + 6, y + 2), color, -1)
    txt_color = (20, 20, 20) if dark_text else _COLOR_TEXT
    _text(img, text, (x + 3, y - base), scale, txt_color, 1)


def _banner(img: np.ndarray, lines: list[str], color: tuple[int, int, int] = (30, 30, 30),
            alpha: float = 0.65) -> None:
    if not lines:
        return
    pad = 6
    heights = []
    for line in lines:
        (tw, th), base = cv2.getTextSize(line, FONT, 0.5, 1)
        heights.append((tw, th, base))
    width = max(h[0] for h in heights) + 2 * pad
    line_h = max(h[1] + h[2] for h in heights) + 4
    height = line_h * len(lines) + 2 * pad
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (min(width, img.shape[1]), height), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    y = pad
    for line, (tw, th, base) in zip(lines, heights):
        y += th + 1
        _text(img, line, (pad, y), 0.5, _COLOR_TEXT, 1)
        y += base + 3


def make_placeholder(width: int, height: int, title: str, subtitle: str = "",
                     detail: str = "") -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (28, 30, 34)
    cv2.rectangle(img, (0, 0), (width - 1, height - 1), (55, 58, 64), 1)
    (tw, th), base = cv2.getTextSize(title, FONT, 0.8, 2)
    _text(img, title, ((width - tw) // 2, height // 2 - 10), 0.8, (210, 210, 210), 2)
    if subtitle:
        (sw, sh), sb = cv2.getTextSize(subtitle, FONT, 0.5, 1)
        _text(img, subtitle, ((width - sw) // 2, height // 2 + 20), 0.5, (150, 155, 165), 1)
    if detail:
        detail = detail[:110]
        (dw, dh), db = cv2.getTextSize(detail, FONT, 0.42, 1)
        _text(img, detail, ((width - dw) // 2, height - 24), 0.42, (130, 120, 120), 1)
    _text(img, time.strftime("%H:%M:%S"), (10, height - 10), 0.42, (100, 105, 115), 1)
    return img


def annotate(frame: np.ndarray, tracks: list[Track], target: dict,
             backend_label: str, fps: float, source_label: str,
             stale: bool = False) -> np.ndarray:
    img = frame.copy()
    target_id = target.get("track_id")
    state = target.get("state", "none")

    for track in tracks:
        if track.time_since_update > 0:
            # Ghost/predicted boxes after a missed detection are confusing in
            # the stream (empty boxes); re-ID still uses the tracker's internal
            # prediction, but only current detections are drawn.
            continue
        b = track.bbox
        x1, y1, x2, y2 = (int(round(v)) for v in (b.x1, b.y1, b.x2, b.y2))
        is_target = state == "acquired" and track.track_id == target_id
        if is_target:
            color, thickness = _COLOR_TARGET, 3
            label = f"TARGET #{track.track_id}  {_sim_text(target.get('similarity'))}"
            dist = _dist_text(target.get("distance_m"))
            if dist:
                label += f"  {dist}"
            _label(img, label, x1, y1 - 6, color, dark_text=True)
        elif not track.confirmed:
            color, thickness = _COLOR_TENTATIVE, 1
            label = f"#{track.track_id} ?"
            _label(img, label, x1, y1 - 6, color, dark_text=True)
        else:
            color, thickness = _COLOR_OTHER, 2
            label = f"#{track.track_id}  {track.score:.2f}"
            _label(img, label, x1, y1 - 6, color, dark_text=True)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

    lines = [f"fps {fps:5.1f}   {backend_label}   source: {source_label}"]
    if state == "acquired":
        dist = _dist_text(target.get("distance_m"))
        lines.append(f"TARGET ACQUIRED  id {target_id}  sim {_sim_text(target.get('similarity'))}"
                     f"  reid {target.get('reid_count', 0)}"
                     + (f"  dist {dist}" if dist else ""))
    elif state == "lost":
        lines.append(f"TARGET LOST  {target.get('lost_seconds', 0):.1f}s  "
                     f"searching... best {target.get('best_reid_score') or 0:.2f}")
    else:
        lines.append("no target - click a person to lock")
    _banner(img, lines)

    if stale:
        _label(img, "STALE FRAME", 8, img.shape[0] - 12, (40, 180, 220))

    if state == "lost":
        hint = "target lost: appearance + motion re-ID running"
        (tw, th), base = cv2.getTextSize(hint, FONT, 0.45, 1)
        cv2.rectangle(img, (0, img.shape[0] - th - base - 10),
                      (tw + 14, img.shape[0]), (35, 20, 20), -1)
        _text(img, hint, (7, img.shape[0] - 8), 0.45, (120, 170, 255), 1)
    return img


def _sim_text(value) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else "--"


def _dist_text(value) -> str:
    return f"{value:.2f} m" if isinstance(value, (int, float)) else ""
