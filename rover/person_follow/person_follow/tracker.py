"""Multi-object tracking.

Two paths:
  * YOLO + an Ultralytics native tracker (BoT-SORT by default; ByteTrack and
    TrackTrack selectable) with native IDs, used when torch is installed.
  * This SORT-lite IoU tracker (greedy IoU association + constant-velocity
    prediction), used with HOG or synthetic detections.

The pipeline consumes only ``Track`` objects, so both paths look identical
downstream.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .options import DEFAULT_TRACKER, TRACKER_CHOICES
from .types import Detection, iou

_TRACKER_CONFIG_DIR = Path(__file__).with_name("tracker_configs")


def tracker_config_path(name: str) -> str:
    """Absolute path to the bundled Ultralytics tracker YAML for ``name``.

    Passing a file path (rather than ``"botsort.yaml"``) means the association
    parameters are ours and are not replaced by a different ultralytics build.
    """
    name = (DEFAULT_TRACKER if name is None else str(name)).lower()
    if name not in TRACKER_CHOICES:
        raise ValueError(
            f"unknown tracker: {name!r} (choose from {', '.join(TRACKER_CHOICES)})")
    path = _TRACKER_CONFIG_DIR / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"tracker config missing: {path}")
    return str(path)


@dataclass
class Track:
    track_id: int
    bbox: Detection
    score: float
    confirmed: bool = True
    hits: int = 1
    time_since_update: int = 0       # frames without a matched detection
    last_update: float = 0.0         # monotonic seconds
    velocity: tuple[float, float] = (0.0, 0.0)  # px / second
    label: str = "person"

    @property
    def center(self) -> tuple[float, float]:
        return self.bbox.center

    def status_dict(self, now: float, is_target: bool = False) -> dict:
        return {
            "id": int(self.track_id),
            "bbox": [round(v, 1) for v in self.bbox.as_list()],
            "score": round(float(self.score), 3),
            "label": self.label,
            "confirmed": bool(self.confirmed),
            "fresh": self.time_since_update == 0,
            "stale_s": round(max(0.0, now - self.last_update), 3),
            "is_target": bool(is_target),
        }


class IoUTracker:
    """Greedy IoU tracker with constant-velocity prediction.

    Deliberately small: no appearance model (that lives in reid.py), no
    Kalman filter, bounded number of tracks, time-based expiry.
    """

    def __init__(self, iou_threshold: float = 0.30, max_age_s: float = 1.5,
                 min_hits: int = 2, max_tracks: int = 64):
        self.iou_threshold = float(iou_threshold)
        self.max_age_s = float(max_age_s)
        self.min_hits = max(1, int(min_hits))
        self.max_tracks = max(1, int(max_tracks))
        self._tracks: list[Track] = []
        self._next_id = 1
        self._pred: dict[int, Detection] = {}

    @property
    def tracks(self) -> list[Track]:
        return self._tracks

    def _predict(self, track: Track, now: float) -> Detection:
        dt = min(max(now - track.last_update, 0.0), 0.5)
        vx, vy = track.velocity
        b = track.bbox
        return Detection(b.x1 + vx * dt, b.y1 + vy * dt,
                         b.x2 + vx * dt, b.y2 + vy * dt,
                         score=b.score, label=b.label)

    def update(self, detections: list[Detection], now: float,
               frame_w: int | None = None, frame_h: int | None = None) -> list[Track]:
        dets = detections[: self.max_tracks]
        if frame_w is not None and frame_h is not None:
            dets = [d.clipped(frame_w, frame_h) for d in dets]

        self._pred = {t.track_id: self._predict(t, now) for t in self._tracks}

        # Greedy association, best IoU first.
        pairs: list[tuple[float, int, int]] = []
        for ti, track in enumerate(self._tracks):
            pred = self._pred[track.track_id]
            for di, det in enumerate(dets):
                score = iou(pred, det)
                if score >= self.iou_threshold:
                    pairs.append((score, ti, di))
        pairs.sort(key=lambda p: p[0], reverse=True)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for score, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            track = self._tracks[ti]
            det = dets[di]
            dt = max(1e-3, min(now - track.last_update, 0.5))
            old_c = track.bbox.center
            new_c = det.center
            vx = 0.5 * track.velocity[0] + 0.5 * (new_c[0] - old_c[0]) / dt
            vy = 0.5 * track.velocity[1] + 0.5 * (new_c[1] - old_c[1]) / dt
            track.velocity = (vx, vy)
            track.bbox = det
            track.score = det.score
            track.label = det.label
            track.hits += 1
            track.time_since_update = 0
            track.last_update = now
            if track.hits >= self.min_hits:
                track.confirmed = True
        matched_ids = {self._tracks[ti].track_id for ti in matched_tracks}

        # Unmatched detections -> new tentative tracks (bounded).
        new_ids: set[int] = set()
        for di, det in enumerate(dets):
            if di in matched_dets:
                continue
            if len(self._tracks) >= self.max_tracks:
                break
            new_ids.add(self._next_id)
            self._tracks.append(Track(
                track_id=self._next_id,
                bbox=det,
                score=det.score,
                confirmed=self.min_hits <= 1,
                hits=1,
                time_since_update=0,
                last_update=now,
                label=det.label,
            ))
            self._next_id += 1

        # Age unmatched tracks and expire them.
        alive: list[Track] = []
        for track in self._tracks:
            if track.track_id in matched_ids or track.track_id in new_ids:
                alive.append(track)
                continue
            track.time_since_update += 1
            track.bbox = self._pred[track.track_id]
            if now - track.last_update <= self.max_age_s:
                alive.append(track)
        self._tracks = alive[: self.max_tracks]
        self._pred.clear()
        return sorted(self._tracks, key=lambda t: t.track_id)

    def reset(self) -> None:
        self._tracks.clear()
        self._pred.clear()
        self._next_id = 1


def track_from_native(track_id: int, bbox: Detection, score: float,
                      now: float) -> Track:
    """Adapt a native Ultralytics tracker result to the pipeline's Track type."""
    return Track(
        track_id=int(track_id),
        bbox=bbox,
        score=score,
        confirmed=int(track_id) > 0,
        hits=1,
        time_since_update=0,
        last_update=now,
        label=bbox.label,
    )
