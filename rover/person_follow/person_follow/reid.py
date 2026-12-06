"""Appearance signatures and target re-identification.

Mandatory descriptor: a smoothed, normalized 2-D hue/saturation histogram of
the torso (16x4 bins, saturation/value masked).  Optional descriptors, only if
the user installed and enabled them:

  * OSNet (``torchreid``) 512-d embedding, cosine similarity.
  * InsightFace ``buffalo_s`` face embedding, cosine similarity.

Matching combines appearance with a weak constant-velocity position prior.
Re-ID is only attempted on *fresh, confirmed* tracks; a lock is dropped after a
short grace period when its track stops receiving detections, which puts the
target into the LOST state until a new track matches above threshold.
"""

from __future__ import annotations

import logging
import math
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .options import DEFAULT_OSNET_MODEL, OSNET_FALLBACK_MODEL
from .tracker import Track
from .types import Detection

log = logging.getLogger(__name__)

_TORSO_Y0 = 0.16
_TORSO_Y1 = 0.60
_TORSO_X_MARGIN = 0.18


# ---------------------------------------------------------------------------
# low-level descriptors
# ---------------------------------------------------------------------------

def torso_crop(frame: np.ndarray, bbox: Detection, min_height: int = 48) -> np.ndarray | None:
    """Crop the torso region: avoids the head/face and the legs/feet."""
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    x1 = int(round(min(max(bbox.x1, 0), w - 1)))
    y1 = int(round(min(max(bbox.y1, 0), h - 1)))
    x2 = int(round(min(max(bbox.x2, 0), w)))
    y2 = int(round(min(max(bbox.y2, 0), h)))
    bw, bh = x2 - x1, y2 - y1
    if bw < 12 or bh < min_height:
        return None
    ty1 = y1 + int(bh * _TORSO_Y0)
    ty2 = y1 + int(bh * _TORSO_Y1)
    mx = int(bw * _TORSO_X_MARGIN)
    tx1, tx2 = x1 + mx, x2 - mx
    if ty2 - ty1 < 16 or tx2 - tx1 < 8:
        return None
    return frame[ty1:ty2, tx1:tx2].copy()


def body_crop(frame: np.ndarray, bbox: Detection, margin: float = 0.04) -> np.ndarray | None:
    """Full-body crop for OSNet; it was trained on whole-person images."""
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox.x1, bbox.y1, bbox.x2, bbox.y2
    mx = (x2 - x1) * margin
    my = (y2 - y1) * margin
    x1, x2 = int(max(0, x1 - mx)), int(min(w, x2 + mx))
    y1, y2 = int(max(0, y1 - my)), int(min(h, y2 + my))
    if x2 - x1 < 16 or y2 - y1 < 32:
        return None
    return frame[y1:y2, x1:x2].copy()


def face_crop(frame: np.ndarray, bbox: Detection) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1 = int(round(min(max(bbox.x1, 0), w - 1)))
    y1 = int(round(min(max(bbox.y1, 0), h - 1)))
    x2 = int(round(min(max(bbox.x2, 0), w)))
    y2 = int(round(min(max(bbox.y2, 0), h)))
    bw, bh = x2 - x1, y2 - y1
    if bw < 12 or bh < 32:
        return None
    mx = int(bw * 0.05)
    fy2 = y1 + int(bh * 0.38)
    crop = frame[max(0, y1):fy2, max(0, x1 - mx):min(w, x2 + mx)]
    return crop.copy() if crop.size else None


def hsv_hist(patch: np.ndarray) -> np.ndarray:
    """Smoothed, normalized H-S histogram, L1 norm, masked to colourful pixels.

    Hue has 16 bins (11.25 deg); saturation has 4 coarse bins with a small
    Gaussian blur so modest lighting/white-balance shifts do not fall into
    disjoint bins (plain histogram intersection is otherwise very brittle).
    """
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] > 35) & (hsv[:, :, 2] > 25)).astype(np.uint8)
    hist = cv2.calcHist([hsv], [0, 1], mask, [16, 4], [0, 180, 0, 256])
    if float(hist.sum()) < 1e-6:
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 4], [0, 180, 0, 256])
    hist = cv2.GaussianBlur(hist, (0, 0), 1.0)
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist.astype(np.float32)


def hist_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Histogram intersection in [0, 1]."""
    if a is None or b is None:
        return 0.0
    return float(np.clip(cv2.compareHist(a, b, cv2.HISTCMP_INTERSECT), 0.0, 1.0))


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def position_similarity(sig: "Signature", bbox: Detection, now: float,
                        frame_shape: tuple[int, int]) -> float:
    """Gaussian similarity between a candidate and the predicted target centre."""
    h, w = frame_shape[:2]
    if w <= 0 or h <= 0:
        return 0.0
    dt = min(max(now - sig.last_seen, 0.0), 10.0)
    px = sig.center[0] + sig.velocity[0] * dt
    py = sig.center[1] + sig.velocity[1] * dt
    cx, cy = bbox.center
    dist = math.hypot((cx - px) / w, (cy - py) / h)
    sigma = 0.18 + 0.04 * dt
    return float(math.exp(-((dist / sigma) ** 2)))


# ---------------------------------------------------------------------------
# optional embedders
# ---------------------------------------------------------------------------

def _feature_extractor(model_name: str, model_path: str, device: str):
    """Construct torchreid's FeatureExtractor from either package layout.

    Kept as a module-level function so tests can substitute it without torch
    or a downloaded checkpoint.
    """
    try:  # torchreid >= 0.2.5 layout
        from torchreid.reid.utils import FeatureExtractor  # type: ignore
    except Exception:  # older layout
        from torchreid.utils import FeatureExtractor  # type: ignore
    return FeatureExtractor(model_name=model_name, model_path=model_path,
                            device=device, verbose=False)


def default_checkpoint_dir() -> Path:
    """torch.hub checkpoint directory (honours ``TORCH_HOME``)."""
    root = os.environ.get("TORCH_HOME") or "~/.cache/torch"
    return Path(os.path.expanduser(root)) / "checkpoints"


def resolve_osnet_checkpoint(model_name: str,
                             checkpoint_dir: str | os.PathLike | None = None
                             ) -> tuple[str, str, str]:
    """Pick the model/weights to load, falling back to OSNet x0.25.

    Returns ``(actual_model, checkpoint_path, note)``.  A requested model whose
    ``<name>_msmt17.pth`` is absent falls back to ``osnet_x0_25`` (the previous
    default).  If that checkpoint is absent too, ``checkpoint_path`` is empty
    and torchreid uses ImageNet features; the note says so explicitly.
    """
    directory = (Path(checkpoint_dir) if checkpoint_dir is not None
                 else default_checkpoint_dir())
    requested = model_name or DEFAULT_OSNET_MODEL
    wanted = directory / f"{requested}_msmt17.pth"
    if wanted.is_file():
        return requested, str(wanted), ""

    fallback = directory / f"{OSNET_FALLBACK_MODEL}_msmt17.pth"
    fallback_path = str(fallback) if fallback.is_file() else ""
    detail = "MSMT17 checkpoint" if fallback_path else "ImageNet features (not ReID-trained)"
    note = (f"{requested} MSMT17 checkpoint not found at {wanted}; "
            f"using {OSNET_FALLBACK_MODEL} {detail}")
    return OSNET_FALLBACK_MODEL, fallback_path, note


class OSNetEmbedder:
    name = "osnet"

    def __init__(self, model_name: str = DEFAULT_OSNET_MODEL,
                 device: str | None = None, model_path: str | None = None,
                 checkpoint_dir: str | os.PathLike | None = None):
        import torch  # noqa: F401 - deliberately lazy/optional

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.requested_model = model_name or DEFAULT_OSNET_MODEL
        self.fallback_note = ""

        if model_path is None:
            # Person-ReID weights (MSMT17) are downloaded once with gdown; if
            # they are absent torchreid silently uses ImageNet features, which
            # are much weaker.  The AIN x1.0 default falls back to x0.25 when
            # its checkpoint has not been fetched yet.
            actual, model_path, self.fallback_note = resolve_osnet_checkpoint(
                self.requested_model, checkpoint_dir)
        else:
            actual = self.requested_model
            model_path = os.path.expanduser(model_path)
            if not os.path.isfile(model_path):
                self.fallback_note = (f"OSNet checkpoint not found at {model_path}; "
                                      "falling back to the model-zoo default")
                actual, model_path, extra = resolve_osnet_checkpoint(
                    self.requested_model, checkpoint_dir)
                if extra:
                    self.fallback_note = f"{self.fallback_note}; {extra}"

        self.model_name = actual
        try:
            self._extractor = _feature_extractor(actual, model_path, device)
        except Exception as exc:
            if actual == OSNET_FALLBACK_MODEL:
                raise
            # e.g. this torchreid build does not know the AIN architecture.
            log.warning("OSNet %s failed to load (%s); falling back to %s",
                        actual, exc, OSNET_FALLBACK_MODEL)
            self.fallback_note = (f"{actual} failed to load: "
                                  f"{type(exc).__name__}: {exc}; using "
                                  f"{OSNET_FALLBACK_MODEL}")
            actual, model_path, extra = resolve_osnet_checkpoint(
                OSNET_FALLBACK_MODEL, checkpoint_dir)
            self.model_name = actual
            self._extractor = _feature_extractor(actual, model_path, device)
            if extra:
                self.fallback_note = f"{self.fallback_note}; {extra}"

        self.reid_weights = bool(model_path)
        detail = "msmt17" if self.reid_weights else "imagenet (not ReID-trained)"
        fallback = (f" (fallback from {self.requested_model})"
                    if self.model_name != self.requested_model else "")
        self.detail = (f"torchreid {self.model_name} {detail} on {device}{fallback}")

    def embed(self, crop: np.ndarray) -> np.ndarray | None:
        # OpenCV frames are BGR; torchreid wraps numpy arrays with ToPILImage,
        # which assumes RGB. Feeding BGR measurably degrades the embedding.
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        feats = self._extractor([rgb])
        if hasattr(feats, "detach"):
            feats = feats.detach().cpu().numpy()
        vec = np.asarray(feats, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(vec))
        return vec / n if n > 1e-9 else None


class FaceEmbedder:
    name = "face"

    def __init__(self, device: str | None = None):
        import torch  # noqa: F401
        from insightface.app import FaceAnalysis  # type: ignore

        use_cuda = (device == "cuda") or (device is None and torch.cuda.is_available())
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda
                     else ["CPUExecutionProvider"])
        self.device = "cuda" if use_cuda else "cpu"
        self.detail = f"InsightFace buffalo_s on {self.device}"
        self._app = FaceAnalysis(name="buffalo_s", providers=providers)
        self._app.prepare(ctx_id=0 if use_cuda else -1, det_size=(160, 160))

    def embed(self, crop: np.ndarray) -> np.ndarray | None:
        faces = self._app.get(crop)
        if not faces:
            return None
        face = max(faces, key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            emb = face.embedding
        vec = np.asarray(emb, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(vec))
        return vec / n if n > 1e-9 else None


# ---------------------------------------------------------------------------
# signature / matching
# ---------------------------------------------------------------------------

@dataclass
class Appearance:
    hist: np.ndarray
    osnet: np.ndarray | None = None
    face: np.ndarray | None = None


@dataclass
class Similarity:
    score: float
    hsv: float
    osnet: float | None = None
    face: float | None = None

    def as_dict(self) -> dict:
        return {
            "score": round(self.score, 4),
            "hsv": round(self.hsv, 4),
            "osnet": round(self.osnet, 4) if self.osnet is not None else None,
            "face": round(self.face, 4) if self.face is not None else None,
        }


@dataclass
class Signature:
    hist: np.ndarray
    center: tuple[float, float]
    velocity: tuple[float, float]
    bbox_size: tuple[float, float]
    created_at: float
    last_seen: float
    osnet: np.ndarray | None = None
    face: np.ndarray | None = None
    samples: int = 1
    updates: int = 0


class AppearanceEngine:
    def __init__(self, use_osnet: bool = False, use_face: bool = False,
                 osnet_model: str = DEFAULT_OSNET_MODEL, min_height: int = 48):
        self.min_height = int(min_height)
        self.notes: deque[str] = deque(maxlen=12)
        self.osnet: OSNetEmbedder | None = None
        self.face: FaceEmbedder | None = None
        self._failures = {"osnet": 0, "face": 0}
        if use_osnet:
            try:
                self.osnet = OSNetEmbedder(osnet_model)
                self.notes.append(self.osnet.detail)
                if self.osnet.fallback_note:
                    self.notes.append(self.osnet.fallback_note)
                    log.warning("%s", self.osnet.fallback_note)
                if not self.osnet.reid_weights:
                    self.notes.append(
                        "OSNet has ImageNet weights, not MSMT17 ReID weights - "
                        "fetch osnet_ain_x1_0_msmt17.pth with gdown "
                        "1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal")
            except Exception as exc:
                self.notes.append(f"OSNet disabled: {type(exc).__name__}: {exc}")
                log.warning("OSNet unavailable: %s", exc)
        if use_face:
            try:
                self.face = FaceEmbedder()
            except Exception as exc:
                self.notes.append(f"face disabled: {type(exc).__name__}: {exc}")
                log.warning("face embedder unavailable: %s", exc)

    @property
    def modalities(self) -> list[str]:
        mods = ["hsv"]
        if self.osnet is not None:
            mods.append("osnet")
        if self.face is not None:
            mods.append("face")
        return mods

    def _note_failure(self, kind: str, exc: Exception) -> None:
        self._failures[kind] += 1
        count = self._failures[kind]
        msg = f"{kind} inference failed: {type(exc).__name__}: {exc}"
        if count <= 2:
            self.notes.append(msg)
            log.warning("%s", msg)
        if count == 3:
            if kind == "osnet":
                self.osnet = None
            elif kind == "face":
                self.face = None
            self.notes.append(f"{kind} disabled after 3 failures")
            log.error("%s disabled after 3 failures", kind)

    def extract(self, frame: np.ndarray, bbox: Detection,
                with_embeddings: bool = True) -> Appearance | None:
        crop = torso_crop(frame, bbox, self.min_height)
        if crop is None:
            return None
        app = Appearance(hist=hsv_hist(crop))
        if not with_embeddings:
            return app
        if self.osnet is not None:
            body = body_crop(frame, bbox)
            if body is not None:
                try:
                    app.osnet = self.osnet.embed(body)
                except Exception as exc:  # keep the pipeline alive
                    self._note_failure("osnet", exc)
        if self.face is not None:
            fc = face_crop(frame, bbox)
            if fc is not None:
                try:
                    app.face = self.face.embed(fc)
                except Exception as exc:
                    self._note_failure("face", exc)
        return app

    def compare(self, sig: Signature, app: Appearance) -> Similarity:
        hsv = hist_similarity(sig.hist, app.hist)
        score = hsv
        osnet_sim = None
        face_sim = None
        if sig.osnet is not None and app.osnet is not None:
            osnet_sim = max(0.0, _cosine(sig.osnet, app.osnet))
            # A person-ReID embedding is far more discriminative than colour,
            # so it dominates. HSV is only a tie-breaker.
            score = 0.85 * osnet_sim + 0.15 * hsv
        if sig.face is not None and app.face is not None:
            face_sim = max(0.0, _cosine(sig.face, app.face))
            if osnet_sim is not None:
                score = 0.50 * face_sim + 0.40 * osnet_sim + 0.10 * hsv
            else:
                score = 0.65 * face_sim + 0.35 * hsv
        return Similarity(score=float(np.clip(score, 0.0, 1.0)), hsv=hsv,
                          osnet=osnet_sim, face=face_sim)


class TorsoHistory:
    """Short per-track histogram history, used to average the enrolment sample."""

    def __init__(self, maxlen: int = 6, max_tracks: int = 48):
        self.maxlen = maxlen
        self.max_tracks = max_tracks
        self._data: dict[int, tuple[deque, float]] = {}

    def update(self, tracks: list[Track], frame: np.ndarray, now: float,
               min_height: int = 48) -> None:
        for track in tracks:
            if not track.confirmed or track.time_since_update > 0:
                continue
            crop = torso_crop(frame, track.bbox, min_height)
            if crop is None:
                continue
            d, _ = self._data.get(track.track_id, (deque(maxlen=self.maxlen), now))
            d.append(hsv_hist(crop))
            self._data[track.track_id] = (d, now)
        self._prune(now)

    def _prune(self, now: float) -> None:
        dead = [tid for tid, (_, seen) in self._data.items() if now - seen > 5.0]
        for tid in dead:
            self._data.pop(tid, None)
        if len(self._data) > self.max_tracks:
            oldest = sorted(self._data.items(), key=lambda kv: kv[1][1])
            for tid, _ in oldest[: len(self._data) - self.max_tracks]:
                self._data.pop(tid, None)

    def mean(self, track_id: int) -> np.ndarray | None:
        entry = self._data.get(track_id)
        if not entry or not entry[0]:
            return None
        hist = np.mean(np.stack(list(entry[0]), axis=0), axis=0).astype(np.float32)
        s = float(hist.sum())
        return hist / s if s > 1e-9 else None


def select_track_at(tracks: list[Track], x: float, y: float,
                    max_dist: float = 60.0) -> Track | None:
    """Pick the person under (or nearest to) a click."""
    usable = [t for t in tracks if t.confirmed and t.time_since_update == 0]
    if not usable:
        return None

    def distance(track: Track) -> float:
        b = track.bbox
        if b.x1 <= x <= b.x2 and b.y1 <= y <= b.y2:
            return 0.0
        dx = max(b.x1 - x, 0.0, x - b.x2)
        dy = max(b.y1 - y, 0.0, y - b.y2)
        return math.hypot(dx, dy)

    best = min(usable, key=distance)
    if distance(best) > max_dist:
        return None
    # If the click lands inside several boxes, prefer the smaller (nearer) one.
    inside = [t for t in usable
              if t.bbox.x1 <= x <= t.bbox.x2 and t.bbox.y1 <= y <= t.bbox.y2]
    if inside:
        return min(inside, key=lambda t: t.bbox.width * t.bbox.height)
    return best


class TargetManager:
    """Owns the locked target signature and its ACQUIRED/LOST state machine.

    All public methods are called from the pipeline worker thread (except
    ``snapshot`` which the HTTP thread calls under the pipeline lock).
    """

    def __init__(self, cfg, engine: AppearanceEngine, history: TorsoHistory):
        self.cfg = cfg
        self.engine = engine
        self.history = history
        self.state = "none"
        self.sig: Signature | None = None
        self.track_id: int | None = None
        self.last_track_id: int | None = None
        self.enrolled_at: float | None = None
        self.lost_since: float | None = None
        self.last_similarity: float | None = None
        self.last_parts: dict = {}
        self.best_reid_score: float | None = None
        self.reid_count = 0
        self._guard = 0
        self._exclude_id: int | None = None
        self._exclude_until = 0.0
        self._embed_cache: dict[int, tuple[float, Appearance]] = {}
        self._switch_hits = 0
        self._pending_reid_id: int | None = None
        self._pending_reid_hits = 0

    # A person-ReID embedding changes the similarity scale; keep HSV-only
    # locks permissive but require a stronger floor when OSNet is active.
    _SWITCH_MARGIN = 0.12
    _SWITCH_FRAMES = 3
    _REID_MARGIN = 0.08
    _REID_FRAMES = 3

    def _floor(self) -> float:
        if self.engine.osnet is not None or self.engine.face is not None:
            return max(self.cfg.appearance_floor, 0.45)
        return self.cfg.appearance_floor

    # -- enrolment -------------------------------------------------------
    def enroll(self, frame: np.ndarray, tracks: list[Track], now: float,
               click: tuple[float, float] | None = None,
               track_id: int | None = None) -> dict:
        track = None
        if track_id is not None:
            track = next((t for t in tracks if t.track_id == track_id
                          and t.confirmed and t.time_since_update == 0), None)
            if track is None:
                return {"ok": False, "error": f"track {track_id} is not currently visible"}
        else:
            if click is None:
                return {"ok": False, "error": "click coordinates required"}
            track = select_track_at(tracks, click[0], click[1], self.cfg.click_max_dist_px)
            if track is None:
                return {"ok": False, "error": "no person at click"}

        app = self.engine.extract(frame, track.bbox, with_embeddings=True)
        if app is None:
            return {"ok": False,
                    "error": "person box too small for a torso signature; step closer"}
        hist = self.history.mean(track.track_id)
        if hist is not None:
            hist = 0.5 * hist + 0.5 * app.hist
            s = float(hist.sum())
            hist = hist / s if s > 1e-9 else app.hist
        else:
            hist = app.hist

        self.sig = Signature(
            hist=hist,
            center=track.center,
            velocity=track.velocity,
            bbox_size=(track.bbox.width, track.bbox.height),
            created_at=now,
            last_seen=now,
            osnet=app.osnet,
            face=app.face,
            samples=1,
        )
        self.state = "acquired"
        self.track_id = track.track_id
        self.last_track_id = track.track_id
        self.enrolled_at = now
        self.lost_since = None
        self.last_similarity = 1.0
        self.last_parts = {"hsv": 1.0}
        self.best_reid_score = None
        self.reid_count = 0
        self._guard = 0
        self._exclude_id = None
        self._switch_hits = 0
        self._pending_reid_id = None
        self._pending_reid_hits = 0
        self._embed_cache.pop(track.track_id, None)
        return {
            "ok": True,
            "track_id": track.track_id,
            "label": track.label,
            "modalities": self.engine.modalities,
            "bbox": [round(v, 1) for v in track.bbox.as_list()],
        }

    def force_lost(self, now: float) -> None:
        """Mark the lock lost (used when the camera signal disappears)."""
        if self.state == "acquired":
            self._mark_lost(now)

    def clear(self) -> None:
        self.state = "none"
        self.sig = None
        self.track_id = None
        self.last_track_id = None
        self.enrolled_at = None
        self.lost_since = None
        self.last_similarity = None
        self.last_parts = {}
        self.best_reid_score = None
        self.reid_count = 0
        self._guard = 0
        self._exclude_id = None
        self._switch_hits = 0
        self._pending_reid_id = None
        self._pending_reid_hits = 0
        self._embed_cache.clear()

    # -- per-frame update ------------------------------------------------
    def update(self, frame: np.ndarray, tracks: list[Track], now: float) -> None:
        if self.sig is None:
            return
        frame_shape = frame.shape[:2]
        if self.state == "acquired":
            track = next((t for t in tracks if t.track_id == self.track_id), None)
            if track is None:
                # Give the source/tracker a short grace period before declaring
                # the target lost (single dropped detection, camera hiccup).
                if now - self.sig.last_seen > self.cfg.target_lost_grace_s:
                    self._mark_lost(now)
                return
            fresh = (track.confirmed and track.time_since_update == 0
                     and now - track.last_update <= self.cfg.target_lost_grace_s)
            if not fresh:
                if now - self.sig.last_seen > self.cfg.target_lost_grace_s:
                    self._mark_lost(now)
            else:
                score = self._update_acquired(frame, track, now)
                if score is not None:
                    self._check_switch(frame, tracks, now, score)
            return
        if self.state == "lost":
            self._try_reidentify(frame, tracks, now, frame_shape)

    def _check_switch(self, frame: np.ndarray, tracks: list[Track], now: float,
                      current_score: float) -> None:
        """Catch ByteTrack ID swaps.

        ByteTrack is motion-only: when two people cross, the locked ID can end
        up on the wrong body. If another visible track looks clearly more like
        the signature for a few consecutive frames, drop the lock and let the
        re-ID stage pick the right person (the wrong ID is excluded briefly).
        """
        best: tuple[float, int] | None = None
        for t in tracks:
            if (t.track_id == self.track_id or not t.confirmed
                    or t.time_since_update != 0):
                continue
            app = self._appearance_for(frame, t, now)
            if app is None:
                continue
            sim = self.engine.compare(self.sig, app)
            if best is None or sim.score > best[0]:
                best = (sim.score, t.track_id)
        if best is not None and best[0] > current_score + self._SWITCH_MARGIN:
            self._switch_hits += 1
            if self._switch_hits >= self._SWITCH_FRAMES:
                log.info("locked track %s scored %.2f but track %s scored %.2f; re-ID",
                         self.track_id, current_score, best[1], best[0])
                self._mark_lost(now)
        else:
            self._switch_hits = 0

    def _appearance_for(self, frame: np.ndarray, track: Track, now: float) -> Appearance | None:
        app = self.engine.extract(frame, track.bbox, with_embeddings=False)
        if app is None:
            return None
        if self.engine.osnet is None and self.engine.face is None:
            return app
        cached = self._embed_cache.get(track.track_id)
        ttl = self.cfg.osnet_interval_s if self.engine.osnet is not None else self.cfg.face_interval_s
        if cached is not None and now - cached[0] < ttl:
            app.osnet = cached[1].osnet
            app.face = cached[1].face
            return app
        full = self.engine.extract(frame, track.bbox, with_embeddings=True)
        if full is not None:
            app.osnet, app.face = full.osnet, full.face
            self._embed_cache[track.track_id] = (now, Appearance(full.hist, full.osnet, full.face))
            if len(self._embed_cache) > 64:
                for tid in list(self._embed_cache.keys())[:-32]:
                    self._embed_cache.pop(tid, None)
        return app

    def _update_acquired(self, frame: np.ndarray, track: Track, now: float) -> float | None:
        app = self._appearance_for(frame, track, now)
        if app is None:
            self._guard += 1
            if self._guard >= self.cfg.switch_guard_frames:
                self._mark_lost(now)
            return None

        sim = self.engine.compare(self.sig, app)
        if sim.score < self._floor():
            self._guard += 1
            if self._guard >= self.cfg.switch_guard_frames:
                self._mark_lost(now)
            return None
        self._guard = 0

        self.last_similarity = sim.score
        self.last_parts = sim.as_dict()
        self.sig.velocity = track.velocity
        self.sig.last_seen = now
        self.sig.center = track.center
        self.sig.bbox_size = (track.bbox.width, track.bbox.height)
        self.sig.samples += 1

        # Deliberately NO signature drift here. Slowly blending the stored
        # appearance toward the currently locked track is how the lock migrated
        # onto the friend when ByteTrack swapped IDs. The signature is fixed at
        # enrolment; only re-enrolment changes it.
        return sim.score

    def _mark_lost(self, now: float) -> None:
        if self.state != "acquired":
            return
        self.state = "lost"
        self.lost_since = now
        self.last_track_id = self.track_id
        if self.track_id is not None:
            self._exclude_id = self.track_id
            self._exclude_until = now + 0.5
        self.track_id = None
        self._guard = 0
        self.best_reid_score = None
        self._switch_hits = 0
        self._pending_reid_id = None
        self._pending_reid_hits = 0

    def _try_reidentify(self, frame: np.ndarray, tracks: list[Track], now: float,
                        frame_shape: tuple[int, int]) -> None:
        candidates = [t for t in tracks
                      if t.confirmed and t.time_since_update == 0
                      and not (t.track_id == self._exclude_id and now < self._exclude_until)]
        if not candidates or self.sig is None:
            return

        embeddings = self.engine.osnet is not None or self.engine.face is not None
        results: list[tuple[float, Track, Similarity]] = []
        for track in candidates[:8]:
            if embeddings:
                # Do NOT prefilter on HSV here. HSV is what scored the friend
                # 0.92 and the real target 0.68; let the ReID embedding decide.
                app = self._appearance_for(frame, track, now)
            else:
                app = self.engine.extract(frame, track.bbox, with_embeddings=False)
                if app is not None and hist_similarity(self.sig.hist, app.hist) < self._floor():
                    app = None
            if app is None:
                continue
            sim = self.engine.compare(self.sig, app)
            if sim.score < self._floor():
                continue
            pos = position_similarity(self.sig, track.bbox, now, frame_shape)
            results.append((0.85 * sim.score + 0.15 * pos, track, sim))

        if not results:
            self.best_reid_score = 0.0
            self._pending_reid_id = None
            self._pending_reid_hits = 0
            return
        results.sort(key=lambda item: item[0], reverse=True)
        combined, track, sim = results[0]
        runner_up = results[1][0] if len(results) > 1 else 0.0
        self.best_reid_score = combined

        # Reject ambiguous frames: one candidate must clearly beat the others.
        if combined < self.cfg.similarity_threshold:
            self._pending_reid_id = None
            self._pending_reid_hits = 0
            return
        if len(results) > 1 and (combined - runner_up) < self._REID_MARGIN:
            self._pending_reid_id = None
            self._pending_reid_hits = 0
            return

        # Require the same track to win for a few consecutive frames.
        if self._pending_reid_id != track.track_id:
            self._pending_reid_id = track.track_id
            self._pending_reid_hits = 0
        self._pending_reid_hits += 1
        if self._pending_reid_hits < self._REID_FRAMES:
            return

        # Re-acquired.
        was_lost = now - (self.lost_since or now)
        self.state = "acquired"
        self.track_id = track.track_id
        self.last_track_id = track.track_id
        self.lost_since = None
        self.reid_count += 1
        self.last_similarity = combined
        self.last_parts = sim.as_dict()
        self._guard = 0
        self._exclude_id = None
        self._switch_hits = 0
        self._pending_reid_id = None
        self._pending_reid_hits = 0
        self.sig.center = track.center
        self.sig.velocity = track.velocity
        self.sig.bbox_size = (track.bbox.width, track.bbox.height)
        self.sig.last_seen = now
        log.info("re-identified target on track %s after %.1fs (score %.2f, runner-up %.2f)",
                 track.track_id, was_lost, combined, runner_up)

    # -- status ----------------------------------------------------------
    def snapshot(self, now: float) -> dict:
        if self.sig is None:
            return {
                "state": "none",
                "track_id": None,
                "last_track_id": None,
                "similarity": None,
                "last_similarity": None,
                "lost_seconds": 0.0,
                "enrolled_seconds": 0.0,
                "reid_count": 0,
                "best_reid_score": None,
                "threshold": self.cfg.similarity_threshold,
                "modalities": self.engine.modalities,
                "parts": {},
                "distance_m": None,
                "depth": None,
            }
        lost_seconds = (now - self.lost_since) if (self.state == "lost" and self.lost_since) else 0.0
        return {
            "state": self.state,
            "track_id": self.track_id,
            "last_track_id": self.last_track_id,
            "similarity": (round(self.last_similarity, 4)
                           if self.state == "acquired" and self.last_similarity is not None
                           else None),
            "last_similarity": (round(self.last_similarity, 4)
                                if self.last_similarity is not None else None),
            "lost_seconds": round(max(0.0, lost_seconds), 2),
            "enrolled_seconds": round(max(0.0, now - self.enrolled_at), 2)
            if self.enrolled_at else 0.0,
            "reid_count": int(self.reid_count),
            "best_reid_score": (round(self.best_reid_score, 4)
                                if self.best_reid_score is not None else None),
            "threshold": round(self.cfg.similarity_threshold, 3),
            "modalities": self.engine.modalities,
            "parts": self.last_parts,
            "distance_m": None,
            "depth": None,
            "engine_notes": list(self.engine.notes)[-3:],
        }
