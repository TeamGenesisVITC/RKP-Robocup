"""Person detection backends.

Default is Ultralytics YOLO11n (COCO class 0) with BoT-SORT (ByteTrack and
TrackTrack are selectable).  If torch / ultralytics are not installed the
pipeline falls back to OpenCV's HOG+linear SVM people detector, which needs no
extra packages.  The synthetic backend is
only for the test source: it returns the scene's ground-truth boxes so the
tracking / re-ID logic can be exercised without any model.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .options import DEFAULT_TRACKER, TRACKER_LABELS
from .tracker import tracker_config_path
from .types import Detection

log = logging.getLogger(__name__)


class BackendUnavailable(RuntimeError):
    """Raised when a requested detector cannot be constructed."""


@dataclass
class Inference:
    detections: list[Detection]
    tracked: list[tuple[int, Detection, float]] | None = None


class BaseBackend:
    name = "base"
    detail = ""

    def infer(self, frame: np.ndarray, source, now: float) -> Inference:
        raise NotImplementedError

    @property
    def native_tracking(self) -> bool:
        return False

    def status(self) -> dict:
        return {"backend": self.name, "detail": self.detail,
                "native_tracking": self.native_tracking}


class YoloBackend(BaseBackend):
    name = "yolo"
    native_tracking = True

    def __init__(self, model_path: str, conf: float, iou: float, imgsz: int,
                 tracker: str = DEFAULT_TRACKER):
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on environment
            raise BackendUnavailable(f"ultralytics not available: {exc}") from exc
        logging.getLogger("ultralytics").setLevel(logging.WARNING)
        self.model_path = model_path
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.tracker_name = (tracker or DEFAULT_TRACKER).lower()
        self.tracker_config = tracker_config_path(self.tracker_name)
        try:
            self.model = YOLO(model_path)
        except Exception as exc:  # pragma: no cover
            raise BackendUnavailable(f"could not load {model_path}: {exc}") from exc
        self._device = "unknown"
        label = TRACKER_LABELS.get(self.tracker_name, self.tracker_name)
        self.detail = f"Ultralytics YOLO11 ({model_path}) + {label}"

    def infer(self, frame: np.ndarray, source, now: float) -> Inference:
        results = self.model.track(
            frame,
            persist=True,
            classes=[0],
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            tracker=self.tracker_config,
            verbose=False,
        )
        self._device = str(getattr(self.model, "device", "unknown"))
        if not results:
            return Inference([], [])
        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return Inference([], [])
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        ids = None
        if getattr(boxes, "id", None) is not None:
            ids = boxes.id.detach().cpu().numpy().astype(int)
        detections: list[Detection] = []
        tracked: list[tuple[int, Detection, float]] = []
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
            det = Detection(x1, y1, x2, y2, float(confs[i]), "person")
            detections.append(det)
            # Negative IDs are transient (first frames before the tracker
            # assigns an ID); they are shown but cannot be locked by ID.
            tid = int(ids[i]) if ids is not None else -(i + 1)
            tracked.append((tid, det, float(confs[i])))
        return Inference(detections, tracked)

    def status(self) -> dict:
        data = super().status()
        data.update({"model": self.model_path, "device": self._device,
                     "conf": self.conf, "imgsz": self.imgsz})
        return data


class HogBackend(BaseBackend):
    name = "hog"
    detail = "OpenCV HOG + Dalal-Triggs SVM (no torch)"

    def __init__(self, score_min: float, max_detections: int):
        self.score_min = float(score_min)
        self.max_detections = int(max_detections)
        self._hog = cv2.HOGDescriptor()
        # OpenCV >= 4.11 exposes HOGDescriptor_getDefaultPeopleDetector;
        # older builds used HOGDescriptor_getPeopleDetector64x128.
        getter = getattr(cv2, "HOGDescriptor_getDefaultPeopleDetector", None)
        if getter is None:
            getter = getattr(cv2, "HOGDescriptor_getPeopleDetector64x128", None)
        if getter is None:
            raise BackendUnavailable("OpenCV build has no HOG people detector")
        try:
            self._hog.setSVMDetector(getter())
        except Exception as exc:
            raise BackendUnavailable(f"could not initialise HOG SVM: {exc}") from exc

    def infer(self, frame: np.ndarray, source, now: float) -> Inference:
        h, w = frame.shape[:2]
        # HOG's 64x128 window cannot run on very small frames; skip cleanly.
        if h < 128 or w < 64:
            return Inference([], None)
        rects, weights = self._hog.detectMultiScale(
            frame,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.05,
            groupThreshold=2,
        )
        found: list[Detection] = []
        if weights is not None and len(weights):
            for rect, weight in zip(rects, np.asarray(weights).reshape(-1)):
                w = float(weight)
                if w < self.score_min:
                    continue
                x, y, bw, bh = [int(v) for v in rect]
                found.append(Detection(float(x), float(y), float(x + bw), float(y + bh),
                                       score=w, label="person"))
        found.sort(key=lambda d: d.score, reverse=True)
        return Inference(found[: self.max_detections], None)

    def status(self) -> dict:
        data = super().status()
        data.update({"note": "HOG score is an SVM margin, not a probability",
                     "score_min": self.score_min})
        return data


class SyntheticBackend(BaseBackend):
    name = "synthetic"
    detail = "synthetic scene ground truth (testing only)"

    def __init__(self, source):
        if source.kind != "test":
            raise BackendUnavailable("synthetic detector requires the test source")
        self.source = source

    def infer(self, frame: np.ndarray, source, now: float) -> Inference:
        dets = source.ground_truth() if source is not None else None
        if not dets:
            return Inference([], None)
        h, w = frame.shape[:2]
        return Inference([d.clipped(w, h) for d in dets], None)


def ultralytics_installed() -> bool:
    return (importlib.util.find_spec("ultralytics") is not None
            and importlib.util.find_spec("torch") is not None)


def build_backend(name: str, cfg, source, source_kind: str) -> tuple[BaseBackend, str]:
    """Build detector.  Returns (backend, reason_for_fallback or '')."""
    name = (name or "auto").lower()
    if name == "auto":
        if source_kind == "test":
            name = "synthetic"
        elif ultralytics_installed():
            name = "yolo"
        else:
            name = "hog"
            return HogBackend(cfg.hog_score_min, cfg.max_detections), \
                "ultralytics/torch not installed; using HOG fallback"

    if name == "yolo":
        return YoloBackend(cfg.model_path, cfg.conf, cfg.iou, cfg.yolo_imgsz,
                           cfg.tracker), ""
    if name == "hog":
        return HogBackend(cfg.hog_score_min, cfg.max_detections), ""
    if name == "synthetic":
        return SyntheticBackend(source), ""
    raise BackendUnavailable(f"unknown detector backend: {name}")
