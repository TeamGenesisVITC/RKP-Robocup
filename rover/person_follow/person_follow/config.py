"""Runtime configuration for the person follower prototype."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .options import (DEFAULT_OSNET_MODEL, DEFAULT_TRACKER, OSNET_MODELS,
                      TRACKER_CHOICES)


@dataclass
class Config:
    # --- web server -----------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8099
    jpeg_quality: int = 80

    # --- frame source ---------------------------------------------------
    source_kind: str = "http"  # http | webcam | video | test | realsense
    source_url: str = "http://172.20.10.1:8080/video"
    webcam_index: int = 0
    video_path: str = ""
    video_loop: bool = True
    test_cycle_s: float = 24.0

    # --- RealSense (D435 and compatible colour+depth cameras) -----------
    realsense_width: int = 640
    realsense_height: int = 480
    realsense_fps: int = 30
    realsense_depth: bool = True       # request an aligned depth stream
    realsense_serial: str = ""         # empty = first enumerated device

    # --- processing budget ---------------------------------------------
    proc_width: int = 640
    max_proc_fps: float = 15.0
    source_stale_s: float = 1.0

    # --- detector -------------------------------------------------------
    detector: str = "auto"  # auto | yolo | hog | synthetic
    model_path: str = "yolo11n.pt"
    conf: float = 0.35
    iou: float = 0.5
    yolo_imgsz: int = 640
    hog_score_min: float = 0.30
    max_detections: int = 20

    # --- tracker --------------------------------------------------------
    # Native Ultralytics tracker when the YOLO backend is active.  Parameters
    # live in person_follow/tracker_configs/<name>.yaml.
    tracker: str = DEFAULT_TRACKER  # botsort | bytetrack | tracktrack
    track_iou: float = 0.30
    track_max_age_s: float = 1.5
    track_min_hits: int = 2

    # --- re-identification ---------------------------------------------
    similarity_threshold: float = 0.55
    appearance_floor: float = 0.35
    switch_guard_frames: int = 10
    target_lost_grace_s: float = 0.35
    click_max_dist_px: float = 60.0
    reid_min_box_height: int = 48
    osnet_interval_s: float = 0.5
    face_interval_s: float = 1.0

    # --- optional embedders (off to avoid surprise model downloads) -----
    use_osnet: bool = False
    # OSNet-AIN x1.0 (MSMT17) is the SOTA option; if its checkpoint is absent
    # reid.py falls back to osnet_x0_25 rather than failing.
    osnet_model: str = DEFAULT_OSNET_MODEL
    use_face: bool = False

    def copy(self, **changes) -> "Config":
        return replace(self, **changes)

    def validate(self) -> None:
        if self.port < 1 or self.port > 65535:
            raise ValueError("port must be 1..65535")
        if self.proc_width < 160 or self.proc_width > 1920:
            raise ValueError("proc_width must be 160..1920")
        if self.max_proc_fps <= 0:
            raise ValueError("max_proc_fps must be > 0")
        if self.source_kind not in ("http", "webcam", "video", "test", "realsense"):
            raise ValueError(f"unknown source kind: {self.source_kind}")
        if not 160 <= self.realsense_width <= 1920:
            raise ValueError("realsense_width must be 160..1920")
        if not 120 <= self.realsense_height <= 1080:
            raise ValueError("realsense_height must be 120..1080")
        if not 1 <= self.realsense_fps <= 90:
            raise ValueError("realsense_fps must be 1..90")
        if self.detector not in ("auto", "yolo", "hog", "synthetic"):
            raise ValueError(f"unknown detector: {self.detector}")
        if self.tracker not in TRACKER_CHOICES:
            raise ValueError(
                f"unknown tracker: {self.tracker} "
                f"(choose from {', '.join(TRACKER_CHOICES)})")
        if self.osnet_model not in OSNET_MODELS:
            raise ValueError(
                f"unknown osnet_model: {self.osnet_model} "
                f"(choose from {', '.join(OSNET_MODELS)})")
        if not 0.0 < self.similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0, 1]")
