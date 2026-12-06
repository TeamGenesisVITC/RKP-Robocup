#!/usr/bin/env python3
"""Start the person follower web UI (default http://localhost:8099/)."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import webbrowser

from person_follow.app import PersonFollowApp
from person_follow.config import Config
from person_follow.options import OSNET_MODELS, TRACKER_CHOICES


def build_parser() -> argparse.ArgumentParser:
    d = Config()
    p = argparse.ArgumentParser(
        description="Person detection / tracking / re-ID prototype (no rover control).")
    p.add_argument("--source", choices=["http", "webcam", "video", "test", "realsense"],
                   default=d.source_kind,
                   help="frame source kind (default: http phone camera)")
    p.add_argument("--url", default=d.source_url,
                   help=f"MJPEG/JPEG URL (default: {d.source_url})")
    p.add_argument("--camera-index", type=int, default=d.webcam_index,
                   help="webcam index for --source webcam")
    p.add_argument("--video", default=d.video_path,
                   help="video file for --source video")
    p.add_argument("--no-loop", action="store_true",
                   help="do not loop video files")
    p.add_argument("--test-cycle", type=float, default=d.test_cycle_s,
                   help="synthetic scene cycle in seconds (default: 24)")
    p.add_argument("--rs-width", type=int, default=d.realsense_width,
                   help="RealSense colour width (default: 640)")
    p.add_argument("--rs-height", type=int, default=d.realsense_height,
                   help="RealSense colour height (default: 480)")
    p.add_argument("--rs-fps", type=int, default=d.realsense_fps,
                   help="RealSense stream FPS (default: 30)")
    p.add_argument("--no-depth", action="store_true",
                   help="disable the RealSense aligned depth stream")
    p.add_argument("--rs-serial", default=d.realsense_serial,
                   help="RealSense serial number (default: first device)")
    p.add_argument("--detector", choices=["auto", "yolo", "hog", "synthetic"],
                   default=d.detector,
                   help="auto = YOLO11n if installed, else HOG")
    p.add_argument("--model", default=d.model_path,
                   help="Ultralytics weights (default: yolo11n.pt)")
    p.add_argument("--width", type=int, default=d.proc_width,
                   help="processing width in pixels (default: 640)")
    p.add_argument("--fps", type=float, default=d.max_proc_fps,
                   help="max processing FPS (default: 15)")
    p.add_argument("--conf", type=float, default=d.conf,
                   help="YOLO confidence threshold (default: 0.35)")
    p.add_argument("--tracker", choices=list(TRACKER_CHOICES), default=d.tracker,
                   help="native tracker when YOLO is active (default: botsort)")
    p.add_argument("--threshold", type=float, default=d.similarity_threshold,
                   help="re-ID similarity threshold (default: 0.55)")
    p.add_argument("--osnet", action="store_true",
                   help="enable OSNet embedding (needs torchreid + torch)")
    p.add_argument("--osnet-model", choices=list(OSNET_MODELS), default=d.osnet_model,
                   help="torchreid model (default: osnet_ain_x1_0, falls back to x0.25)")
    p.add_argument("--face", action="store_true",
                   help="enable InsightFace embedding (needs insightface + onnxruntime)")
    p.add_argument("--host", default=d.host, help="bind address (default: 0.0.0.0)")
    p.add_argument("--port", type=int, default=d.port, help="HTTP port (default: 8099)")
    p.add_argument("--open", action="store_true", help="open the UI in a browser")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = Config(
        host=args.host,
        port=args.port,
        source_kind=args.source,
        source_url=args.url,
        webcam_index=args.camera_index,
        video_path=args.video,
        video_loop=not args.no_loop,
        test_cycle_s=args.test_cycle,
        realsense_width=args.rs_width,
        realsense_height=args.rs_height,
        realsense_fps=args.rs_fps,
        realsense_depth=not args.no_depth,
        realsense_serial=args.rs_serial,
        proc_width=args.width,
        max_proc_fps=args.fps,
        detector=args.detector,
        model_path=args.model,
        conf=args.conf,
        tracker=args.tracker,
        similarity_threshold=args.threshold,
        use_osnet=args.osnet,
        osnet_model=args.osnet_model,
        use_face=args.face,
    )
    try:
        cfg.validate()
    except ValueError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    app = PersonFollowApp(cfg)
    try:
        app.start()
    except OSError as exc:
        print(f"could not start server on {cfg.host}:{cfg.port}: {exc}", file=sys.stderr)
        print("Is port 8099 already in use? (The L2 viewer uses 8098.)", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"failed to start: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print("")
    print(f"  Person Follower UI : {app.url}")
    print(f"  Status JSON        : {app.url}api/status")
    print(f"  Source             : {args.source}")
    print("  Click a person to lock; Esc / Clear target to unlock. Ctrl+C stops.")
    print("")
    if args.open:
        threading.Timer(0.8, lambda: webbrowser.open(app.url)).start()

    try:
        app.wait()
    except KeyboardInterrupt:
        print("\nstopping...")
    finally:
        app.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
