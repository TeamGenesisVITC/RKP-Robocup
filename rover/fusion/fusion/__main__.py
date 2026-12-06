"""CLI: python -m fusion --app http://127.0.0.1:8099 --lidar http://127.0.0.1:8098 --port 8096"""

from __future__ import annotations

import argparse
import os
import sys

from . import __version__
from .engine import FusionConfig
from .extrinsics import Extrinsics  # noqa: F401  (documented default schema)
from .policy_import import load_gains, default_gains
from .server import APP_ROOT, FusionApp, create_server


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="fusion",
        description="D435 identity/metric + L2 360 anti-occlusion fusion core")
    ap.add_argument("--app", "--camera", dest="app",
                    default="http://127.0.0.1:8099",
                    help="camera tracker base URL (default 8099)")
    ap.add_argument("--lidar", default="http://127.0.0.1:8098",
                    help="LiDAR bridge base URL (default 8098)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--hz", type=float, default=12.5,
                    help="poll + control rate, clamped to 10-15 Hz")
    ap.add_argument("--hfov", type=float, default=69.4,
                    help="camera horizontal FOV in degrees (D435 colour ~69.4)")
    ap.add_argument("--desired-distance", type=float, default=1.5,
                    help="metric stand-off in metres (default 1.5)")
    ap.add_argument("--mode", choices=("metric", "ratio"), default="metric")
    ap.add_argument("--rover", default="",
                    help="optional rover base URL; /drive is sent at 10 Hz ONLY "
                         "while a fused track exists")
    ap.add_argument("--extrinsics", default=os.path.join(APP_ROOT, "extrinsics.json"))
    ap.add_argument("--gains", default="",
                    help="optional policy gains JSON (default: follow_demo/gains.json)")
    ap.add_argument("--bbox-k", type=float, default=1.1,
                    help="bbox-ratio distance fallback: distance ~= k / ratio")
    ap.add_argument("--assoc-gate-deg", type=float, default=25.0)
    ap.add_argument("--assoc-gate-m", type=float, default=1.2)
    ap.add_argument("--occlusion-timeout", type=float, default=3.0)
    ap.add_argument("--front-sector", type=float, default=30.0)
    ap.add_argument("--gap-deg", type=float, default=5.0)
    ap.add_argument("--jump-m", type=float, default=0.75,
                    help="radial jump that splits a cluster (default 0.75 m)")
    ap.add_argument("--cluster-max-span", type=float, default=20.0,
                    help="cut long walls into chunks of this angular width")
    ap.add_argument("--min-cluster-points", type=int, default=3)
    ap.add_argument("--tracker-port", type=int, default=0,
                    help="override the port used by the resource monitor")
    ap.add_argument("--bridge-port", type=int, default=0)
    ap.add_argument("--fusion-limit-mb", type=float, default=200.0)
    ap.add_argument("--stack-limit-mb", type=float, default=4096.0)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    hz = max(10.0, min(15.0, float(a.hz)))
    if abs(hz - a.hz) > 1e-9:
        print(f"note: --hz {a.hz:g} clamped to {hz:g} (allowed 10-15 Hz)")

    if a.gains:
        gains = load_gains(a.gains)
    else:
        gains = default_gains()

    cfg = FusionConfig(
        hfov_deg=float(a.hfov),
        bbox_k=float(a.bbox_k),
        assoc_gate_deg=float(a.assoc_gate_deg),
        assoc_gate_m=float(a.assoc_gate_m),
        occlusion_timeout_s=float(a.occlusion_timeout),
        front_sector_deg=float(a.front_sector),
        cluster_gap_deg=float(a.gap_deg),
        cluster_jump_m=float(a.jump_m),
        cluster_max_span_deg=float(a.cluster_max_span),
        min_cluster_points=max(1, int(a.min_cluster_points)),
    )

    try:
        app = FusionApp(
            a.app, a.lidar, hz=hz, hfov_deg=a.hfov, extrinsics_path=a.extrinsics,
            gains=gains, desired_distance_m=a.desired_distance, mode=a.mode,
            rover_url=a.rover, cfg=cfg,
            tracker_port=(a.tracker_port or None),
            bridge_port=(a.bridge_port or None),
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    app.resources.fusion_limit_mb = float(a.fusion_limit_mb)
    app.resources.stack_limit_mb = float(a.stack_limit_mb)

    srv = create_server(app, a.host, a.port)
    app.port = int(srv.server_address[1])
    app.start()

    print(f"RKP fusion core {__version__}")
    print(f"  dashboard : http://localhost:{app.port}/")
    print(f"  camera    : {app.camera_url}/api/status")
    print(f"  lidar     : {app.lidar_url}/api/scan")
    print(f"  policy    : follow_demo/policy.py (imported, unmodified)")
    print(f"  extrinsics: {app.extrinsics.path} (hot reload)")
    if app.rover.enabled:
        print(f"  rover     : {app.rover.url} (10 Hz, only while a fused track exists)")
    else:
        print("  rover     : disabled (no motor output; pass --rover to enable)")
    print("  simulator : runtime sources can be switched via the dashboard or "
          "POST /api/sources")
    try:
        srv.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nstopping...")
    finally:
        app.stop()
        try:
            srv.server_close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
