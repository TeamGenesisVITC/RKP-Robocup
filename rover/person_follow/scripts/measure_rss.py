#!/usr/bin/env python3
"""Start a throw-away instance, exercise it, and measure RSS with psutil.

The script only uses the port you give it (default 8094) and refuses to start
if that port is already listening.  It never probes the RealSense device; the
default source is the synthetic scene.

Examples:
    python scripts/measure_rss.py --tracker botsort --extra --detector yolo
    python scripts/measure_rss.py --osnet --enroll --extra --detector yolo
    python scripts/measure_rss.py --osnet --osnet-model osnet_x0_25 --enroll

Output is one JSON object per line plus a final summary, suitable for pasting
into a report.
"""

from __future__ import annotations

import argparse
import json
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import psutil
import requests

ROOT = Path(__file__).resolve().parents[1]


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((host, port)) != 0


def tree_rss_mb(pid: int) -> float:
    """Summed RSS of a process and its children (MB)."""
    try:
        proc = psutil.Process(pid)
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return total / 1e6
    except psutil.Error:
        return 0.0


def get_json(base: str, path: str, timeout: float = 2.0):
    return requests.get(base + path, timeout=timeout).json()


def post_json(base: str, path: str, payload: dict, timeout: float = 4.0):
    return requests.post(base + path, json=payload, timeout=timeout).json()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8094)
    parser.add_argument("--source", choices=["test", "video", "webcam", "http"],
                        default="test")
    parser.add_argument("--video", default="", help="clip for --source video")
    parser.add_argument("--duration", type=float, default=20.0,
                        help="seconds to sample after the first frames")
    parser.add_argument("--tracker", choices=["botsort", "bytetrack", "tracktrack"],
                        default="botsort")
    parser.add_argument("--osnet", action="store_true")
    parser.add_argument("--osnet-model", default="osnet_ain_x1_0")
    parser.add_argument("--enroll", action="store_true",
                        help="click/lock a person so OSNet runs")
    parser.add_argument("--enroll-label", default="person:A",
                        help="label to enroll; empty string = any fresh person")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                        help="extra run.py args, e.g. --extra --detector yolo")
    args = parser.parse_args(argv)

    if not port_is_free(args.port):
        print(json.dumps({"ok": False, "error": f"port {args.port} already in use"}))
        return 2

    cmd = [sys.executable, "-u", str(ROOT / "run.py"),
           "--source", args.source, "--host", "127.0.0.1", "--port", str(args.port),
           "--tracker", args.tracker]
    if args.source == "video":
        cmd += ["--video", args.video]
    if args.osnet:
        cmd += ["--osnet", "--osnet-model", args.osnet_model]
    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]
    cmd += extra

    print(json.dumps({"event": "launch", "cmd": cmd, "rss_baseline_mb":
                      round(tree_rss_mb(psutil.Process().pid), 1)}))
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            creationflags=(getattr(subprocess,
                                                    "CREATE_NEW_PROCESS_GROUP", 0)))
    base = f"http://127.0.0.1:{args.port}/"
    peak = 0.0
    samples = 0
    status = None
    enrolled = False
    started = time.monotonic()
    try:
        deadline = started + 45.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"app exited early with code {proc.returncode}")
            try:
                status = get_json(base, "api/status")
                if status.get("pipeline", {}).get("frames_processed", 0) >= 5:
                    break
            except Exception:
                pass
            time.sleep(0.25)

        if args.enroll:
            for _ in range(20):
                try:
                    dets = get_json(base, "api/status")["detections"]
                except Exception:
                    dets = []
                target = next((d for d in dets
                               if d.get("fresh") and d.get("confirmed")
                               and (not args.enroll_label
                                    or d.get("label") == args.enroll_label)), None)
                if target is not None:
                    b = target["bbox"]
                    res = post_json(base, "api/enroll", {
                        "x": (b[0] + b[2]) * 0.5,
                        "y": b[1] + (b[3] - b[1]) * 0.4})
                    enrolled = bool(res.get("ok"))
                    print(json.dumps({"event": "enroll", "result": res}))
                    break
                time.sleep(0.5)

        sample_until = time.monotonic() + args.duration
        while time.monotonic() < sample_until:
            if proc.poll() is not None:
                raise RuntimeError(f"app exited with code {proc.returncode}")
            peak = max(peak, tree_rss_mb(proc.pid))
            samples += 1
            time.sleep(0.25)

        try:
            status = get_json(base, "api/status")
        except Exception:
            status = status or {}
        summary = {
            "event": "summary",
            "port": args.port,
            "source": args.source,
            "tracker_flag": args.tracker,
            "osnet": args.osnet,
            "osnet_model_flag": args.osnet_model if args.osnet else None,
            "extra": extra,
            "enrolled": enrolled,
            "samples": samples,
            "elapsed_s": round(time.monotonic() - started, 1),
            "peak_rss_mb": round(peak, 1),
            "final_rss_mb": round(tree_rss_mb(proc.pid), 1),
            "reported_tracker": status.get("pipeline", {}).get("tracker"),
            "detector": status.get("pipeline", {}).get("detector", {}).get("backend"),
            "modalities": status.get("appearance", {}).get("modalities"),
            "notes": status.get("appearance", {}).get("notes"),
            "fps": status.get("pipeline", {}).get("fps"),
            "frames": status.get("pipeline", {}).get("frames_processed"),
        }
        print(json.dumps(summary))
    finally:
        if proc.poll() is None:
            try:
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        out = ""
        if proc.stdout is not None:
            try:
                out = proc.stdout.read()
            except Exception:
                out = ""
        tail = [line for line in out.splitlines() if line.strip()][-12:]
        print(json.dumps({"event": "app_log_tail", "lines": tail}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
