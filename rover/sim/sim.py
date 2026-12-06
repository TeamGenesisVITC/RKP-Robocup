#!/usr/bin/env python3
"""Sensor-level scenario simulator for the RKP person follower.

Examples
--------
py sim.py --scenario maintain_distance
py sim.py --scenario camera_occlusion --dashboard
py sim.py --all
py sim.py --dashboard                  # ground-truth only, no controller

Ports (mock sensors/controller):
  camera 8095  lidar 8094  dashboard 8093  policy instance 8092
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from simlib.runner import run_scenario, write_outputs  # noqa: E402

ORDER = ["maintain_distance", "crowd_crossing", "camera_occlusion",
         "obstacle_stop", "lost_reacquire"]


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Sensor-level D435 + L2 simulator closing the loop "
                    "through the approved follow_demo policy.")
    ap.add_argument("--scenario", choices=ORDER, help="scenario to run")
    ap.add_argument("--all", action="store_true", help="run every scenario")
    ap.add_argument("--dashboard", action="store_true",
                    help="keep the dashboard on :8093 alive after the run "
                         "(alone: ground-truth only, no controller)")
    ap.add_argument("--no-policy", action="store_true",
                    help="do not spawn follow_demo/server.py; ground truth only")
    ap.add_argument("--seed", type=int, default=None,
                    help="override the scenario seed")
    ap.add_argument("--duration", type=float, default=None,
                    help="override scenario duration (seconds, debugging)")
    ap.add_argument("--camera-port", type=int, default=None,
                    help="mock camera port (default 8095, auto +1..+9 if busy)")
    ap.add_argument("--lidar-port", type=int, default=None,
                    help="mock LiDAR port (default 8094, auto +1..+9 if busy)")
    ap.add_argument("--dashboard-port", type=int, default=None,
                    help="sim dashboard port (default 8093)")
    ap.add_argument("--policy-port", type=int, default=8092)
    ap.add_argument("--report", default=os.path.join(HERE, "sim_report.json"))
    ap.add_argument("--replay", default=os.path.join(HERE, "sim_replay.json"))
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def _fmt(v, d=2):
    return "--" if v is None else f"{v:.{d}f}"


PROTECTED_PORTS = {8092, 8097, 8098, 8099}


def _pick_port(preferred: int, label: str, used: set[int]) -> int:
    from simlib.servers import port_free
    for p in range(preferred, preferred + 10):
        if p in used or p in PROTECTED_PORTS:
            continue
        if port_free(p):
            used.add(p)
            if p != preferred:
                print(f"[sim] {label} port {preferred} busy -> using {p}")
            return p
    raise SystemExit(f"no free {label} port near {preferred}")


def _print_entry(e: dict) -> None:
    m = e.get("metrics", {})
    passed = e.get("overall_pass")
    flag = "PASS" if passed else "FAIL"
    print(f"\n=== {e['scenario']}  [{flag}] === {e.get('title', '')}")
    print(f"  duration {m.get('duration_s')} s   controller "
          f"{'online' if e.get('controller', {}).get('online') else 'OFFLINE'}")
    print(f"  in-band {_fmt((m.get('in_band_frac') or 0) * 100, 0)} %  "
          f"strict {_fmt((m.get('strict_band_frac') or 0) * 100, 0)} %  "
          f"MAE {_fmt(m.get('mean_abs_error'), 2)} m  "
          f"dist {_fmt(m.get('min_distance'))}..{_fmt(m.get('max_distance'))} m")
    print(f"  collisions {m.get('collisions')}  swaps {m.get('swaps')}  "
          f"ID losses {m.get('id_losses')}  reacq {m.get('reacquire_events')} "
          f"(last TTR {_fmt(m.get('ttr_last'))} s)")
    print(f"  cmd flips {m.get('command_flips')}  lidar front min "
          f"{_fmt(m.get('lidar_front_min'))} m  path "
          f"{_fmt(m.get('path_length'), 1)} m  camera "
          f"{_fmt(m.get('camera_fps'), 1)} fps  lidar "
          f"{_fmt(m.get('lidar_hz'), 1)} Hz")
    print(f"  checks: {e.get('pass')}")
    mem = e.get("memory", {})
    print(f"  RSS sim {mem.get('sim_peak_rss_mb')} MB  policy "
          f"{mem.get('policy_peak_rss_mb')} MB")


def main(argv=None) -> int:
    a = _parse_args(argv)
    if not a.all and not a.scenario:
        if a.dashboard:
            a.scenario = "maintain_distance"
            a.no_policy = True
        else:
            print("choose --scenario or --all (or use --dashboard)", file=sys.stderr)
            return 2
    names = ORDER if a.all else [a.scenario]
    used: set[int] = set()
    ports = {
        "camera": _pick_port(a.camera_port or 8095, "camera", used),
        "lidar": _pick_port(a.lidar_port or 8094, "lidar", used),
        "dashboard": _pick_port(a.dashboard_port or 8093, "dashboard", used),
    }
    print("RKP sensor sim - camera :%d  lidar :%d  dashboard :%d  policy :%d"
          % (ports["camera"], ports["lidar"], ports["dashboard"], a.policy_port))
    print("  dashboard: http://127.0.0.1:%d/" % ports["dashboard"])
    print("  (running services on 8097/8098/8099 are not touched)")

    keepalive = None
    if a.dashboard:
        def keepalive():
            return None

    entries = []
    for i, name in enumerate(names):
        if not a.quiet:
            print(f"\n[{i + 1}/{len(names)}] {name}")
        entry = run_scenario(
            name, seed=a.seed, no_policy=a.no_policy, ports=ports,
            policy_port=a.policy_port, verbose=not a.quiet,
            dashboard_keepalive=keepalive, duration_override=a.duration)
        entries.append(entry)
        _print_entry(entry)
        # persist after every scenario so a Ctrl+C never loses earlier runs
        write_outputs(entries, a.report, a.replay)
        if entry.get("interrupted"):
            break
        if not entry.get("ok") and entry.get("sim_error"):
            print(f"  sim error: {entry['sim_error']}")

    report = write_outputs(entries, a.report, a.replay)
    print(f"\nwrote {a.report}")
    print(f"wrote {a.replay}")
    print(f"summary: {report.get('summary')}")
    print(f"memory: sim peak {report.get('memory', {}).get('sim_peak_rss_mb')} MB "
          f"(limit 300)  policy peak "
          f"{report.get('memory', {}).get('policy_peak_rss_mb')} MB")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
        raise SystemExit(130)

