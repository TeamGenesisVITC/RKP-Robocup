#!/usr/bin/env python3
r"""Whole-stack RAM budget check (< 4 GB).

Matches the running services by command line, sums their RSS, and fails if the
perception stack exceeds the budget. Run after starting the tracker, the L2
bridge and the fusion dashboard:

    python tools\stack_budget.py

Exit code 0 = under budget, 1 = over budget / nothing found.
"""
from __future__ import annotations

import sys

import psutil

LIMIT_GB = 4.0
SERVICES = {
    "tracker": ("run.py", "person_follow"),
    "lidar_bridge": ("lidar_live.py", "L2_live_viewer"),
    "policy_demo": ("server.py", "follow_demo"),
    "fusion": ("fusion", "server.py"),
}


def classify(p) -> str | None:
    try:
        cwd = (p.cwd() or "").lower()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        cwd = ""
    cmd = " ".join(p.info["cmdline"] or []).lower()
    if "person_follow" in cwd or ("run.py" in cmd and "person_follow" not in cmd):
        return "tracker"
    if "l2_live_viewer" in cwd or "lidar_live.py" in cmd:
        return "lidar_bridge"
    if "follow_demo" in cwd:
        return "policy_demo"
    if "\\fusion" in cwd or "/fusion" in cwd:
        return "fusion"
    if "server.py" in cmd:
        if "--port 8097" in cmd:
            return "policy_demo"
        if "--port 8096" in cmd:
            return "fusion"
    return None


def main() -> int:
    rows = []
    seen = set()
    for p in psutil.process_iter(["pid", "name", "memory_info", "cmdline"]):
        try:
            name = (p.info["name"] or "").lower()
            if "python" not in name:
                continue
            cmd = " ".join(p.info["cmdline"] or [])
            svc = classify(p)
            if not svc:
                continue
            rss = p.info["memory_info"].rss / (1024 ** 3)
            rows.append((svc, p.info["pid"], rss, cmd[:100]))
            seen.add(svc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    total = sum(r[2] for r in rows)
    print(f"{'service':14s} {'pid':>7s} {'RSS GB':>8s}  command")
    for svc, pid, rss, cmd in sorted(rows):
        print(f"{svc:14s} {pid:7d} {rss:8.3f}  {cmd}")
    print("-" * 70)
    print(f"{'TOTAL':14s} {'':>7s} {total:8.3f}  budget {LIMIT_GB:.1f} GB")
    for svc in SERVICES:
        if svc not in seen:
            print(f"warning: {svc} is not running")
    if total > LIMIT_GB:
        print("FAIL: over budget")
        return 1
    if total == 0:
        print("FAIL: no services found")
        return 1
    print("PASS: under budget")
    return 0


if __name__ == "__main__":
    sys.exit(main())
