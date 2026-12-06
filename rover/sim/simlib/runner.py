"""Scenario runner: spawn the approved policy, drive the closed loop, record."""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

import psutil
import requests

from .servers import Runtime, port_free, start_servers, stop_servers

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HERE)
POLICY_SERVER = os.path.join(REPO, "follow_demo", "server.py")
GAINS_PATH = os.path.join(REPO, "follow_demo", "gains.json")
LOG_DIR = os.path.join(HERE, "logs")


def _read_gains() -> dict:
    try:
        with open(GAINS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"desired_ratio": 0.55, "deadband": 0.0338}


def _wait_policy(url: str, timeout: float = 15.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            r = requests.get(url + "/api/state", timeout=0.6)
            if r.status_code == 200:
                r.json()
                return True
        except Exception:
            pass
        time.sleep(0.15)
    return False


def _wait_port_free(port: int, timeout: float = 8.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if port_free(port):
            return True
        time.sleep(0.2)
    return port_free(port)


class PolicyProcess:
    def __init__(self, scenario_name: str, port: int = 8092,
                 app: str = "http://127.0.0.1:8095",
                 lidar: str = "http://127.0.0.1:8094",
                 rover: str = "http://127.0.0.1:8095"):
        self.port = port
        self.proc: subprocess.Popen | None = None
        self.log_path = os.path.join(LOG_DIR, f"{scenario_name}.log")
        self.log = None
        self.app, self.lidar_url, self.rover = app, lidar, rover
        self.peak_rss_mb = 0.0
        self.started = False
        self.error = None

    def start(self) -> bool:
        if not port_free(self.port):
            self.error = f"port {self.port} is already in use"
            return False
        if not os.path.exists(POLICY_SERVER):
            self.error = f"missing {POLICY_SERVER}"
            return False
        os.makedirs(LOG_DIR, exist_ok=True)
        self.log = open(self.log_path, "w", encoding="utf-8")
        cmd = [sys.executable, POLICY_SERVER,
               "--app", self.app, "--lidar", self.lidar_url,
               "--rover", self.rover, "--port", str(self.port)]
        try:
            self.proc = subprocess.Popen(
                cmd, cwd=os.path.dirname(POLICY_SERVER),
                stdout=self.log, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            return False
        self.started = True
        if not _wait_policy(f"http://127.0.0.1:{self.port}", 15.0):
            self.error = "policy did not answer /api/state in 15 s"
            return False
        return True

    def sample_memory(self) -> float:
        if self.proc is None or self.proc.poll() is not None:
            return self.peak_rss_mb
        try:
            mb = psutil.Process(self.proc.pid).memory_info().rss / (1024 * 1024)
            self.peak_rss_mb = max(self.peak_rss_mb, mb)
        except Exception:
            pass
        return self.peak_rss_mb

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        if self.log is not None:
            try:
                self.log.close()
            except Exception:
                pass


def _enroll_target(runtime: Runtime, camera_url: str,
                   timeout: float = 6.0) -> dict:
    """Operator-equivalent click on the scripted target (setup only)."""
    end = time.monotonic() + timeout
    last = {"ok": False, "error": "not attempted"}
    while time.monotonic() < end:
        with runtime.lock:
            prj = runtime.world.project(runtime.world.target())
        if prj is not None:
            cx, cy = prj["center_px"]
            try:
                r = requests.post(camera_url + "/api/enroll",
                                  json={"x": cx, "y": cy}, timeout=0.8)
                last = r.json()
                if last.get("ok"):
                    return last
            except Exception as exc:
                last = {"ok": False, "error": str(exc)}
        time.sleep(0.2)
    return last


def run_scenario(name: str, seed: int | None = None, no_policy: bool = False,
                 ports: dict | None = None, policy_port: int = 8092,
                 verbose: bool = True, dashboard_keepalive=None,
                 duration_override: float | None = None) -> dict:
    """Run one scenario end-to-end.  Returns a report entry."""
    ports = ports or {}
    gains = _read_gains()
    desired = float(gains.get("desired_ratio", 0.55))
    deadband = float(gains.get("deadband", 0.0338))
    runtime = Runtime(name, seed=seed, desired_ratio=desired, deadband=deadband)
    if duration_override is not None and duration_override > 0:
        runtime.scenario.duration = float(duration_override)
    servers = {}
    policy = None
    result: dict = {"ok": False, "scenario": name}
    policy_online_ticks = 0
    policy_alive_at_end = False
    enrollment = {"ok": False, "error": "no policy"}
    wall_start = time.monotonic()
    try:
        if verbose:
            print(f"[sim] starting servers: camera {ports.get('camera', 8095)}, "
                  f"lidar {ports.get('lidar', 8094)}, dashboard {ports.get('dashboard', 8093)}")
        servers = start_servers(runtime, ports)
        if not no_policy:
            cam_url = f"http://127.0.0.1:{ports.get('camera', 8095)}"
            lid_url = f"http://127.0.0.1:{ports.get('lidar', 8094)}"
            policy = PolicyProcess(name, port=policy_port,
                                   app=cam_url, lidar=lid_url, rover=cam_url)
            if verbose:
                print(f"[sim] spawning approved policy on :{policy_port} "
                      f"(app={cam_url}, lidar={lid_url})")
            if not policy.start():
                raise RuntimeError(f"policy failed to start: {policy.error}")
        runtime.start()
        if not no_policy:
            runtime.start_policy_poller(f"http://127.0.0.1:{policy_port}", hz=20.0)
            if verbose:
                print("[sim] enrolling target through the mock camera ...")
            enrollment = _enroll_target(
                runtime, f"http://127.0.0.1:{ports.get('camera', 8095)}")
            if verbose:
                print(f"[sim] enrollment: {enrollment}")
        if verbose:
            print(f"[sim] running {name} for {runtime.scenario.duration:.0f} s "
                  f"(world {runtime.world_hz:.0f} Hz, camera {runtime.camera_hz:.0f} Hz, "
                  f"lidar {runtime.lidar_hz:.0f} Hz)")
        end_t = runtime.scenario.duration + 1.0
        # generous: metrics are in sim time; a loaded desktop may run slower
        wall_deadline = time.monotonic() + runtime.scenario.duration * 8.0 + 120.0
        last_print = 0.0
        while time.monotonic() < wall_deadline:
            if dashboard_keepalive is not None:
                dashboard_keepalive()
            ctrl = runtime.get_control()
            if ctrl.get("online"):
                policy_online_ticks += 1
            if policy is not None:
                policy.sample_memory()
                if not policy.alive():
                    if verbose:
                        print(f"[sim] policy process exited early "
                              f"(returncode={policy.proc.returncode})")
                    break
            if runtime.world.t >= end_t:
                break
            if verbose and time.monotonic() - last_print >= 5.0:
                last_print = time.monotonic()
                print(f"[sim]   t={runtime.world.t:5.1f}s  "
                      f"d={runtime.metrics.distance_now or 0:4.2f}m  "
                      f"state={(runtime.get_control().get('state') or '--'):9s} "
                      f"L/R={runtime.get_control().get('l')}/{runtime.get_control().get('r')}")
            time.sleep(0.2)
        duration = runtime.world.t
        if dashboard_keepalive is not None:
            # keep the live state visible while the operator reads it
            while True:
                dashboard_keepalive()
                time.sleep(0.2)
    except KeyboardInterrupt:
        result["interrupted"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        if verbose:
            print(f"[sim] ERROR: {result['error']}")
    finally:
        if policy is not None:
            policy.sample_memory()
            policy_alive_at_end = policy.alive()
        runtime.stop()
        runtime.join(2.0)
        if policy is not None:
            policy.stop()
        stop_servers(servers)
        if policy is not None:
            _wait_port_free(policy_port, 8.0)

    wall_elapsed = time.monotonic() - wall_start
    duration = runtime.world.t
    controller_online = policy_online_ticks > 0 and not no_policy
    entry = runtime.metrics.final(duration, {
        "criteria": runtime.scenario.criteria,
        "controller_online": controller_online,
    })
    entry["ok"] = "error" not in result
    entry["title"] = runtime.scenario.title
    entry["seed"] = runtime.scenario.seed
    entry["enrollment"] = enrollment
    entry["controller"] = {
        "mode": "approved follow_demo/server.py" if not no_policy else "none",
        "policy_url": f"http://127.0.0.1:{policy_port}" if not no_policy else "",
        "online": controller_online,
        "online_ticks": policy_online_ticks,
        "poll_hz": runtime.get_control().get("poll_hz"),
        "latency_ms": runtime.get_control().get("latency_ms"),
        "process_alive_at_end": bool(policy_alive_at_end),
        "log": (policy.log_path if policy else None),
    }
    entry["wall_elapsed_s"] = round(wall_elapsed, 1)
    entry["sim_realtime_ratio"] = (round(duration / wall_elapsed, 2)
                                   if wall_elapsed > 0 else None)
    entry["memory"] = {
        "sim_peak_rss_mb": runtime.metrics.peak_rss_mb,
        "policy_peak_rss_mb": round(policy.peak_rss_mb, 1) if policy else None,
        "sim_limit_mb": 300,
        "under_limit": runtime.metrics.peak_rss_mb < 300,
    }
    entry["sensor_rates"] = {
        "camera_fps": entry["metrics"].get("camera_fps"),
        "lidar_hz": entry["metrics"].get("lidar_hz"),
        "lidar_seq": entry["metrics"].get("lidar_seq"),
        "status_latency_ms": entry["metrics"].get("status_latency_ms"),
    }
    entry["ports"] = {
        "camera": ports.get("camera", 8095),
        "lidar": ports.get("lidar", 8094),
        "dashboard": ports.get("dashboard", 8093),
        "policy": policy_port,
    }
    if result.get("error"):
        entry["sim_error"] = result["error"]
    entry["interrupted"] = bool(result.get("interrupted"))
    entry["replay"] = runtime.metrics.replay()
    return entry


def _env() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "policy_server": POLICY_SERVER,
        "gains_file": GAINS_PATH,
        "gains": _read_gains(),
    }


def write_outputs(entries: list[dict], report_path: str, replay_path: str) -> dict:
    report = {}
    replay = {}
    if os.path.exists(report_path):
        try:
            with open(report_path, encoding="utf-8") as f:
                report = json.load(f)
        except Exception:
            report = {}
    if os.path.exists(replay_path):
        try:
            with open(replay_path, encoding="utf-8") as f:
                replay = json.load(f)
        except Exception:
            replay = {}
    env = _env()
    scenarios = report.get("scenarios", {})
    runs = replay.get("runs", {})
    for e in entries:
        name = e["scenario"]
        rep = e["replay"]
        e_clean = {k: v for k, v in e.items() if k != "replay"}
        scenarios[name] = e_clean
        runs[name] = rep
    peaks = [s.get("memory", {}).get("sim_peak_rss_mb") or 0 for s in scenarios.values()]
    pp = [s.get("memory", {}).get("policy_peak_rss_mb") or 0 for s in scenarios.values()]
    passed = [k for k, v in scenarios.items() if v.get("overall_pass")]
    failed = [k for k, v in scenarios.items() if not v.get("overall_pass")]
    report = {
        "ok": True,
        "version": "1.0",
        "env": env,
        "memory": {
            "sim_peak_rss_mb": round(max(peaks) if peaks else 0.0, 1),
            "policy_peak_rss_mb": round(max(pp) if pp else 0.0, 1),
            "sim_limit_mb": 300,
            "under_limit": (max(peaks) if peaks else 0.0) < 300,
        },
        "summary": {"scenarios_ran": sorted(scenarios),
                    "passed": sorted(passed), "failed": sorted(failed)},
        "scenarios": scenarios,
    }
    replay = {"ok": True, "env": env, "runs": runs}
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(replay_path, "w", encoding="utf-8") as f:
        json.dump(replay, f, indent=1)
    return report
