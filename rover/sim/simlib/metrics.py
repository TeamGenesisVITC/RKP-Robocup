"""Closed-loop metrics, pass/fail evaluation and replay capture."""

from __future__ import annotations

import math
import os
import time

import psutil
import requests

from .geometry import FOCAL, PERSON_H, clamp

SETPOINT_DIST = FOCAL * PERSON_H / (0.55 * 480.0)   # ~2.97 m at ratio 0.55
IN_BAND_TOL = 0.15                                   # +/-15 % of desired ratio


class MetricsRecorder:
    def __init__(self, world, camera, lidar, get_control, desired_ratio: float,
                 deadband: float, scenario_name: str, target_pid: int):
        self.world = world
        self.camera = camera
        self.lidar = lidar
        self.get_control = get_control
        self.desired = float(desired_ratio)
        self.deadband = float(deadband)
        self.scenario_name = scenario_name
        self.target_pid = int(target_pid)
        self.setpoint = FOCAL * PERSON_H / (self.desired * 480.0)
        self.t0 = time.monotonic()
        self.n = 0
        self.enrolled = 0
        self.in_band = 0
        self.strict_band = 0
        self.dist_sum = 0.0
        self.err_sum = 0.0
        self.abs_err_sum = 0.0
        self.dist_min = 99.0
        self.dist_max = 0.0
        self.collisions = 0
        self.swaps = 0
        self.id_losses = 0
        self.reacquire_events = 0
        self.ttr_list: list[float] = []
        self.command_flips = 0
        self.lidar_front_min = None
        self.forward_cap_violations = 0
        self.prev_sign = 0
        self.prev_state = "none"
        self.prev_wrong = False
        self.episode = None
        self.episodes: list[dict] = []
        self.track_ids: set[int] = set()
        self.distance_now = None
        self.error_now = None
        self.final_state = "none"
        self.final_acquired = False
        self.samples: list[dict] = []
        self.lidar_frames: list[dict] = []
        self.trail_rover: list[list[float]] = []
        self.trail_target: list[list[float]] = []
        self.status_latency: list[float] = []
        self.proc = psutil.Process(os.getpid())
        self.rss_mb = 0.0
        self.peak_rss_mb = 0.0
        self.camera_cached_status = None

    # -- one 20 Hz tick ---------------------------------------------------
    def tick(self, t: float) -> None:
        view = self.camera.metrics_view()
        state = view["state"]
        self.final_state = state
        self.final_acquired = (state == "acquired")
        ctrl = self.get_control() or {}
        tg = self.world.target()
        rng = math.hypot(tg.x - self.world.rover.x, tg.y - self.world.rover.y)
        ratio = view["ratio"]
        gt_visible = self.world.camera_visible(tg, t)

        self.distance_now = rng
        self.error_now = rng - self.setpoint

        if state != "none":
            self.enrolled += 1
            self.dist_sum += rng
            self.err_sum += rng - self.setpoint
            self.abs_err_sum += abs(rng - self.setpoint)
            self.dist_min = min(self.dist_min, rng)
            self.dist_max = max(self.dist_max, rng)
            if ratio is not None and state == "acquired":
                if abs(ratio / self.desired - 1.0) <= IN_BAND_TOL:
                    self.in_band += 1
                if abs(math.log(max(ratio, 1e-6) / self.desired)) <= self.deadband:
                    self.strict_band += 1
            if state == "acquired":
                self.track_ids.add(int(view["track_id"]))
                wrong = (view["pid"] is not None
                         and int(view["pid"]) != self.target_pid)
                if wrong and not self.prev_wrong:
                    self.swaps += 1
                self.prev_wrong = wrong
            else:
                self.prev_wrong = False

        # loss / reacquire episodes
        if self.prev_state == "acquired" and state == "lost":
            self.id_losses += 1
            self.episode = {"lost_at": round(t, 2),
                            "gt_visible_at": round(t, 2) if gt_visible else None,
                            "reacquired_at": None, "ttr_s": None}
            self.episodes.append(self.episode)
        if self.episode is not None:
            if self.episode["gt_visible_at"] is None and gt_visible:
                self.episode["gt_visible_at"] = round(t, 2)
            if state == "acquired":
                base = self.episode["gt_visible_at"] or self.episode["lost_at"]
                ttr = max(0.0, t - base)
                self.episode["reacquired_at"] = round(t, 2)
                self.episode["ttr_s"] = round(ttr, 2)
                self.ttr_list.append(ttr)
                self.reacquire_events += 1
                self.episode = None
        self.prev_state = state

        # commands
        l = float(ctrl.get("l") or 0)
        r = float(ctrl.get("r") or 0)
        v = (l + r) * 0.5
        sign = 1 if v > 8 else (-1 if v < -8 else 0)
        if sign != 0 and self.prev_sign != 0 and sign != self.prev_sign:
            self.command_flips += 1
        if sign != 0:
            self.prev_sign = sign

        front = self.lidar.front()
        if front is not None:
            self.lidar_front_min = (front if self.lidar_front_min is None
                                    else min(self.lidar_front_min, front))
            if front < 0.50 and v > 10:
                self.forward_cap_violations += 1

        self.collisions = self.world.collisions
        self.rss_mb = self.proc.memory_info().rss / (1024 * 1024)
        self.peak_rss_mb = max(self.peak_rss_mb, self.rss_mb)

        # replay (downsample to 4 Hz lines, lidar to 2 Hz)
        if self.n % 5 == 0:
            self.samples.append({
                "t": round(t, 2),
                "x": round(self.world.rover.x, 3),
                "y": round(self.world.rover.y, 3),
                "theta": round(self.world.rover.theta, 3),
                "tx": round(tg.x, 3), "ty": round(tg.y, 3),
                "cmd_l": int(l), "cmd_r": int(r),
                "state": state, "target_state": self.prev_state,
                "ratio": round(ratio, 4) if ratio is not None else None,
                "dist": round(rng, 3),
                "front": round(front, 3) if front is not None else None,
                "gt_visible": bool(gt_visible),
                "track_id": view["track_id"],
            })
        if self.n % 3 == 0:
            self.trail_rover.append([round(self.world.rover.x, 3),
                                     round(self.world.rover.y, 3)])
            self.trail_target.append([round(tg.x, 3), round(tg.y, 3)])
            if len(self.trail_rover) > 900:
                del self.trail_rover[:-900]
                del self.trail_target[:-900]
        if self.n % 10 == 0:
            self.lidar_frames.append({"t": round(t, 2),
                                      "ranges": list(self.lidar.scan()["ranges"])})
        if self.n % 10 == 5:
            try:
                a = time.perf_counter()
                r0 = requests.get("http://127.0.0.1:8095/api/status", timeout=0.4)
                if r0.status_code == 200:
                    self.status_latency.append((time.perf_counter() - a) * 1000.0)
            except Exception:
                pass
        try:
            self.camera_cached_status = self.camera.status(time.monotonic(), 30.0)
        except Exception:
            pass
        self.n += 1

    # -- live / final numbers --------------------------------------------
    def snapshot(self) -> dict:
        denom = max(1, self.enrolled)
        return {
            "distance_now": round(self.distance_now, 2) if self.distance_now else None,
            "error_now": round(self.error_now, 3) if self.error_now is not None else None,
            "in_band_frac": self.in_band / denom,
            "strict_band_frac": self.strict_band / denom,
            "min_distance": (round(self.dist_min, 2) if self.dist_min < 99 else None),
            "max_distance": (round(self.dist_max, 2) if self.dist_max > 0 else None),
            "mean_distance": round(self.dist_sum / denom, 2) if self.dist_sum else None,
            "mean_abs_error": round(self.abs_err_sum / denom, 3) if self.abs_err_sum else None,
            "collisions": int(self.collisions),
            "swaps": int(self.swaps),
            "id_losses": int(self.id_losses),
            "id_changes": max(0, len(self.track_ids) - 1),
            "reacquire_events": int(self.reacquire_events),
            "ttr_last": round(self.ttr_list[-1], 2) if self.ttr_list else None,
            "ttr_mean": round(sum(self.ttr_list) / len(self.ttr_list), 2) if self.ttr_list else None,
            "ttr_max": round(max(self.ttr_list), 2) if self.ttr_list else None,
            "ttr_list": [round(v, 2) for v in self.ttr_list],
            "episodes": self.episodes,
            "command_flips": int(self.command_flips),
            "lidar_front_min": (round(self.lidar_front_min, 2)
                                if self.lidar_front_min is not None else None),
            "forward_cap_violations": int(self.forward_cap_violations),
            "path_length": round(self.world.rover.path_len, 2),
            "n_samples": self.n,
            "enrolled_samples": self.enrolled,
            "final_state": self.final_state,
            "final_acquired": bool(self.final_acquired),
            "peak_rss_mb": round(self.peak_rss_mb, 1),
            "rss_mb": round(self.rss_mb, 1),
            "status_latency_ms": (round(sum(self.status_latency) / len(self.status_latency), 2)
                                  if self.status_latency else None),
        }

    def final(self, duration: float, extra: dict) -> dict:
        snap = self.snapshot()
        cam_status = self._cam_status()
        rates = {
            "camera_fps": (cam_status.get("pipeline", {}).get("fps") if cam_status else None),
            "camera_frames": (cam_status.get("source", {}).get("frames") if cam_status else None),
            "lidar_hz": round(self.lidar.rate_hz(), 1),
            "lidar_seq": self.lidar.seq,
            "status_latency_ms": snap["status_latency_ms"],
        }
        m = {**snap, **rates, "duration_s": round(duration, 2)}
        m.pop("episodes", None)
        out = {
            "ok": True,
            "scenario": self.scenario_name,
            "metrics": m,
            "episodes": snap["episodes"],
            "criteria": extra.get("criteria", {}),
        }
        out["pass"] = evaluate_pass(m, snap, extra.get("criteria", {}),
                                    extra.get("controller_online", True))
        out["overall_pass"] = bool(all(out["pass"].values())) if out["pass"] else False
        return out

    def _cam_status(self):
        return self.camera_cached_status

    def replay(self) -> dict:
        return {
            "scenario": self.scenario_name,
            "target_pid": self.target_pid,
            "desired_ratio": self.desired,
            "setpoint_m": round(self.setpoint, 3),
            "samples": self.samples,
            "lidar": self.lidar_frames,
            "episodes": self.episodes,
            "trails": {"rover": self.trail_rover, "target": self.trail_target},
        }


def evaluate_pass(m: dict, snap: dict, criteria: dict, controller_online: bool) -> dict:
    checks: dict[str, bool] = {}
    if "in_band_min" in criteria:
        checks["in_band"] = m["in_band_frac"] >= criteria["in_band_min"]
    if "collisions_max" in criteria:
        checks["no_collision"] = m["collisions"] <= criteria["collisions_max"]
    if "swaps_max" in criteria:
        checks["no_swap"] = m["swaps"] <= criteria["swaps_max"]
    if "ttr_max_s" in criteria:
        checks["ttr"] = (all(v <= criteria["ttr_max_s"] for v in snap["ttr_list"])
                         if snap["ttr_list"] else True)
    if criteria.get("reacquired"):
        checks["reacquired"] = snap["final_acquired"] and snap["reacquire_events"] > 0
    if "front_min_min" in criteria:
        checks["front_clearance"] = (m["lidar_front_min"] is not None
                                     and m["lidar_front_min"] >= criteria["front_min_min"])
    if "forward_violations_max" in criteria:
        checks["forward_cap"] = (m["forward_cap_violations"]
                                 <= criteria["forward_violations_max"])
    if not controller_online:
        checks["controller_online"] = False
    return checks
