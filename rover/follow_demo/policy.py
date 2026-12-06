"""Maintain-distance policy.

A general feedback controller, not a pile of situation-specific if/else rules.
It works on two observable quantities from any person tracker:

    ratio = person bbox height / frame height     (a proxy for distance)
    ex    = (bbox centre x - frame centre) / half width  (-1 left .. +1 right)

The gains are *fitted* to the POV benchmark by `bench.py`, so the behaviour is
tuned against a pass criterion rather than hand-written per case.

Output is a differential-drive duty pair (same units as the ESP32 /drive):
    l = v + w, r = v - w
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


@dataclass
class Gains:
    # maintain this bbox-height ratio (bigger = closer)
    desired_ratio: float = 0.55
    # distance loop (PI + D on log ratio)
    kp: float = 2.4
    ki: float = 0.55
    kd: float = 0.16
    integral_limit: float = 2.5
    # bearing loop (P + D)
    kt: float = 1.8
    kt_d: float = 0.10
    # shaping
    deadband: float = 0.045          # log-ratio deadband -> stops when in band
    turn_deadband: float = 0.07      # normalised x deadband
    max_duty: float = 130.0
    turn_scale: float = 0.80         # max turn as a fraction of max_duty
    slow_when_turning: float = 0.45  # forward scaling at full bearing error
    smoothing: float = 0.35          # command low-pass (0..1, higher = snappier)
    # safety (only used when LiDAR clearance is supplied)
    stop_dist: float = 0.55
    slow_dist: float = 1.20
    slow_duty: float = 55.0
    # lost-target search (deterministic: spin toward the last seen bearing)
    search_delay: float = 0.40
    search_duty: float = 35.0
    search_timeout: float = 10.0


def command_of(l: float, r: float, dead: float = 8.0) -> str:
    if abs(l) < dead and abs(r) < dead:
        return "STOP"
    if l >= dead and r >= dead:
        return "FORWARD"
    if l <= -dead and r <= -dead:
        return "BACK"
    if l > r:
        return "RIGHT"
    if r > l:
        return "LEFT"
    return "STOP"


class FollowPolicy:
    def __init__(self, gains: Gains):
        self.g = gains
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_e = None
        self.prev_ex = None
        self.v = 0.0
        self.w = 0.0
        self.lost_t = 0.0
        self.ever_locked = False
        self.prev_ex_sign = 1.0

    def update(self, ratio: float, ex: float, dt: float, lost: bool = False,
               front: float | None = None) -> tuple[int, int, str, str, float]:
        """Return (left_duty, right_duty, command, state, log_error)."""
        g = self.g
        dt = max(dt, 1e-3)
        if lost or ratio <= 1e-5:
            self.lost_t += dt
            # Keep the velocity state from driving the search spin.
            self.v = self.w = 0.0
            self.integral = 0.0
            self.prev_e = None
            self.prev_ex = None
            if (self.ever_locked and self.lost_t >= g.search_delay
                    and self.lost_t <= g.search_timeout):
                # last_ex > 0 = target was to the right -> spin right
                d = 1.0 if self.prev_ex_sign >= 0 else -1.0
                s = g.search_duty
                return int(s * d), int(-s * d), "SEARCH", "SEARCH", 0.0
            return 0, 0, "STOP", "LOST", 0.0
        self.lost_t = 0.0
        self.ever_locked = True
        self.prev_ex_sign = 1.0 if ex >= 0 else -1.0

        e = math.log(max(ratio, 1e-5) / g.desired_ratio)   # >0 = too close

        self.integral = clamp(self.integral + e * dt, -g.integral_limit, g.integral_limit)
        de = 0.0 if self.prev_e is None else (e - self.prev_e) / dt
        self.prev_e = e

        # Too close (e>0) -> negative v (back); too far -> positive (forward).
        v = -(g.kp * e + g.ki * self.integral + g.kd * de)
        if abs(e) < g.deadband:
            v = 0.0

        dex = 0.0 if self.prev_ex is None else (ex - self.prev_ex) / dt
        self.prev_ex = ex
        w = g.kt * ex + g.kt_d * dex
        if abs(ex) < g.turn_deadband:
            w = 0.0

        a = clamp(g.smoothing, 0.0, 1.0)
        self.v = (1.0 - a) * self.v + a * v
        self.w = (1.0 - a) * self.w + a * w
        v, w = self.v, self.w

        v = clamp(v, -g.max_duty, g.max_duty)
        v *= 1.0 - g.slow_when_turning * min(1.0, abs(ex))
        w = clamp(w, -g.max_duty * g.turn_scale, g.max_duty * g.turn_scale)

        # LiDAR clearance: never drive forward into an obstacle.
        if front is not None:
            if v > 0 and front < g.stop_dist:
                v = 0.0
            elif v > 0 and front < g.slow_dist:
                v = min(v, g.slow_duty)

        l = clamp(v + w, -g.max_duty, g.max_duty)
        r = clamp(v - w, -g.max_duty, g.max_duty)

        if abs(e) < g.deadband:
            state = "IN BAND"
        elif e > 0:
            state = "TOO CLOSE"
        else:
            state = "TOO FAR"
        return int(round(l)), int(round(r)), command_of(l, r), state, e


def save_gains(g: Gains, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(g), f, indent=2)


def load_gains(path: str) -> Gains:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return Gains(**{k: v for k, v in data.items() if k in Gains.__dataclass_fields__})
