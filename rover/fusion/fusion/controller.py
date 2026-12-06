"""Metric / ratio maintain-distance control, reusing follow_demo/policy.py.

The metric mode feeds the *same* ``FollowPolicy`` with an equivalent ratio

    pseudo_ratio = desired_distance_m / distance_m
    e = log(pseudo_ratio / 1.0) = log(desired_distance_m / distance_m)

so the log-distance loop, deadband, smoothing, max duty, LiDAR clearance,
lost-target search and the approved differential l/r mapping are literally the
code in ``follow_demo/policy.py``.  Only the desired ratio is set to 1.0 for the
metric instance.  Ratio mode uses the policy unchanged.
"""

from __future__ import annotations

from dataclasses import replace

from .policy_import import FollowPolicy, Gains, clamp


def ratio_from_distance(distance_m: float | None, bbox_k: float = 1.1) -> float | None:
    """Coarse bbox-height ratio equivalent for a metric range (fallback only)."""
    if distance_m is None:
        return None
    try:
        d = float(distance_m)
    except (TypeError, ValueError):
        return None
    if d < 0.08 or d > 25.0:
        return None
    return clamp(float(bbox_k) / d, 1e-4, 1.5)


class FusionController:
    def __init__(self, gains: Gains, desired_distance_m: float = 1.5,
                 mode: str = "metric"):
        self.base_gains = gains
        self.ratio_policy = FollowPolicy(gains)
        self.metric_gains = replace(gains, desired_ratio=1.0)
        self.metric_policy = FollowPolicy(self.metric_gains)
        self._desired_distance_m = 1.5
        self._mode = "metric"
        self._last_active = "metric"
        self.desired_distance_m = desired_distance_m
        self.mode = mode
        self.last: dict = {}

    # -- settings --------------------------------------------------------
    @property
    def desired_distance_m(self) -> float:
        return self._desired_distance_m

    @desired_distance_m.setter
    def desired_distance_m(self, value: float) -> None:
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise ValueError("desired_distance_m must be a number")
        if not (0.30 <= v <= 8.0):
            raise ValueError("desired_distance_m must be in 0.30..8.0")
        self._desired_distance_m = v
        self.metric_policy.reset()

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        v = str(value or "").lower()
        if v not in ("metric", "ratio"):
            raise ValueError("mode must be 'metric' or 'ratio'")
        self._mode = v
        self.reset()

    def reset(self) -> None:
        self.ratio_policy.reset()
        self.metric_policy.reset()
        self._last_active = self._mode
        self.last = {}

    # -- control ---------------------------------------------------------
    def update(self, *, distance_m: float | None, ratio: float | None,
               ex: float, dt: float, lost: bool, front_m: float | None,
               metric_ok: bool) -> dict:
        requested = self._mode
        fallback = None
        if lost:
            # Keep the search/lost timer in whichever controller was actually
            # driving, instead of switching to a fresh policy with ever_locked=0.
            active = self._last_active
        else:
            active = requested
            if requested == "metric" and not metric_ok:
                active = "ratio"
                fallback = "no_metric_depth_use_ratio"
            elif requested == "ratio" and (ratio is None or ratio <= 1e-5) and metric_ok:
                active = "metric"
                fallback = "no_bbox_ratio_use_metric"
            self._last_active = active

        ex_f = clamp(float(ex), -1.0, 1.0)
        dt_f = clamp(float(dt), 1e-3, 0.25)

        if active == "metric":
            d = None if distance_m is None else clamp(float(distance_m), 0.08, 25.0)
            pseudo = (self._desired_distance_m / d) if d is not None else 1.0
            pseudo = clamp(pseudo, 1e-5, 25.0)
            l, r, cmd, phase, err = self.metric_policy.update(
                pseudo, ex_f, dt_f, lost=bool(lost), front=front_m)
            observed = d
        else:
            r_val = 0.0 if ratio is None else max(0.0, float(ratio))
            l, r, cmd, phase, err = self.ratio_policy.update(
                r_val, ex_f, dt_f, lost=bool(lost), front=front_m)
            observed = None

        out = {
            "left": int(l),
            "right": int(r),
            "command": cmd,
            "phase": phase,
            "error": round(float(err), 4),
            "active_mode": active,
            "requested_mode": requested,
            "fallback_reason": fallback,
            "desired_distance_m": round(self._desired_distance_m, 3),
            "desired_ratio": round(float(
                self.metric_gains.desired_ratio if active == "metric"
                else self.base_gains.desired_ratio), 4),
            "metric_ok": bool(metric_ok),
            "distance_m": None if observed is None else round(observed, 3),
            "front_m": None if front_m is None else round(float(front_m), 3),
            "gains": {
                "kp": self.base_gains.kp, "ki": self.base_gains.ki,
                "kd": self.base_gains.kd, "kt": self.base_gains.kt,
                "kt_d": self.base_gains.kt_d,
                "deadband": self.base_gains.deadband,
                "turn_deadband": self.base_gains.turn_deadband,
                "max_duty": self.base_gains.max_duty,
                "stop_dist": self.base_gains.stop_dist,
                "slow_dist": self.base_gains.slow_dist,
            },
        }
        self.last = out
        return out


__all__ = ["FusionController", "ratio_from_distance"]
