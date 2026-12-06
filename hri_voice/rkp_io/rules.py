"""RoboCup@Home 2027 rulebook + hardware config loader (stdlib; fails open to built-in defaults).

Resolution: explicit `load_rules(path)` > $RKP_RULES_PATH > rkp_io/rules_2027.json > defaults. A bad value falls back per key (never the whole file)."""
from __future__ import annotations

import json
import logging
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from typing import Optional

__all__ = ["Rules", "DEFAULT_RULES_PATH", "load_rules", "get_rules", "reload_rules", "use_rules", "override_rules", "version"]

log = logging.getLogger("rkp_io.rules")
DEFAULT_RULES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules_2027.json")
ENV_PATH = "RKP_RULES_PATH"
OBSTACLE_HELP_KEY = {"door": "door_closed", "dishwasher_door": "dishwasher_door", "reach": "out_of_reach", "lid": "lid_sealed"}


@dataclass(frozen=True)
class Rules:
    asr_confidence_threshold: float = 0.50
    arm_max_payload_kg: float = 1.5
    arm_max_reach_m: float = 1.5
    can_climb_stairs: bool = False
    can_open_doors: bool = False
    can_open_drawers: bool = True
    can_pour: bool = False
    referee_free_help: tuple = ("door_closed", "out_of_reach", "lid_sealed", "dishwasher_door")
    penalties: dict = field(default_factory=lambda: {"confirm_question_hri": -15, "handover_pick_place": -100, "wrong_guest_info": -40,
                                                     "floor_placement": -100})
    max_say_words: int = 25

    def free_help_for(self, key: str) -> bool:
        return key in self.referee_free_help

    def free_help_for_obstacle(self, kind: str, name: str = "") -> bool:
        if kind == "door" and "dishwasher" in (name or "").lower():
            return self.free_help_for("dishwasher_door") or self.free_help_for("door_closed")
        return self.free_help_for(OBSTACLE_HELP_KEY.get(kind, kind))

    def penalty(self, key: str, default: int = 0) -> int:
        return int(self.penalties.get(key, default))


_BOOLS = ("can_climb_stairs", "can_open_doors", "can_open_drawers", "can_pour")
_RANGE = {"asr_confidence_threshold": lambda v: 0.0 <= v <= 1.0, "arm_max_payload_kg": lambda v: math.isfinite(v) and v > 0,
          "arm_max_reach_m": lambda v: math.isfinite(v) and v > 0, "max_say_words": lambda v: 1 <= v <= 10_000}


def _coerce(name: str, v, base: Rules):
    if name in _BOOLS:
        if not isinstance(v, bool):
            raise TypeError("expected true/false")
        return v
    if name == "referee_free_help":
        if not isinstance(v, (list, tuple)):
            raise TypeError("expected a list")
        return tuple(str(x) for x in v)
    if name == "penalties":
        if not isinstance(v, dict):
            raise TypeError("expected an object")
        return {**base.penalties, **{str(k): int(x) for k, x in v.items()}}
    if isinstance(v, bool):
        raise TypeError("bool is not a number")
    x = int(v) if name == "max_say_words" else float(v)
    if not _RANGE[name](x):
        raise ValueError("out of range")
    return x


def _from_dict(d: dict, base: Optional[Rules] = None) -> Rules:
    base, kw = base or Rules(), {}
    for f in fields(Rules):
        if f.name in d:
            try:
                kw[f.name] = _coerce(f.name, d[f.name], base)
            except (TypeError, ValueError, OverflowError) as e:
                log.warning("rules: bad value for %s=%r (%s); using default %r", f.name, d[f.name], e, getattr(base, f.name))
    return replace(base, **kw)


def load_rules(path: Optional[str] = None) -> Rules:
    """Read a rules JSON file. Never raises: any failure returns the built-in defaults."""
    p = path or os.environ.get(ENV_PATH) or DEFAULT_RULES_PATH
    try:
        with open(p, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("top level must be an object")
        return _from_dict(data)
    except Exception as e:
        log.warning("rules: cannot load %s (%s: %s); using built-in defaults", p, type(e).__name__, e)
        return Rules()


_CACHE: Optional[Rules] = None
_VER = 0


def version() -> int:
    """Bumped whenever the active rules change; memoised consumers key on it."""
    return _VER


def get_rules() -> Rules:
    global _CACHE
    if _CACHE is None:
        _CACHE = load_rules()
    return _CACHE


def use_rules(r: Optional[Rules]) -> None:
    """Install `r` (None clears the cache so the next get_rules() re-reads the file)."""
    global _CACHE, _VER
    _CACHE, _VER = r, _VER + 1


def reload_rules(path: Optional[str] = None) -> Rules:
    use_rules(load_rules(path))
    return _CACHE


@contextmanager
def override_rules(**changes):
    """Temporarily change fields (restores the previous rules on exit)."""
    prev = _CACHE
    use_rules(replace(get_rules(), **changes))
    try:
        yield _CACHE
    finally:
        use_rules(prev)
