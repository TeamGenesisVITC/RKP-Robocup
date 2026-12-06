"""Harder scenario suite + robust tuning (the next RSI step).

The single nominal trajectory in bench.py saturates every metric, so RSI cannot
improve it. This file defines four POV scenarios (fast, stop-go, offset, lateral)
and tunes the same controller on the *mean*, adopting the result only if the
nominal demo still passes.

    python suite.py --trials 400 [--adopt]

Writes suite_report.json and gains_suite.json; with --adopt and a passing
nominal, copies the gains to gains.json and rebuilds replay.json/report.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random

import bench
from policy import Gains, load_gains, save_gains

HERE = os.path.dirname(os.path.abspath(__file__))


_ORIGINAL_PATH = bench.person_path


def nominal(t):
    return _ORIGINAL_PATH(t)


def fast(t):
    if t < 6:
        return 3.8 - 0.47 * t, 0.0          # hard approach to ~1.0 m
    if t < 14:
        return 1.0 + 0.45 * (t - 6), 0.0    # fast retreat
    if t < 22:
        return 3.0, 1.6 * math.sin((t - 14) * 1.0)
    if t < 30:
        return 2.8, 0.0
    if t < 40:
        return 2.8 - 0.45 * (t - 30), 0.0
    return 2.2, 0.0


def stopgo(t):
    if t < 4:
        return 1.4, 0.0                      # approach
    if t < 7:
        return 1.4, 0.0                      # stop
    if t < 10:
        return 1.0, 0.0                      # creep closer
    if t < 14:
        return 1.0, 0.0                      # stop again
    if t < 22:
        return 1.0 + 0.35 * (t - 14), 0.0   # retreat
    if t < 26:
        return 3.8, 0.0
    if t < 32:
        return 2.6, 1.4 * math.sin((t - 26) * 1.2)
    return 2.4, 0.0


def offset(t):
    # starts off-axis and approaches diagonally, then backs out
    if t < 8:
        k = t / 8.0
        return 3.2 - 1.6 * k, 1.2 - 0.6 * k
    if t < 16:
        k = (t - 8) / 8.0
        return 1.6 + 2.4 * k, 0.6 + 0.9 * k
    if t < 24:
        return 4.0, 1.5 * math.sin((t - 16) * 0.9)
    if t < 32:
        return 2.4, 0.0
    return 2.4, 0.0


def zero(t):
    return 2.2, 0.0


SCENARIOS = [("nominal", nominal), ("fast", fast), ("stopgo", stopgo),
             ("offset", offset)]


def score(g: Gains, seeds=(1, 2)):
    total = 0.0
    rows = {}
    for name, fn in SCENARIOS:
        bench.person_path = fn
        vals = []
        for s in seeds:
            random.seed(s)
            m = bench.metrics(bench.simulate(g))
            vals.append(m["in_band"] + 0.35 * m["fov"]
                        - 0.5 * max(0.0, 0.70 - m["min_dist"])
                        - 0.0008 * max(0, m["flips"] - 20))
        v = sum(vals) / len(vals)
        rows[name] = v
        total += v
    return total / len(SCENARIOS), rows


def eval_gains(g: Gains):
    out = {}
    for name, fn in SCENARIOS:
        bench.person_path = fn
        random.seed(1)
        m = bench.metrics(bench.simulate(g))
        out[name] = m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--adopt", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    cur = load_gains(os.path.join(HERE, "gains.json"))
    base, base_rows = score(cur)
    print("current mean %.4f  %s" % (base, {k: round(v, 3) for k, v in base_rows.items()}))

    rng = random.Random(args.seed)
    best, best_s, best_rows = cur, base, base_rows
    for i in range(args.trials):
        c = Gains(
            desired_ratio=0.55,
            kp=rng.uniform(40, 500), ki=rng.uniform(0, 120), kd=rng.uniform(0, 80),
            kt=rng.uniform(40, 260), kt_d=rng.uniform(0, 50),
            deadband=rng.uniform(0.02, 0.09), turn_deadband=rng.uniform(0.03, 0.14),
            max_duty=130.0, smoothing=rng.uniform(0.20, 0.72),
        )
        s, rows = score(c)
        if s > best_s:
            best, best_s, best_rows = c, s, rows
    print("best    mean %.4f  %s" % (best_s, {k: round(v, 3) for k, v in best_rows.items()}))

    detail = eval_gains(best)
    with open(os.path.join(HERE, "suite_report.json"), "w", encoding="utf-8") as f:
        json.dump({"current_mean": base, "best_mean": best_s,
                   "best_gains": best.__dict__, "best": detail}, f, indent=2)
    save_gains(best, os.path.join(HERE, "gains_suite.json"))

    nominal_pass = detail["nominal"]["pass"]
    print("nominal pass:", nominal_pass)
    if args.adopt and best_s > base + 1e-4 and nominal_pass:
        save_gains(best, os.path.join(HERE, "gains.json"))
        print("adopted suite gains; run `python bench.py --replay-only` to rebuild the demo")
    else:
        print("not adopted (kept gains.json)")


if __name__ == "__main__":
    main()
