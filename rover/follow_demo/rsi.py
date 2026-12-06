"""1+1 evolution strategy (RSI) for the maintain-distance policy.

Starts from the current gains.json, mutates one gain at a time, re-scores the
mutant on the POV benchmark, and keeps it only if it is better. Writes a history
so improvements are auditable; never regresses the checked-in gains.

Run:  python rsi.py --iters 400
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random

from bench import metrics, simulate
from policy import Gains, load_gains, save_gains

HERE = os.path.dirname(os.path.abspath(__file__))
BOUNDS = {
    "kp": (20.0, 600.0), "ki": (0.0, 160.0), "kd": (0.0, 120.0),
    "kt": (20.0, 300.0), "kt_d": (0.0, 60.0),
    "deadband": (0.015, 0.10), "turn_deadband": (0.02, 0.16),
    "smoothing": (0.15, 0.75), "desired_ratio": (0.45, 0.65),
}


def score(g: Gains, seeds=(1, 2, 3)) -> float:
    """Mean benchmark score over several noise seeds (fitness + smoothness)."""
    vals = []
    for s in seeds:
        random.seed(s)
        m = metrics(simulate(g))
        # in-band and FOV are the task; flips beyond 20 are penalised softly so
        # the rover does not chatter while it holds the stand-off.
        vals.append(m["in_band"] + 0.35 * m["fov"]
                    - 0.0008 * max(0, m["flips"] - 20)
                    - 0.5 * max(0.0, 0.70 - m["min_dist"]))
    return sum(vals) / len(vals)


def mutate(g: Gains, rng: random.Random, scale: float) -> Gains:
    c = copy.deepcopy(g)
    keys = list(BOUNDS)
    for k in rng.sample(keys, k=rng.choice([1, 1, 2])):
        lo, hi = BOUNDS[k]
        v = getattr(c, k) * (1.0 + rng.uniform(-scale, scale))
        setattr(c, k, max(lo, min(hi, v)))
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--scale", type=float, default=0.18)
    args = ap.parse_args()

    g = load_gains(os.path.join(HERE, "gains.json"))
    best = score(g)
    history = [{"iter": 0, "score": round(best, 5), "gains": g.__dict__}]
    rng = random.Random(42)
    improved = 0
    for i in range(1, args.iters + 1):
        c = mutate(g, rng, args.scale)
        s = score(c)
        if s > best + 1e-6:
            g, best = c, s
            improved += 1
            save_gains(g, os.path.join(HERE, "gains.json"))
            history.append({"iter": i, "score": round(best, 5), "gains": g.__dict__})
            print(f"iter {i:4d}  improved  score={best:.5f}")
        if i % 50 == 0:
            print(f"iter {i:4d}  best={best:.5f}  improvements={improved}")
    with open(os.path.join(HERE, "rsi_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=1)
    print(f"done: {improved} improvements, best score {best:.5f}")


if __name__ == "__main__":
    main()
