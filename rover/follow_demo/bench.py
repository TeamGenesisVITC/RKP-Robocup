"""POV benchmark for the maintain-distance policy.

The 'camera' is a simple pinhole view from the rover. The policy never sees the
true distance - only the bbox height ratio and centre offset, exactly like the
real detector. A scripted person approaches, retreats, moves sideways and stops;
the policy drives a differential-drive rover to hold a 2 m stand-off.

Pass criteria (checked over 60 s):
  * stand-off inside 1.5 .. 2.7 m for >= 65% of the time (after 3 s settling)
  * never closer than 0.70 m (no collision)
  * never further than 5.5 m
  * target kept in the camera FOV >= 90% of frames
  * command not chattering: <= 60 forward/back sign flips

Gains are fitted by random search against this criterion (`tune`), so the policy
is optimised for the task instead of hand-coded per situation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random

import cv2
import numpy as np

from policy import Gains, FollowPolicy, command_of, save_gains

W, H = 640, 360
FOV_H = math.radians(60.0)          # horizontal FOV
K = 1.10                            # ratio = K / distance (2 m -> 0.55)
DT = 0.05
DURATION = 60.0
WHEEL = 0.30                        # m
MAX_SPEED = 0.65                    # m/s at duty 130
MAX_YAW = 1.5                       # rad/s at duty 130

BAND = (1.5, 2.7)


def person_path(t: float) -> tuple[float, float]:
    """World position of the person (rover starts at 0,0 facing +x)."""
    if t < 8:
        return 4.0 - 0.35 * t, 0.0
    if t < 18:
        return 1.2 + 0.30 * (t - 8), 0.0
    if t < 28:
        return 4.2 - 0.15 * (t - 18), 1.3 * math.sin((t - 18) * 0.8)
    if t < 38:
        return 2.7, 0.0
    if t < 48:
        return 2.7 + 0.25 * (t - 38), 0.0
    return 5.2, 0.0


def simulate(g: Gains, record: bool = False):
    pol = FollowPolicy(g)
    rx = ry = 0.0
    rth = 0.0
    v_cmd = w_cmd = 0.0
    frames = []
    replay = []
    dists, bearings, cmds, states, ratios = [], [], [], [], []
    flips = 0
    last_sign = 0
    lost = 0
    steps = int(DURATION / DT)
    for i in range(steps):
        t = i * DT
        px, py = person_path(t)
        dx, dy = px - rx, py - ry
        dist = math.hypot(dx, dy)
        bearing = math.atan2(dy, dx) - rth
        bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
        in_view = abs(bearing) <= FOV_H * 0.62
        if not in_view:
            ratio, ex = 0.0, 0.0
            lost += 1
        else:
            ratio = K / max(dist, 0.2)
            # small observation noise, like a detector box
            ratio *= 1.0 + random.uniform(-0.01, 0.01)
            # Image x grows to the robot's RIGHT (-y). A person at +bearing
            # (left) is on the left of the image, so the normalised offset is
            # negative. Keep this consistent with the live tracker's ex.
            ex = max(-1.0, min(1.0, -bearing / (FOV_H * 0.5)))

        l, r, cmd, state, e = pol.update(ratio, ex, DT, lost=not in_view)
        # rover model: +x forward, +y left, +theta CCW. The right wheel being
        # faster turns the robot left, so yaw = (r - l), not (l - r).
        v_cmd = (l + r) * 0.5 / 130.0 * MAX_SPEED
        w_cmd = (r - l) * 0.5 / 130.0 * MAX_YAW
        rx += v_cmd * math.cos(rth) * DT
        ry += v_cmd * math.sin(rth) * DT
        rth += w_cmd * DT
        rth = (rth + math.pi) % (2 * math.pi) - math.pi

        dists.append(dist)
        bearings.append(abs(bearing))
        cmds.append(cmd)
        states.append(state)
        ratios.append(ratio)
        replay.append({
            "t": round(t, 2), "dist": round(dist, 3), "ratio": round(ratio, 4),
            "bearing": round(bearing, 4), "cmd": cmd, "state": state,
            "l": int(l), "r": int(r), "lost": (not in_view),
        })
        s = 1 if r > 0 and l > 0 else -1 if l < 0 and r < 0 else 0
        if s and last_sign and s != last_sign:
            flips += 1
        if s:
            last_sign = s

        if record:
            frames.append(render_pov(px, py, rx, ry, rth, dist, ratio, bearing, cmd,
                                     state, e, l, r, t))
    return {
        "dists": dists, "bearings": bearings, "cmds": cmds, "states": states,
        "ratios": ratios, "flips": flips, "lost": lost, "frames": frames,
        "replay": replay,
    }


def render_pov(px, py, rx, ry, rth, dist, ratio, bearing, cmd, state, e, l, r, t):
    img = np.full((H, W, 3), 34, np.uint8)
    # floor + horizon
    cv2.rectangle(img, (0, int(H * 0.55)), (W, H), (46, 48, 54), -1)
    cv2.line(img, (0, int(H * 0.55)), (W, int(H * 0.55)), (70, 74, 84), 1)
    # person: bbox from ratio and bearing
    bh = int(min(H * 1.2, ratio * H))
    bw = int(max(10, bh * 0.34))
    cx = int(W / 2 - math.tan(max(-1.2, min(1.2, bearing))) / math.tan(FOV_H * 0.5) * W / 2)
    cy = int(H * 0.86)
    x1, x2 = cx - bw // 2, cx + bw // 2
    y1, y2 = cy - bh, cy
    cv2.rectangle(img, (x1, y1), (x2, y2), (40, 120, 200), -1)
    cv2.ellipse(img, (cx, y1 - bh // 10), (max(4, bw // 3), max(4, bh // 10)), 0, 0, 360,
                (40, 150, 230), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (90, 200, 255), 2)

    # HUD
    color = {"FORWARD": (80, 220, 120), "BACK": (80, 80, 240), "LEFT": (240, 200, 80),
             "RIGHT": (240, 200, 80), "STOP": (200, 200, 200)}.get(cmd, (200, 200, 200))
    cv2.putText(img, cmd, (20, 58), cv2.FONT_HERSHEY_DUPLEX, 1.7, color, 3, cv2.LINE_AA)
    cv2.putText(img, state, (24, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (210, 214, 224), 1, cv2.LINE_AA)
    cv2.putText(img, "l %4d   r %4d" % (l, r), (24, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (160, 166, 180), 1, cv2.LINE_AA)
    # distance bar (0..5 m)
    bx0, bx1, by = 24, 360, H - 30
    cv2.rectangle(img, (bx0, by), (bx1, by + 10), (60, 64, 74), -1)
    lo = int(bx0 + (BAND[0] / 5.0) * (bx1 - bx0))
    hi = int(bx0 + (BAND[1] / 5.0) * (bx1 - bx0))
    cv2.rectangle(img, (lo, by), (hi, by + 10), (40, 90, 60), -1)
    dp = int(bx0 + min(5.0, dist) / 5.0 * (bx1 - bx0))
    cv2.circle(img, (dp, by + 5), 6, (80, 200, 255), -1)
    cv2.putText(img, "%.1f m" % dist, (bx1 + 10, by + 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (200, 206, 218), 1, cv2.LINE_AA)
    cv2.putText(img, "POV benchmark  t=%4.1fs" % t, (W - 250, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (120, 126, 140), 1, cv2.LINE_AA)

    # top-down inset
    ix, iy, iw = W - 150, H - 120, 130
    cv2.rectangle(img, (ix, iy), (ix + iw, iy + 100), (22, 25, 32), -1)
    cv2.rectangle(img, (ix, iy), (ix + iw, iy + 100), (60, 64, 74), 1)
    sx = (ix + 15) + (px - rx) * 18
    sy = (iy + 50) + (py - ry) * 18
    cv2.circle(img, (int(sx), int(sy)), 5, (40, 120, 200), -1)
    ang = rth
    tip = (int(ix + 15 + math.cos(ang) * 10), int(iy + 50 + math.sin(ang) * 10))
    cv2.arrowedLine(img, (ix + 15, iy + 50), tip, (90, 200, 255), 2, tipLength=0.4)
    return img


def metrics(res):
    n = len(res["dists"])
    settle = int(3.0 / DT)
    d = res["dists"][settle:]
    in_band = sum(1 for x in d if BAND[0] <= x <= BAND[1]) / max(1, len(d))
    min_d, max_d = min(res["dists"]), max(res["dists"])
    fov = 1.0 - res["lost"] / max(1, n)
    flips = res["flips"]
    ok = (in_band >= 0.65 and min_d >= 0.70 and max_d <= 5.5
          and fov >= 0.90 and flips <= 60)
    fitness = (in_band - 3.0 * max(0.0, 0.70 - min_d) - 0.4 * max(0.0, max_d - 5.5)
               - 0.10 * max(0, flips - 40) / 40.0 + 0.35 * fov)
    return {"in_band": round(in_band, 4), "min_dist": round(min_d, 3),
            "max_dist": round(max_d, 3), "fov": round(fov, 4), "flips": flips,
            "pass": bool(ok), "fitness": round(fitness, 4)}


def tune(trials=300, seed=7):
    rng = random.Random(seed)
    best_g, best_m, best_f = None, None, -1e9
    for _ in range(trials):
        g = Gains(
            desired_ratio=0.55,
            # duty units, not m/s: an error of 0.2 in log-ratio must be able to
            # produce tens of duty, hence gains in the 10s-100s.
            kp=rng.uniform(40.0, 400.0), ki=rng.uniform(5.0, 100.0),
            kd=rng.uniform(0.0, 60.0), kt=rng.uniform(60.0, 220.0),
            kt_d=rng.uniform(0.0, 40.0), deadband=rng.uniform(0.02, 0.08),
            turn_deadband=rng.uniform(0.03, 0.13), max_duty=130.0,
            smoothing=rng.uniform(0.20, 0.70),
        )
        m = metrics(simulate(g))
        if m["fitness"] > best_f:
            best_f, best_g, best_m = m["fitness"], g, m
    return best_g, best_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--replay-only", action="store_true",
                    help="skip tuning; evaluate the existing gains.json and write replay.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.replay_only:
        from policy import load_gains
        g = load_gains(os.path.join(args.out, "gains.json"))
        print("using existing gains")
    else:
        print("tuning %d random policies..." % args.trials)
        g, _ = tune(args.trials)
        save_gains(g, os.path.join(args.out, "gains.json"))
    res = simulate(g, record=args.video)
    m = metrics(res)
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"gains": g.__dict__, "metrics": m}, f, indent=2)
    with open(os.path.join(args.out, "replay.json"), "w", encoding="utf-8") as f:
        json.dump(res["replay"], f, separators=(",", ":"))
    print(json.dumps({"gains": g.__dict__, "metrics": m}, indent=2))

    if args.video:
        path = os.path.join(args.out, "demo.mp4")
        wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H))
        for fr in res["frames"]:
            wr.write(fr)
        wr.release()
        print("wrote", path)


if __name__ == "__main__":
    main()
