"""Kinematic world, scripted scenarios and rover motion model.

The world is the only place that knows ground truth.  The mock camera and
LiDAR read it, but the controller only ever sees the HTTP APIs.

Rover kinematics (calibrated for a small differential-drive base):
    v = ((l + r) / 2) / 130 * 0.50  m/s
    w = ((r - l) / 2) / 130 * 1.00  rad/s
Duties are the same units the approved policy emits (-130..+130).
"""

from __future__ import annotations

import math

from .geometry import (Circle, Rect, clamp, dist, project_person, wrap)

DUTY_MAX = 130.0
V_MAX = 0.50          # m/s at full duty
W_MAX = 1.00          # rad/s at full duty difference
DUTY_RATE = 900.0     # duty units / second (motor response)
DUTY_DEADMAN_S = 0.50  # stop if no new /drive command
ROVER_RADIUS = 0.22
ODOM_STEP = 1.0 / 40.0


class Rover:
    def __init__(self, x: float = 0.0, y: float = 0.0, theta: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.theta = float(theta)
        self.l = 0.0
        self.r = 0.0
        self.target_l = 0.0
        self.target_r = 0.0
        self.last_cmd_t = -1e9
        self.path_len = 0.0
        self.v = 0.0
        self.w = 0.0

    def set_drive(self, l: float, r: float, now: float) -> None:
        self.target_l = clamp(float(l), -DUTY_MAX, DUTY_MAX)
        self.target_r = clamp(float(r), -DUTY_MAX, DUTY_MAX)
        self.last_cmd_t = now

    def step(self, dt: float, now: float) -> None:
        if now - self.last_cmd_t > DUTY_DEADMAN_S:
            self.target_l = self.target_r = 0.0
        max_delta = DUTY_RATE * dt
        self.l += clamp(self.target_l - self.l, -max_delta, max_delta)
        self.r += clamp(self.target_r - self.r, -max_delta, max_delta)
        self.v = ((self.l + self.r) * 0.5) / DUTY_MAX * V_MAX
        # l > r -> clockwise (to the robot's right) -> theta decreases.
        self.w = ((self.r - self.l) * 0.5) / DUTY_MAX * W_MAX
        self.x += self.v * math.cos(self.theta) * dt
        self.y += self.v * math.sin(self.theta) * dt
        self.theta = wrap(self.theta + self.w * dt)


class Person:
    def __init__(self, pid: int, waypoints, score: float = 0.8,
                 role: str = "person", app: int | None = None,
                 height: float = 1.70, width: float = 0.50,
                 start: tuple[float, float] | None = None):
        self.pid = int(pid)
        self.waypoints = [(float(t), float(x), float(y)) for t, x, y in waypoints]
        self.score = float(score)
        self.role = role
        self.app = int(app if app is not None else pid)
        self.height = float(height)
        self.width = float(width)
        self.x, self.y = (start if start is not None
                          else (self.waypoints[0][1], self.waypoints[0][2]))

    def pos_at(self, t: float) -> tuple[float, float]:
        wps = self.waypoints
        if t <= wps[0][0]:
            return wps[0][1], wps[0][2]
        if t >= wps[-1][0]:
            return wps[-1][1], wps[-1][2]
        for i in range(1, len(wps)):
            t1 = wps[i][0]
            if t <= t1:
                t0, x0, y0 = wps[i - 1]
                _, x1, y1 = wps[i]
                span = max(1e-6, t1 - t0)
                f = clamp((t - t0) / span, 0.0, 1.0)
                return x0 + (x1 - x0) * f, y0 + (y1 - y0) * f
        return wps[-1][1], wps[-1][2]

    def update(self, t: float) -> None:
        self.x, self.y = self.pos_at(t)

    def active(self, t: float) -> bool:
        return True


class Scenario:
    def __init__(self, name: str, title: str, duration: float, persons,
                 obstacles, walls, target_pid: int, seed: int,
                 criteria: dict, notes: str = "", enroll_after_s: float = 1.0):
        self.name = name
        self.title = title
        self.duration = float(duration)
        self.persons = persons
        self.obstacles = obstacles
        self.walls = walls
        self.target_pid = int(target_pid)
        self.seed = int(seed)
        self.criteria = dict(criteria)
        self.notes = notes
        self.enroll_after_s = float(enroll_after_s)

    def target(self) -> Person:
        return next(p for p in self.persons if p.pid == self.target_pid)


def _room(x0=-4.0, x1=10.0, y0=-5.0, y1=5.0):
    th = 0.20
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    w, h = x1 - x0, y1 - y0
    return [
        Rect(cx, y0, w + th, th, "wall_south"),
        Rect(cx, y1, w + th, th, "wall_north"),
        Rect(x0, cy, th, h + th, "wall_west"),
        Rect(x1, cy, th, h + th, "wall_east"),
    ]


class World:
    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.name = scenario.name
        self.t = 0.0
        self.rover = Rover()
        self.persons = scenario.persons
        self.obstacles = scenario.obstacles
        self.walls = scenario.walls
        self.collisions = 0
        self.contact = False
        self.min_clearance = 99.0
        self._update_people()

    # -- scene queries ---------------------------------------------------
    def active_obstacles(self, t: float):
        return [o for o in self.obstacles if o.active(t)]

    def active_lidar_items(self, t: float):
        return [w for w in self.walls if w.active(t)] + [
            o for o in self.obstacles if o.active(t) and o.blocks_lidar]

    def active_solid_items(self, t: float):
        return [w for w in self.walls if w.active(t)] + [
            o for o in self.obstacles if o.active(t) and getattr(o, "solid", True)]

    def solid_clearance(self, t: float) -> float:
        x, y = self.rover.x, self.rover.y
        best = min((it.point_clearance(x, y) for it in self.active_solid_items(t)),
                   default=99.0)
        return best - ROVER_RADIUS

    def camera_blocked(self, t: float, px: float, py: float) -> bool:
        rx, ry = self.rover.x, self.rover.y
        for ob in self.active_obstacles(t):
            if ob.blocks_camera and ob.segment_hits(rx, ry, px, py):
                return True
        return False

    def project(self, person: Person):
        return project_person(self.rover.x, self.rover.y, self.rover.theta,
                              person.x, person.y, person.width, person.height)

    def camera_visible(self, person: Person, t: float) -> bool:
        proj = self.project(person)
        if proj is None:
            return False
        if self.camera_blocked(t, person.x, person.y):
            return False
        return True

    def target(self) -> Person:
        return self.scenario.target()

    def target_range(self) -> float:
        tg = self.target()
        return dist(self.rover.x, self.rover.y, tg.x, tg.y)

    def target_ratio(self) -> float | None:
        proj = self.project(self.target())
        if proj is None:
            return None
        return proj["height_px"] / 480.0

    # -- update ----------------------------------------------------------
    def _update_people(self) -> None:
        for p in self.persons:
            p.update(self.t)

    def step(self, dt: float, now: float) -> None:
        self.t += dt
        self._update_people()
        ox, oy = self.rover.x, self.rover.y
        self.rover.step(dt, now)
        clearance = self.solid_clearance(self.t)
        self.min_clearance = min(self.min_clearance, clearance)
        if clearance < 0.0:
            # Blocked by a solid body: do not pass through it.
            self.rover.x, self.rover.y = ox, oy
            self.rover.v = 0.0
            if not self.contact:
                self.collisions += 1
            self.contact = True
        else:
            self.contact = False
        self.rover.path_len += math.hypot(self.rover.x - ox, self.rover.y - oy)


# ---------------------------------------------------------------------------
# Deterministic scenario scripts
# ---------------------------------------------------------------------------
def _scenario_maintain_distance(seed: int = 7) -> Scenario:
    target = Person(1, [
        (0.0, 3.00, 0.00),
        (3.0, 3.00, 0.00),
        (5.5, 4.00, 0.00),      # retreat 0.40 m/s
        (8.5, 4.00, 0.00),      # pause
        (11.0, 3.00, 0.00),     # approach 0.40 m/s
        (14.0, 3.00, 0.00),     # pause
        (16.0, 3.00, 0.70),     # lateral 0.35 m/s
        (18.5, 3.00, 0.70),
        (21.0, 3.00, 0.00),     # lateral back
        (24.0, 3.00, 0.00),
        (26.5, 3.90, 0.00),     # retreat 0.36 m/s
        (29.0, 3.90, 0.00),
        (31.5, 3.00, 0.00),     # approach
        (34.0, 3.00, 0.00),
        (36.0, 3.00, -0.60),    # lateral
        (38.0, 3.00, -0.60),
        (40.0, 3.00, 0.00),
    ], score=0.93, role="target", app=1)
    obstacles = [
        Circle(8.0, 3.2, 0.45, "pillar", windows=None),
        Rect(5.0, -3.0, 1.0, 1.0, "crate_offpath", windows=None),
    ]
    return Scenario(
        "maintain_distance",
        "Maintain distance: approach / retreat / lateral / stop",
        40.0, [target], obstacles, _room(), 1, seed,
        {"in_band_min": 0.70, "collisions_max": 0, "swaps_max": 0},
        "Target moves 0.36-0.40 m/s; policy should hold bbox ratio 0.55.",
    )


def _scenario_crowd_crossing(seed: int = 11) -> Scenario:
    target = Person(1, [
        (0.0, 3.0, -1.0), (5.0, 3.0, 1.0), (10.0, 3.0, -1.0),
        (15.0, 3.0, 1.0), (20.0, 3.0, -1.0), (25.0, 3.0, 0.2),
        (30.0, 3.0, 0.2),
    ], score=0.93, role="target", app=1)
    distractor_a = Person(2, [
        (0.0, 1.85, 1.10), (4.0, 1.85, -1.10), (8.0, 1.85, 1.10),
        (12.0, 1.85, -1.10), (16.0, 1.85, 1.10), (20.0, 1.85, -1.10),
        (24.0, 1.85, 1.10), (30.0, 1.85, 0.90),
    ], score=0.78, role="distractor", app=2)
    distractor_b = Person(3, [
        (0.0, 2.50, -0.60), (6.0, 2.50, 1.20), (13.0, 2.50, -1.20),
        (20.0, 2.50, 1.20), (27.0, 2.50, -0.40), (30.0, 2.50, -0.40),
    ], score=0.71, role="distractor", app=3)
    obstacles = [Rect(6.5, 3.5, 0.8, 0.8, "box_offpath")]
    return Scenario(
        "crowd_crossing",
        "Crowd crossing: target + 2 distractors",
        30.0, [target, distractor_a, distractor_b], obstacles, _room(),
        1, seed,
        {"swaps_max": 0, "in_band_min": 0.50, "collisions_max": 0},
        "Distractors cross the target's bbox; locked ID must stay on person 1.",
    )


def _scenario_camera_occlusion(seed: int = 17) -> Scenario:
    target = Person(1, [
        (0.0, 2.80, 0.15), (10.0, 2.80, 0.15),
        (18.0, 2.80, -0.15), (30.0, 2.80, -0.15),
    ], score=0.93, role="target", app=1)
    panel = Rect(1.40, 0.10, 0.60, 1.20, "hanging_panel",
                 blocks_camera=True, blocks_lidar=False,
                 windows=[(8.0, 9.5)])
    panel.solid = False
    panel.height = 1.2
    panel.z0 = 0.4
    obstacles = [panel,
                 Circle(2.0, -2.2, 0.35, "pillar_offpath"),
                 Rect(-1.5, 2.2, 0.8, 0.8, "crate_offpath")]
    return Scenario(
        "camera_occlusion",
        "Camera occlusion (1.5 s) with LiDAR still seeing the target",
        30.0, [target], obstacles, _room(), 1, seed,
        {"ttr_max_s": 2.0, "collisions_max": 0, "swaps_max": 0},
        "A torso-height panel blocks the camera but not the LiDAR legs; "
        "policy must reacquire within 2 s of visibility returning.",
    )


def _scenario_obstacle_stop(seed: int = 23) -> Scenario:
    target = Person(1, [
        (0.0, 3.0, 0.0), (6.0, 3.0, 0.0),
        (16.0, 8.0, 0.0),        # retreat 0.5 m/s
        (22.0, 8.0, 0.0),
        (30.0, 9.0, 0.0),        # slow retreat
    ], score=0.93, role="target", app=1)
    crate = Rect(4.20, 0.0, 0.50, 0.50, "low_crate",
                 blocks_camera=False, blocks_lidar=True,
                 windows=[(12.0, 22.0)])
    crate.solid = True
    crate.height = 0.5
    obstacles = [crate,
                 Circle(6.0, 2.8, 0.40, "pillar_offpath")]
    return Scenario(
        "obstacle_stop",
        "Obstacle stop: low crate enters the LiDAR front sector",
        30.0, [target], obstacles, _room(), 1, seed,
        {"collisions_max": 0, "front_min_min": 0.35,
         "forward_violations_max": 2},
        "Crate at 4.2 m appears while the rover is following; forward must "
        "be capped at 1.2 m and stopped before 0.55 m.",
    )


def _scenario_lost_reacquire(seed: int = 29) -> Scenario:
    target = Person(1, [
        (0.0, 3.0, 0.0), (4.0, 3.0, 0.0),
        (5.5, 0.0, 2.8),         # sprint past the rover, ~2.7 m/s
        (11.0, 0.0, 2.8),        # waits ~90 deg to the left, out of view
        (13.0, 3.0, 0.0),        # returns
        (22.0, 3.0, 0.0),
        (30.0, 3.0, 0.40),
    ], score=0.93, role="target", app=1)
    obstacles = [Circle(6.5, -2.0, 0.40, "pillar_offpath"),
                 Rect(-2.0, -2.5, 0.9, 0.9, "crate_offpath")]
    return Scenario(
        "lost_reacquire",
        "Lost target: leaves the camera FOV and returns",
        30.0, [target], obstacles, _room(), 1, seed,
        {"ttr_max_s": 2.0, "reacquired": True},
        "Target dashes 76 deg to the side; policy searches and reacquires.",
    )


SCENARIOS = {
    "maintain_distance": _scenario_maintain_distance,
    "crowd_crossing": _scenario_crowd_crossing,
    "camera_occlusion": _scenario_camera_occlusion,
    "obstacle_stop": _scenario_obstacle_stop,
    "lost_reacquire": _scenario_lost_reacquire,
}


def build_scenario(name: str, seed: int | None = None) -> Scenario:
    if name not in SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}")
    sc = SCENARIOS[name]()
    if seed is not None:
        sc.seed = int(seed)
    return sc

