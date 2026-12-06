"""2D geometry for the sensor-level follower simulator.

Everything is metres / radians in a right-handed world with theta=0 pointing
along +x and theta increasing counter-clockwise.
"""

from __future__ import annotations

import math

TAU = 2.0 * math.pi


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def wrap(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return (a + math.pi) % TAU - math.pi


def dist(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x2 - x1, y2 - y1)


class Rect:
    """Axis-aligned rectangle centred on (cx, cy)."""

    def __init__(self, cx: float, cy: float, w: float, h: float,
                 name: str = "box", blocks_camera: bool = True,
                 blocks_lidar: bool = True, windows=None):
        self.cx = float(cx)
        self.cy = float(cy)
        self.w = float(w)
        self.h = float(h)
        self.name = name
        self.blocks_camera = bool(blocks_camera)
        self.blocks_lidar = bool(blocks_lidar)
        # windows: None => always active, else list of (t0, t1) seconds
        self.windows = windows

    def active(self, t: float) -> bool:
        if self.windows is None:
            return True
        return any(a <= t < b for a, b in self.windows)

    @property
    def x1(self) -> float:
        return self.cx - self.w * 0.5

    @property
    def x2(self) -> float:
        return self.cx + self.w * 0.5

    @property
    def y1(self) -> float:
        return self.cy - self.h * 0.5

    @property
    def y2(self) -> float:
        return self.cy + self.h * 0.5

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def ray_distance(self, ox: float, oy: float, dx: float, dy: float) -> float | None:
        """Distance along a unit ray (dx,dy) to this rectangle or None."""
        tmin, tmax = 0.0, float("inf")
        for p, d, lo, hi in ((ox, dx, self.x1, self.x2),
                             (oy, dy, self.y1, self.y2)):
            if abs(d) < 1e-12:
                if p < lo or p > hi:
                    return None
                continue
            t1 = (lo - p) / d
            t2 = (hi - p) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
        return tmin if tmax >= 0 else None

    def segment_hits(self, ax: float, ay: float, bx: float, by: float) -> bool:
        """True when segment a->b passes through the rectangle."""
        if self.contains(ax, ay) or self.contains(bx, by):
            return True
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        if length < 1e-9:
            return False
        tmax = 1.0
        tmin = 0.0
        for p, d, lo, hi in ((ax, dx, self.x1, self.x2),
                             (ay, dy, self.y1, self.y2)):
            if abs(d) < 1e-12:
                if p < lo or p > hi:
                    return False
                continue
            t1 = (lo - p) / d
            t2 = (hi - p) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
        return tmax >= 0.0 and tmin <= 1.0

    def point_clearance(self, x: float, y: float) -> float:
        """Euclidean distance from a point to the rectangle (0 inside)."""
        dx = max(self.x1 - x, 0.0, x - self.x2)
        dy = max(self.y1 - y, 0.0, y - self.y2)
        return math.hypot(dx, dy)


class Circle:
    def __init__(self, cx: float, cy: float, r: float, name: str = "cyl",
                 blocks_camera: bool = True, blocks_lidar: bool = True,
                 windows=None):
        self.cx = float(cx)
        self.cy = float(cy)
        self.r = float(r)
        self.name = name
        self.blocks_camera = bool(blocks_camera)
        self.blocks_lidar = bool(blocks_lidar)
        self.windows = windows

    def active(self, t: float) -> bool:
        if self.windows is None:
            return True
        return any(a <= t < b for a, b in self.windows)

    def contains(self, x: float, y: float) -> bool:
        return dist(x, y, self.cx, self.cy) <= self.r

    def ray_distance(self, ox: float, oy: float, dx: float, dy: float) -> float | None:
        fx, fy = ox - self.cx, oy - self.cy
        b = 2.0 * (fx * dx + fy * dy)
        c = fx * fx + fy * fy - self.r * self.r
        disc = b * b - 4.0 * c
        if disc < 0:
            return None
        root = math.sqrt(disc)
        t = (-b - root) * 0.5
        if t < 0:
            t = (-b + root) * 0.5
        return t if t >= 0 else None

    def segment_hits(self, ax: float, ay: float, bx: float, by: float) -> bool:
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        if length2 < 1e-12:
            return self.contains(ax, ay)
        t = clamp(((self.cx - ax) * dx + (self.cy - ay) * dy) / length2, 0.0, 1.0)
        return dist(ax + t * dx, ay + t * dy, self.cx, self.cy) <= self.r

    def point_clearance(self, x: float, y: float) -> float:
        return max(0.0, dist(x, y, self.cx, self.cy) - self.r)


# ---------------------------------------------------------------------------
# Camera model (Intel D435 colour stream, 640x480, ~69.4 deg HFOV)
# ---------------------------------------------------------------------------
IMG_W = 640
IMG_H = 480
HFOV = math.radians(69.4)
FOCAL = (IMG_W * 0.5) / math.tan(HFOV * 0.5)   # ~ 460.9 px
CX = IMG_W * 0.5
CY = IMG_H * 0.5
CAM_HEIGHT = 1.20                              # camera height above floor
PERSON_H = 1.70
PERSON_W = 0.50
CAM_RANGE_MAX = 8.0


def project_person(rx: float, ry: float, rtheta: float,
                   px: float, py: float,
                   person_w: float = PERSON_W,
                   person_h: float = PERSON_H,
                   cam_height: float = CAM_HEIGHT) -> dict | None:
    """Project a person standing at (px,py) into the rover camera.

    Returns None when the person is behind the camera or outside the FOV.
    The bbox is clipped to the 640x480 frame, exactly like a detector would
    report it.  ``depth`` is distance along the optical axis.
    """
    dx, dy = px - rx, py - ry
    rng = math.hypot(dx, dy)
    if rng < 1e-6 or rng > CAM_RANGE_MAX:
        return None
    bearing = wrap(math.atan2(dy, dx) - rtheta)
    depth = rng * math.cos(bearing)
    if depth <= 0.10:
        return None
    half_w = math.degrees(math.atan2(person_w * 0.5, max(rng, 1e-3)))
    if abs(math.degrees(bearing)) > math.degrees(HFOV) * 0.5 + half_w:
        return None
    cx = CX - FOCAL * math.tan(bearing)
    half = FOCAL * (person_w * 0.5) / depth
    x1, x2 = cx - half, cx + half
    y1 = CY - FOCAL * (person_h - cam_height) / depth
    y2 = CY + FOCAL * cam_height / depth
    if x2 <= 1 or x1 >= IMG_W - 1:
        return None
    if y2 <= 1 or y1 >= IMG_H - 1:
        return None
    x1c = clamp(x1, 0.0, IMG_W)
    x2c = clamp(x2, 0.0, IMG_W)
    y1c = clamp(y1, 0.0, IMG_H)
    y2c = clamp(y2, 0.0, IMG_H)
    if x2c - x1c < 3 or y2c - y1c < 3:
        return None
    return {
        "bbox": [round(x1c, 1), round(y1c, 1), round(x2c, 1), round(y2c, 1)],
        "bbox_raw": [x1, y1, x2, y2],
        "bearing": bearing,
        "range": rng,
        "depth": depth,
        "width_px": x2c - x1c,
        "height_px": y2c - y1c,
        "center_px": ((x1c + x2c) * 0.5, (y1c + y2c) * 0.5),
    }


def bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def _ray_scene(ox, oy, theta, rel_angle, items):
    a = theta + rel_angle
    dx, dy = math.cos(a), math.sin(a)
    best = None
    for it in items:
        t = it.ray_distance(ox, oy, dx, dy)
        if t is not None and (best is None or t < best):
            best = t
    return best


def lidar_scan(world, t: float, n_beams: int = 360, rng=None,
               noise_base: float = 0.010, noise_rel: float = 0.002,
               range_min: float = 0.20, range_max: float = 8.0):
    """360-beam 2D LiDAR raycast against walls, active obstacles and legs.

    Returns a list of ranges (metres, 0.0 = no return).  Person legs are
    circles of radius 0.19 m; walls/obstacles only block when their
    ``blocks_lidar`` flag is set.
    """
    ox, oy, theta = world.rover.x, world.rover.y, world.rover.theta
    items = list(world.active_lidar_items(t))
    for p in world.persons:
        if p.active(t):
            items.append(Circle(p.x, p.y, 0.19, "legs"))
    ranges = []
    inc = TAU / n_beams
    for i in range(n_beams):
        rel = -math.pi + i * inc
        r = _ray_scene(ox, oy, theta, rel, items)
        if r is None or r > range_max:
            ranges.append(0.0)
            continue
        if rng is not None:
            r += rng.gauss(0.0, noise_base + noise_rel * r)
        ranges.append(round(clamp(r, range_min, range_max), 3))
    return ranges


def front_min(ranges, angle_min: float = -math.pi,
              half_sector_deg: float = 30.0) -> float | None:
    """Minimum range inside the front sector (policy's definition)."""
    if not ranges:
        return None
    n = len(ranges)
    inc = TAU / n
    best = None
    limit = math.radians(half_sector_deg)
    for i, r in enumerate(ranges):
        if r <= 0:
            continue
        a = wrap(angle_min + i * inc)
        if abs(a) <= limit:
            best = r if best is None else min(best, r)
    return best
