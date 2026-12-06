#!/usr/bin/env python3
"""
lidar_live.py -- live bridge: stream the Unitree L2 point cloud to the browser.

It keeps the latest LiDAR frame and serves it (plus map_3d.html) over plain HTTP,
so map_3d.html's LIVE mode can poll it and render the cloud in 3D in real time.
No extra Python deps beyond the ROS stack (numpy); --mock needs only the stdlib.

Two ways to run
---------------
1) REAL data, on the Ubuntu + ROS 2 machine the L2 is wired to:

       source /opt/ros/lyrical/setup.bash
       ./lidar_run.sh                 # driver publishing /unilidar/cloud
       python3 lidar_live.py          # -> http://<this-ubuntu-ip>:8098/

   Then open the page in ANY browser on the same network (e.g. your Windows
   laptop) at  http://<ubuntu-ip>:8098/  and hit LIVE. That is real LiDAR data
   on the Windows page without WSL -- only the bridge needs ROS/the LiDAR.

2) MOCK (no ROS, no LiDAR) -- to test the stream->page pipeline on any machine:

       python lidar_live.py --mock    # -> http://localhost:8098/

Options
-------
   --topic /unilidar/cloud   ROS topic to stream (real mode)
   --port 8098               HTTP port
   --host 0.0.0.0            bind address (0.0.0.0 => reachable over the LAN)
   --decim 1                 keep 1/N points (thin very dense clouds)
   --level                   auto-level the cloud from the L2 IMU
   --calibrate 3             average stable IMU for 3 s, then freeze the leveling
   --level-live              do not freeze after calibration (comparison mode)
   --yaw 0                   extra heading rotation in degrees
   --sensor-height 1.1       LiDAR height above the floor (puts the floor at z=0)
   --mock                    synthetic moving scan, no ROS

Wire format served at /api/frame : raw little-endian float32, interleaved
[x, y, z, intensity] per point. /api/info returns JSON {seq, points, hz, ...}.
"""
import argparse
import json
import math
import os
import struct
import threading
import time
from array import array
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- shared latest-frame store ----------------------------------------------
class Frame:
    def __init__(self):
        self.lock = threading.Lock()
        self.buf = b""          # float32 xyzi * N, little-endian
        self.count = 0
        self.seq = 0
        self.hz = 0.0
        self._last_t = 0.0
        self.source = "(waiting)"

    def set(self, buf, count):
        now = time.time()
        with self.lock:
            if self._last_t:
                dt = now - self._last_t
                if dt > 0:
                    inst = 1.0 / dt
                    self.hz = inst if self.hz == 0 else 0.8 * self.hz + 0.2 * inst
            self._last_t = now
            self.buf = buf
            self.count = count
            self.seq += 1

    def snapshot(self):
        with self.lock:
            return self.buf, self.count, self.seq, self.hz

FRAME = Frame()
LEVEL = None                    # active Leveler, exposed to /api/yaw


# ---- IMU leveling -------------------------------------------------------------
# The L2 reports gravity in its own frame in every IMU packet (type 104). That
# lets us rotate the cloud upright even when the unit is mounted sideways or
# upside-down, and lets us put the floor at z = 0 for navigation.
class Leveler:
    """Compute one upright rotation from stable IMU samples.

    With ``calibrate_s > 0`` the leveler averages accepted gravity samples for
    that many seconds, computes the rotation once, then (by default) freezes it
    so mast vibration cannot keep wobbling the cloud.  ``freeze=False`` keeps
    the old live EMA behaviour for comparison.

    With ``calibrate_s == 0`` the original live behaviour is preserved: a short
    EMA is rebuilt every 25 accepted samples.  ``feed_accel`` is the testable
    core; ``update_imu`` only unpacks the L2 packet.
    """

    MIN_CALIBRATION_SAMPLES = 10

    def __init__(self, enabled=False, yaw_deg=0.0, sensor_height=0.0,
                 calibrate_s=0.0, freeze=True, log=print, clock=time.monotonic):
        self.enabled = enabled
        self.yaw = math.radians(yaw_deg)
        self.sensor_height = sensor_height
        self.calibrate_s = max(0.0, float(calibrate_s or 0.0))
        self.freeze = bool(freeze)
        self.acc = None
        self.samples = 0
        self.R = None
        self.calibrated = False
        self.frozen = False
        self.roll_deg = None
        self.pitch_deg = None
        self.calibration_samples = 0
        self._sum = [0.0, 0.0, 0.0]
        self._count = 0
        self._t0 = None
        self._live_acc = None
        self._live_samples = 0
        self._log = log or (lambda *_a, **_k: None)
        self._clock = clock

    @property
    def ready(self):
        return self.R is not None

    def info(self):
        return {
            "ready": self.ready,
            "calibrated": self.calibrated,
            "frozen": self.frozen,
            "calibrate_s": self.calibrate_s,
            "samples": self.calibration_samples or self.samples,
            "roll_deg": round(self.roll_deg, 2) if self.roll_deg is not None else None,
            "pitch_deg": round(self.pitch_deg, 2) if self.pitch_deg is not None else None,
        }

    def update_imu(self, d):
        if not self.enabled or self.frozen or len(d) < 68:
            return
        ax, ay, az = struct.unpack_from("<3f", d, 56)
        gx, gy, gz = struct.unpack_from("<3f", d, 44)
        self.feed_accel(ax, ay, az, gx, gy, gz)

    def feed_accel(self, ax, ay, az, gx=0.0, gy=0.0, gz=0.0, now=None):
        """Accept/reject one IMU sample; returns True when it was used."""
        if not self.enabled or self.frozen:
            return False
        n = math.sqrt(ax * ax + ay * ay + az * az)
        if not (9.2 <= n <= 10.5):          # ignore bumps / free fall
            return False
        if abs(gx) + abs(gy) + abs(gz) > 0.25:
            return False
        now = self._clock() if now is None else now

        if self.calibrate_s > 0 and not self.calibrated:
            if self._t0 is None:
                self._t0 = now
            self._sum[0] += ax
            self._sum[1] += ay
            self._sum[2] += az
            self._count += 1
            if now - self._t0 >= self.calibrate_s and self._count >= self.MIN_CALIBRATION_SAMPLES:
                self._finish_calibration()
            return True

        self._live_update(ax, ay, az)
        return True

    def _live_update(self, ax, ay, az):
        if self._live_acc is None:
            self._live_acc = [ax, ay, az]
        else:
            a = 0.05
            self._live_acc[0] += a * (ax - self._live_acc[0])
            self._live_acc[1] += a * (ay - self._live_acc[1])
            self._live_acc[2] += a * (az - self._live_acc[2])
        self.samples += 1
        self._live_samples += 1
        if self._live_samples >= 25:       # ~0.1 s of IMU at 250 Hz
            self._live_samples = 0
            self._set_acc(self._live_acc)

    def _finish_calibration(self):
        mean = [v / self._count for v in self._sum]
        self.calibration_samples = self._count
        self._set_acc(mean)
        self.calibrated = True
        self._live_acc = list(mean)
        self._live_samples = 0
        msg = (f"lidar_live: calibration complete - roll {self.roll_deg:.2f} deg, "
               f"pitch {self.pitch_deg:.2f} deg ({self.calibration_samples} stable samples)")
        if self.freeze:
            self.frozen = True
            msg += "; leveling frozen"
        else:
            msg += "; live leveling enabled"
        self._log(msg)

    def _set_acc(self, acc):
        self.acc = [float(acc[0]), float(acc[1]), float(acc[2])]
        self._rebuild()

    def _rebuild(self):
        ax, ay, az = self.acc
        n = math.sqrt(ax * ax + ay * ay + az * az)
        ux, uy, uz = ax / n, ay / n, az / n     # world-up expressed in the L2 frame
        self.roll_deg = math.degrees(math.atan2(ay, az)) if (ay or az) else 0.0
        self.pitch_deg = math.degrees(math.atan2(-ax, math.hypot(ay, az)))
        # Rotate u -> +Z (Rodrigues), then rotate about Z for heading.
        vx, vy, vz = uy, -ux, 0.0
        c = uz
        s2 = vx * vx + vy * vy
        if s2 < 1e-12:
            Rl = [[1, 0, 0], [0, 1, 0], [0, 0, 1.0 if c >= 0 else -1.0]]
        else:
            k = (1.0 - c) / s2
            K = [[0, -vz, vy], [vz, 0, -vx], [-vy, vx, 0]]
            K2 = [[sum(K[i][m] * K[m][j] for m in range(3)) for j in range(3)] for i in range(3)]
            Rl = [[(1.0 if i == j else 0.0) + K[i][j] + k * K2[i][j] for j in range(3)] for i in range(3)]
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        Rz = [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]
        self.R = [[sum(Rz[i][m] * Rl[m][j] for m in range(3)) for j in range(3)] for i in range(3)]

    def set_yaw(self, yaw_deg):
        """Change the heading offset live (degrees; + = counter-clockwise/left)."""
        self.yaw = math.radians(float(yaw_deg))
        if self.acc is not None:
            self._rebuild()
        return math.degrees(self.yaw)

    def recalibrate(self, seconds=None):
        """Forget the frozen leveling and average a fresh IMU window."""
        if seconds is not None:
            self.calibrate_s = max(0.0, float(seconds))
        self.enabled = True
        self.acc = None
        self.R = None
        self.calibrated = False
        self.frozen = False
        self.samples = 0
        self.calibration_samples = 0
        self._sum = [0.0, 0.0, 0.0]
        self._count = 0
        self._t0 = None
        self._live_acc = None
        self._live_samples = 0

    def apply(self, x, y, z):
        R = self.R
        return (R[0][0] * x + R[0][1] * y + R[0][2] * z,
                R[1][0] * x + R[1][1] * y + R[1][2] * z,
                R[2][0] * x + R[2][1] * y + R[2][2] * z + self.sensor_height)


CFG = {"leveled": False, "z_min": -0.2, "z_max": 2.0, "max_range": 12.0,
       "calibrated": False, "level_frozen": False,
       "roll_deg": None, "pitch_deg": None, "yaw_deg": 0.0}


# ---- MOCK producer: a synthetic moving scan (no ROS) -------------------------
def mock_loop(decim=1):
    import random
    FRAME.source = "mock (synthetic moving scan)"
    X0, X1, Y0, Y1, H = -4.0, 4.0, -3.0, 3.0, 2.6
    t = 0.0
    while True:
        t += 0.09
        vals = array("f")
        px, py = 2.0 * math.cos(t * 0.6), 1.3 * math.sin(t * 0.5)  # a moving object
        n = 0

        def add(x, y, z, i):
            nonlocal n
            if decim > 1 and (n % decim):
                n += 1
                return
            vals.extend((x, y, z, i))
            n += 1

        for _ in range(1500):
            add(random.uniform(X0, X1), random.uniform(Y0, Y1),
                random.uniform(-0.01, 0.03), random.uniform(40, 90))
        for _ in range(3200):
            side = random.randint(0, 3)
            z = random.uniform(0, H)
            if side == 0:   add(X0, random.uniform(Y0, Y1), z, random.uniform(90, 200))
            elif side == 1: add(X1, random.uniform(Y0, Y1), z, random.uniform(90, 200))
            elif side == 2: add(random.uniform(X0, X1), Y0, z, random.uniform(90, 200))
            else:           add(random.uniform(X0, X1), Y1, z, random.uniform(90, 200))
        for _ in range(700):   # moving object (shows it's live)
            a = random.uniform(0, 6.283)
            r = random.uniform(0, 0.35)
            add(px + r * math.cos(a), py + r * math.sin(a),
                random.uniform(0.2, 1.4), 255)
        FRAME.set(vals.tobytes(), n)
        time.sleep(0.083)      # ~12 Hz, like the L2


# ---- REAL producer: subscribe to the ROS 2 PointCloud2 topic -----------------
def ros_loop(topic, decim):
    import numpy as np
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import PointCloud2

    _NP = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16,
           5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64}

    def decode(msg):
        off = {f.name: (f.offset, f.datatype) for f in msg.fields}
        if not all(k in off for k in ("x", "y", "z")):
            return None
        raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        nn = msg.width * msg.height
        raw = raw.reshape(nn, msg.point_step)

        def col(name):
            o, dt = off[name]
            npdt = _NP[dt]
            c = raw[:, o:o + np.dtype(npdt).itemsize].copy()
            return c.view(npdt).reshape(-1).astype(np.float32)

        x, y, z = col("x"), col("y"), col("z")
        inten = col("intensity") if "intensity" in off else np.zeros(nn, np.float32)
        m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & ((np.abs(x) + np.abs(y) + np.abs(z)) > 0)
        x, y, z, inten = x[m], y[m], z[m], inten[m]
        if decim > 1:
            x, y, z, inten = x[::decim], y[::decim], z[::decim], inten[::decim]
        out = np.empty((x.size, 4), np.float32)
        out[:, 0], out[:, 1], out[:, 2], out[:, 3] = x, y, z, inten
        return out.astype("<f4", copy=False)

    class Bridge(Node):
        def __init__(self):
            super().__init__("lidar_live_bridge")
            qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST)
            self.create_subscription(PointCloud2, topic, self.cb, qos)
            self.get_logger().info("lidar_live: streaming %s -> HTTP" % topic)

        def cb(self, msg):
            arr = decode(msg)
            if arr is None or arr.shape[0] == 0:
                return
            FRAME.set(arr.tobytes(), arr.shape[0])

    FRAME.source = "ROS 2 topic " + topic
    rclpy.init()
    node = Bridge()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


# ---- NATIVE UDP producer: decode the L2 stream directly (Windows, no ROS) ----
# Ported from unilidar_sdk2 unitree_lidar_protocol.h + unitree_lidar_utilities.h
# (parseFromPacketToPointCloud). The L2 sends one LidarPointDataPacket per UDP
# datagram to <user_ip>:<user_port>; type 102 carries 3D points.
HDR = b"\x55\xAA\x05\x0A"
PKT_POINT = 102

# absolute byte offsets inside the datagram (little-endian, no struct padding)
# header(12) info(16) state(36) calib(32) lineinfo(36) ranges[300]u16 intens[300]u8 tail(12)
_O_TYPE = 4
_O_CALIB = 64        # 8 floats: a_axis, b_axis, theta_bias, alpha_bias, beta, xi, range_bias, range_scale
_O_LINE = 96         # 8 floats: com_h_start, com_h_step, scan_period, rmin, rmax, angle_min, angle_inc, time_inc
_O_PNUM = 128        # uint32 point_num
_O_RANGES = 132      # 300 x uint16  (mm)
_O_INTENS = 732      # 300 x uint8

def decode_point_packet(buf):
    """Return list of (x, y, z, intensity) from a type-102 LidarPointDataPacket."""
    if len(buf) < 1032 or buf[0:4] != HDR:
        return None
    if struct.unpack_from("<I", buf, _O_TYPE)[0] != PKT_POINT:
        return None
    (a_axis, b_axis, theta_bias, alpha_bias, beta, xi,
     range_bias, range_scale) = struct.unpack_from("<8f", buf, _O_CALIB)
    (com_h_start, com_h_step, scan_period, rmin, rmax,
     angle_min, angle_inc, time_inc) = struct.unpack_from("<8f", buf, _O_LINE)
    point_num = struct.unpack_from("<I", buf, _O_PNUM)[0]
    n = point_num if point_num < 300 else 300
    ranges = struct.unpack_from("<300H", buf, _O_RANGES)
    intens = struct.unpack_from("<300B", buf, _O_INTENS)

    sin_beta, cos_beta = math.sin(beta), math.cos(beta)
    sin_xi, cos_xi = math.sin(xi), math.cos(xi)
    cbsx, sbcx = cos_beta * sin_xi, sin_beta * cos_xi
    sbsx, cbcx = sin_beta * sin_xi, cos_beta * cos_xi

    alpha = angle_min + alpha_bias
    theta = com_h_start + theta_bias
    sin, cos = math.sin, math.cos
    out = []
    for j in range(n):
        r = ranges[j]
        if r >= 1:
            rf = range_scale * (r + range_bias)
            if rmin <= rf <= rmax:
                sa, ca = sin(alpha), cos(alpha)
                st, ct = sin(theta), cos(theta)
                A = (-cbsx + sbcx * sa) * rf + b_axis
                B = ca * cos_xi * rf
                C = (sbsx + cbcx * sa) * rf
                out.append((ct * A - st * B, st * A + ct * B, C + a_axis, float(intens[j])))
        alpha += angle_inc
        theta += com_h_step
    return out


def udp_loop(local_ip, local_port, opts):
    import socket
    FRAME.source = f"L2 UDP direct {local_ip}:{local_port} (no ROS)"
    level_enabled = bool(opts.level or opts.calibrate > 0)
    level = Leveler(level_enabled, opts.yaw, opts.sensor_height,
                    calibrate_s=opts.calibrate, freeze=not opts.level_live)
    global LEVEL
    LEVEL = level
    CFG["leveled"] = level_enabled
    CFG.update(calibrated=False, level_frozen=False, roll_deg=None, pitch_deg=None,
               yaw_deg=opts.yaw)
    CFG["z_min"], CFG["z_max"] = opts.z_min, opts.z_max
    CFG["max_range"] = opts.max_range
    rmin2, rmax2 = opts.min_range ** 2, opts.max_range ** 2
    zmin, zmax = opts.z_min, opts.z_max

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
    try:
        # Wildcard bind: also receives broadcast/multicast and survives the wired
        # link going down and back up after the bridge was started.
        s.bind(("", local_port))
    except OSError:
        s.bind((local_ip, local_port))   # fall back to the configured host IP
    s.settimeout(1.0)
    print(f"lidar_live: listening for L2 point packets on 0.0.0.0:{local_port} "
          f"(host {local_ip}) ...")
    if level_enabled:
        if opts.calibrate > 0:
            print(f"lidar_live: auto-leveling: collecting stable IMU for "
                  f"{opts.calibrate:g}s (freeze={'off' if opts.level_live else 'on'})")
        else:
            print("lidar_live: auto-leveling from the L2 IMU (waiting for the first packets)")
    accum = array("f")
    npts = 0
    t_flush = time.time()
    t_wait = None                      # armed on the first packet, not at startup
    while True:
        try:
            data, _ = s.recvfrom(65535)
        except socket.timeout:
            continue
        if t_wait is None:
            t_wait = time.time()       # link may come up after the bridge started
        if len(data) >= 8 and struct.unpack_from("<I", data, 4)[0] == 104:
            level.update_imu(data)
            if level.ready:
                info = level.info()
                CFG.update(calibrated=info["calibrated"], level_frozen=info["frozen"],
                           roll_deg=info["roll_deg"], pitch_deg=info["pitch_deg"])
            continue
        if level.enabled and not level.ready:
            wait_limit = (opts.calibrate + 5.0) if opts.calibrate > 0 else 3.0
            if time.time() - t_wait > wait_limit:
                print("lidar_live: no stable IMU data, continuing without leveling")
                opts.level = False
                level.enabled = False
                CFG["leveled"] = False
            else:
                continue                    # hold frames until we know "up"
        pts = decode_point_packet(data)
        if pts:
            for x, y, z, inten in pts:
                if level.ready:
                    x, y, z = level.apply(x, y, z)
                if z < zmin or z > zmax:
                    continue
                d2 = x * x + y * y + z * z
                if d2 < rmin2 or d2 > rmax2:
                    continue
                accum.extend((x, y, z, inten))
                npts += 1
        now = time.time()
        if now - t_flush >= 0.08 and npts:          # ~12 Hz frames
            FRAME.set(accum.tobytes(), npts)
            accum = array("f")
            npts = 0
            t_flush = now


# ---- 2D navigation scan ------------------------------------------------------
# Cheap polar projection of the current frame. The page merges several frames
# into a full 360 deg scan; Nav2 gets the same thing from l2_ros2_nav.py.
def scan_json(nbins=360):
    buf, count, seq, _ = FRAME.snapshot()
    ranges = [0.0] * nbins
    inv = nbins / (2.0 * math.pi)
    mv = memoryview(buf).cast("f")
    vals = ranges
    for k in range(0, len(mv), 4):
        x = mv[k]
        y = mv[k + 1]
        r = math.sqrt(x * x + y * y)
        if r < 0.05:
            continue
        b = int((math.atan2(y, x) + math.pi) * inv) % nbins
        if vals[b] == 0.0 or r < vals[b]:
            vals[b] = r
    return json.dumps({
        "seq": seq,
        "angle_min": -math.pi,
        "angle_increment": 2.0 * math.pi / nbins,
        "range_min": 0.05,
        "range_max": CFG["max_range"],
        "z_min": CFG["z_min"],
        "z_max": CFG["z_max"],
        "ranges": [round(v, 3) for v in ranges],
    }).encode()


# ---- HTTP server -------------------------------------------------------------
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _hdr(self, code, ctype, length):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html", "/map_3d.html"):
            try:
                with open(os.path.join(HERE, "map_3d.html"), "rb") as f:
                    body = f.read()
                self._hdr(200, "text/html; charset=utf-8", len(body))
                self.wfile.write(body)
            except OSError:
                self._hdr(404, "text/plain", 0)
        elif path == "/api/info":
            _, count, seq, hz = FRAME.snapshot()
            body = json.dumps({"seq": seq, "points": count, "hz": round(hz, 1),
                               "source": FRAME.source, "leveled": CFG["leveled"],
                               "calibrated": CFG["calibrated"],
                               "level_frozen": CFG["level_frozen"],
                               "roll_deg": CFG["roll_deg"], "pitch_deg": CFG["pitch_deg"],
                               "yaw_deg": CFG["yaw_deg"],
                               "z_min": CFG["z_min"], "z_max": CFG["z_max"],
                               "max_range": CFG["max_range"]}).encode()
            self._hdr(200, "application/json", len(body))
            self.wfile.write(body)
        elif path == "/api/yaw":
            q = parse_qs(urlparse(self.path).query)
            lev = LEVEL
            if lev is not None and ("deg" in q or "delta" in q):
                try:
                    deg = (float(q["deg"][0]) if "deg" in q
                           else math.degrees(lev.yaw) + float(q["delta"][0]))
                    CFG["yaw_deg"] = round(lev.set_yaw(deg), 2)
                except (TypeError, ValueError):
                    pass
            body = json.dumps({"yaw_deg": CFG["yaw_deg"]}).encode()
            self._hdr(200, "application/json", len(body))
            self.wfile.write(body)
        elif path == "/api/calibrate":
            lev = LEVEL
            secs = 3.0
            if lev is not None:
                q = parse_qs(urlparse(self.path).query)
                try:
                    secs = float(q["seconds"][0]) if "seconds" in q else 3.0
                except (TypeError, ValueError):
                    secs = 3.0
                lev.recalibrate(secs)
                CFG.update(calibrated=False, level_frozen=False,
                           roll_deg=None, pitch_deg=None)
            body = json.dumps({"calibrating": lev is not None,
                               "seconds": secs}).encode()
            self._hdr(200, "application/json", len(body))
            self.wfile.write(body)
        elif path == "/api/scan":
            body = scan_json()
            self._hdr(200, "application/json", len(body))
            self.wfile.write(body)
        elif path == "/api/frame":
            buf, count, seq, _ = FRAME.snapshot()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(buf)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Seq", str(seq))
            self.send_header("X-Count", str(count))
            self.end_headers()
            self.wfile.write(buf)
        else:
            self._hdr(404, "text/plain", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default="/unilidar/cloud")
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--decim", type=int, default=1)
    ap.add_argument("--mock", action="store_true", help="synthetic scan, no ROS")
    ap.add_argument("--udp", action="store_true",
                    help="decode the L2 UDP stream directly (Windows-native, no ROS)")
    ap.add_argument("--local-ip", default="192.168.1.2", help="this PC's IP the L2 sends to")
    ap.add_argument("--local-port", type=int, default=6201, help="UDP port the L2 sends to")
    ap.add_argument("--level", action="store_true",
                    help="auto-level from the L2 IMU (use when the LiDAR is mounted sideways)")
    ap.add_argument("--calibrate", type=float, default=0.0, metavar="SECONDS",
                    help="average stable IMU for SECONDS, compute leveling once, then freeze "
                         "(default 0 = legacy live updates; implies --level)")
    ap.add_argument("--level-live", action="store_true",
                    help="do not freeze after calibration; keep updating from every IMU packet")
    ap.add_argument("--yaw", type=float, default=0.0,
                    help="extra heading rotation about world Z, degrees (forward alignment)")
    ap.add_argument("--sensor-height", type=float, default=1.1,
                    help="LiDAR height above the floor in metres; puts the floor at z=0")
    ap.add_argument("--min-range", type=float, default=0.2)
    ap.add_argument("--max-range", type=float, default=12.0)
    ap.add_argument("--z-min", type=float, default=-0.2,
                    help="keep points above this height (m, floor-relative)")
    ap.add_argument("--z-max", type=float, default=2.0,
                    help="keep points below this height (m, floor-relative)")
    args = ap.parse_args()

    if args.mock:
        target, tkw = mock_loop, (args.decim,)
    elif args.udp:
        target, tkw = udp_loop, (args.local_ip, args.local_port, args)
    else:
        target, tkw = ros_loop, (args.topic, args.decim)
    threading.Thread(target=target, args=tkw, daemon=True).start()

    srv = ThreadingHTTPServer((args.host, args.port), H)
    mode = "MOCK" if args.mock else ("L2-UDP" if args.udp else "ROS " + args.topic)
    if args.mock:
        CFG.update(leveled=False, z_min=args.z_min, z_max=args.z_max, max_range=args.max_range)
    print(f"lidar_live [{mode}] -> http://localhost:{args.port}/   (LAN: http://<this-ip>:{args.port}/)")
    if args.udp:
        print(f"  level={args.level or args.calibrate > 0} calibrate={args.calibrate:g}s"
              f" live={args.level_live} yaw={args.yaw} sensor_height={args.sensor_height}"
              f" z=[{args.z_min},{args.z_max}] max_range={args.max_range}")
    print("open the page and click LIVE.  Ctrl-C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
