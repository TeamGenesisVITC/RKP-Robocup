"""Unit tests for the sensor simulator (no ML, no external services)."""

from __future__ import annotations

import math
import os
import sys
import time
import unittest

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)
sys.path.insert(0, SIM)

from simlib.geometry import (FOCAL, HFOV, IMG_H, IMG_W, PERSON_H, Rect,
                             front_min, lidar_scan, project_person)
from simlib.perception import SimCamera
from simlib.servers import Runtime, start_servers, stop_servers
from simlib.world import World, build_scenario


class TestProjection(unittest.TestCase):
    def test_center_distance_and_bbox_height(self):
        prj = project_person(0, 0, 0, 3.0, 0.0)
        self.assertIsNotNone(prj)
        self.assertAlmostEqual(prj["bbox"][0] + prj["bbox"][2], IMG_W, delta=2.0)
        expected_h = FOCAL * PERSON_H / 3.0
        self.assertAlmostEqual(prj["height_px"], expected_h, delta=2.0)
        self.assertAlmostEqual(prj["height_px"] / IMG_H, 0.544, delta=0.01)
        self.assertAlmostEqual(prj["range"], 3.0, places=6)
        # head is above the optical axis, feet below
        self.assertLess(prj["bbox"][1], IMG_H / 2)
        self.assertGreater(prj["bbox"][3], IMG_H / 2)

    def test_outside_fov_and_range(self):
        self.assertIsNone(project_person(0, 0, 0, 0.0, 3.0))      # 90 deg left
        self.assertIsNone(project_person(0, 0, 0, -3.0, 0.0))     # behind
        self.assertIsNone(project_person(0, 0, 0, 20.0, 0.0))     # too far

    def test_bearing_to_pixel(self):
        bearing = math.radians(15.0)
        d = 3.0
        px = d * math.cos(bearing)
        py = d * math.sin(bearing)
        prj = project_person(0, 0, 0, px, py)
        self.assertIsNotNone(prj)
        self.assertAlmostEqual(prj["bearing"], bearing, places=3)
        cx = (prj["bbox"][0] + prj["bbox"][2]) * 0.5
        # +y is camera-left, so a left bearing lands left of centre
        self.assertAlmostEqual(cx, IMG_W / 2 - FOCAL * math.tan(bearing), delta=1.5)

    def test_wider_than_hfov_edge(self):
        b = math.radians(HFOV / 2 * 180 / math.pi)  # sanity constant
        self.assertAlmostEqual(math.degrees(b), 34.7, delta=0.05)


class TestOcclusion(unittest.TestCase):
    def test_segment_rect(self):
        r = Rect(1.5, 0.0, 0.5, 0.5)
        self.assertTrue(r.segment_hits(0, 0, 3, 0))
        self.assertFalse(Rect(1.5, 2.0, 0.5, 0.5).segment_hits(0, 0, 3, 0))
        self.assertTrue(Rect(1.5, 1.0, 0.5, 0.5).segment_hits(0, 1.0, 3, 1.0))

    def test_camera_only_occluder(self):
        sc = build_scenario("camera_occlusion")
        w = World(sc)
        tg = w.target()
        # outside the panel window the target is visible
        w.t = 2.0
        w._update_people()
        self.assertTrue(w.camera_visible(tg, w.t))
        # during the panel window the camera is blocked ...
        w.t = 9.0
        w._update_people()
        self.assertFalse(w.camera_visible(tg, w.t))
        # ... but the LiDAR legs are still visible (panel blocks_camera only)
        ranges = lidar_scan(w, w.t, 360, rng=None)
        front = front_min(ranges)
        self.assertIsNotNone(front)
        self.assertGreater(front, 2.3)
        self.assertLess(front, 2.9)

    def test_lidar_blocked_by_low_crate(self):
        sc = build_scenario("obstacle_stop")
        w = World(sc)
        w.t = 14.0
        w.scene = None
        w._update_people()
        ranges = lidar_scan(w, w.t, 360, rng=None)
        front = front_min(ranges)
        self.assertIsNotNone(front)
        # crate near face at 4.20-0.25 = 3.95 m from the origin
        self.assertAlmostEqual(front, 3.95, delta=0.08)


class TestRaycast(unittest.TestCase):
    def test_360_rays_and_person_hit(self):
        sc = build_scenario("maintain_distance")
        w = World(sc)
        w.t = 0.0
        w._update_people()
        ranges = lidar_scan(w, 0.0, 360, rng=None)
        self.assertEqual(len(ranges), 360)
        self.assertTrue(all(r == 0.0 or r >= 0.20 for r in ranges))
        # person at x=3.0 -> front ray (index 180) hits legs at 3.0-0.19
        self.assertAlmostEqual(ranges[180], 2.81, delta=0.03)
        self.assertAlmostEqual(front_min(ranges), 2.81, delta=0.03)

    def test_ray_hits_wall(self):
        w = World(build_scenario("maintain_distance"))
        # room west wall at x=-4, so a 180 deg ray should be ~4 m
        ranges = lidar_scan(w, 0.0, 360, rng=None)
        self.assertAlmostEqual(ranges[0], 3.90, delta=0.10)

    def test_noise_is_bounded_and_seeded(self):
        import random
        w = World(build_scenario("maintain_distance"))
        a = lidar_scan(w, 0.0, 360, rng=random.Random(42))
        b = lidar_scan(w, 0.0, 360, rng=random.Random(42))
        c = lidar_scan(w, 0.0, 360, rng=random.Random(43))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertAlmostEqual(a[180], 2.81, delta=0.08)


class TestDutyMotion(unittest.TestCase):
    def _run(self, rover, l, r, seconds=1.0, start=0.0):
        t = start
        for _ in range(int(seconds * 40)):
            t += 1 / 40
            rover.set_drive(l, r, t)
            rover.step(1 / 40, t)
        return rover

    def test_forward(self):
        w = World(build_scenario("maintain_distance"))
        self._run(w.rover, 130, 130)
        self.assertGreater(w.rover.x, 0.38)
        self.assertLess(w.rover.x, 0.52)
        self.assertAlmostEqual(w.rover.y, 0.0, places=6)
        self.assertAlmostEqual(w.rover.theta, 0.0, places=6)

    def test_turn_in_place(self):
        w = World(build_scenario("maintain_distance"))
        self._run(w.rover, -130, 130)
        self.assertGreater(w.rover.theta, 0.75)
        self.assertLess(w.rover.theta, 1.0)
        self.assertLess(abs(w.rover.x), 0.02)

    def test_deadman_stops(self):
        w = World(build_scenario("maintain_distance"))
        r = w.rover
        r.set_drive(130, 130, 0.0)
        r.step(1 / 40, 0.025)
        self.assertGreater(r.v, 0.05)
        self._run(r, 130, 130, seconds=0.3, start=0.025)
        self.assertGreater(r.v, 0.3)
        t = 0.325
        for _ in range(80):
            t += 1 / 40
            r.step(1 / 40, t)
        self.assertEqual(r.l, 0.0)
        self.assertAlmostEqual(r.v, 0.0, places=6)

    def test_duty_clamped(self):
        w = World(build_scenario("maintain_distance"))
        w.rover.set_drive(9999, -9999, 0.0)
        self.assertEqual(w.rover.target_l, 130.0)
        self.assertEqual(w.rover.target_r, -130.0)

    def test_diff_signs(self):
        w = World(build_scenario("maintain_distance"))
        self._run(w.rover, 130, -130)
        self.assertLess(w.rover.theta, -0.75)   # right turn -> negative


class TestCameraApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = Runtime("maintain_distance", seed=3)
        cls.servers = start_servers(cls.runtime,
                                    {"camera": 0, "lidar": 0, "dashboard": 0})
        cls.cam = f"http://127.0.0.1:{cls.servers['camera']['port']}"
        cls.lid = f"http://127.0.0.1:{cls.servers['lidar']['port']}"
        cls.runtime.start()
        time.sleep(0.6)

    @classmethod
    def tearDownClass(cls):
        cls.runtime.stop()
        cls.runtime.join(2.0)
        stop_servers(cls.servers)

    def test_status_schema(self):
        s = requests.get(self.cam + "/api/status", timeout=2).json()
        self.assertTrue(s["ok"])
        self.assertEqual(s["source"]["kind"], "realsense")
        self.assertTrue(s["source"]["connected"])
        self.assertEqual(s["source"]["frame_size"], [640, 480])
        self.assertIn("spec", s["source"])
        self.assertEqual(s["pipeline"]["frame_size"], [640, 480])
        self.assertEqual(s["pipeline"]["detector"]["backend"], "sim")
        self.assertEqual(s["pipeline"]["tracker"], "sim-iou")
        self.assertIn("fps", s["pipeline"])
        self.assertIn(s["target"]["state"], ("none", "acquired", "lost"))
        for key in ("track_id", "bbox", "distance_m", "similarity", "lost_seconds"):
            self.assertIn(key, s["target"])
        self.assertGreaterEqual(len(s["detections"]), 1)
        d = s["detections"][0]
        for key in ("id", "bbox", "score", "confirmed", "fresh", "is_target"):
            self.assertIn(key, d)
        self.assertTrue(d["confirmed"])
        self.assertTrue(d["fresh"])
        self.assertIn("settings", s)
        self.assertIn("source", s)

    def test_enroll_and_drive(self):
        s = requests.get(self.cam + "/api/status", timeout=2).json()
        det = next(d for d in s["detections"] if d["confirmed"] and d["fresh"])
        r = requests.post(self.cam + "/api/enroll_track",
                          json={"id": det["id"]}, timeout=2).json()
        self.assertTrue(r["ok"])
        s2 = requests.get(self.cam + "/api/status", timeout=2).json()
        self.assertEqual(s2["target"]["state"], "acquired")
        self.assertEqual(s2["target"]["track_id"], det["id"])
        self.assertIsNotNone(s2["target"]["bbox"])
        self.assertIsNotNone(s2["target"]["distance_m"])
        dr = requests.get(self.cam + "/drive",
                          params={"l": 20, "r": -20}, timeout=2).json()
        self.assertTrue(dr["ok"])
        self.runtime.camera.target.clear()

    def test_frame_and_dashboard(self):
        jpg = requests.get(self.cam + "/api/frame.jpg", timeout=2)
        self.assertEqual(jpg.status_code, 200)
        self.assertEqual(jpg.headers["Content-Type"], "image/jpeg")
        self.assertGreater(len(jpg.content), 1000)
        ds = f"http://127.0.0.1:{self.servers['dashboard']['port']}"
        st = requests.get(ds + "/api/simstate", timeout=2).json()
        self.assertTrue(st["ok"])
        self.assertIn("gt", st)
        self.assertIn("lidar", st)
        self.assertIn("control", st)
        self.assertFalse(st["control"]["online"])
        page = requests.get(ds + "/", timeout=2)
        self.assertEqual(page.status_code, 200)
        self.assertIn("RKP sensor sim", page.text)
        cam = requests.get(ds + "/camera.jpg", timeout=2)
        self.assertEqual(cam.status_code, 200)
        self.assertGreater(len(cam.content), 1000)

    def test_lidar_scan_schema(self):
        j = requests.get(self.lid + "/api/scan", timeout=2).json()
        self.assertEqual(len(j["ranges"]), 360)
        self.assertAlmostEqual(j["angle_min"], -math.pi, places=6)
        self.assertAlmostEqual(j["angle_increment"], 2 * math.pi / 360, places=9)
        self.assertAlmostEqual(j["range_min"], 0.2)
        self.assertIn("seq", j)
        info = requests.get(self.lid + "/api/info", timeout=2).json()
        for key in ("seq", "points", "hz"):
            self.assertIn(key, info)
        frame = requests.get(self.lid + "/api/frame", timeout=2)
        self.assertEqual(frame.status_code, 200)
        self.assertEqual(len(frame.content) % 16, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

