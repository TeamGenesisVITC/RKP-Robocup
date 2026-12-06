from __future__ import annotations

import tempfile
import unittest

from fusion.engine import FusionConfig
from tests.fakes import (
    camera_payload,
    cluster_points,
    info_payload,
    make_engine,
    scan_payload,
)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.engine = make_engine(self.tmp.name,
                                  cfg=FusionConfig(bbox_k=1.1, stale_after_s=0.5))

    def tearDown(self):
        self.tmp.cleanup()

    def feed(self, now, cam=None, points=None, t=None):
        if cam is not None:
            self.engine.ingest_camera(cam, t=now if t is None else t)
        if points is not None:
            self.engine.ingest_lidar(scan_payload(points), info_payload(),
                                     t=now if t is None else t)
        return self.engine.tick(now=now)

    def test_camera_lidar_association(self):
        cam = camera_payload(distance=1.6)
        st = self.feed(0.0, cam, cluster_points(0, 1.6))
        self.assertEqual(st["fusion"]["state"], "CAMERA+LIDAR")
        self.assertTrue(st["fusion"]["valid"])
        self.assertEqual(st["fusion"]["track_id"], 7)
        self.assertAlmostEqual(st["fusion"]["distance_m"], 1.6, places=2)
        self.assertIsNotNone(st["fusion"]["target_cluster_id"])
        self.assertTrue(st["fusion"]["association"]["range_gated"])

    def test_range_gate_rejects_far_cluster(self):
        st = self.feed(0.0, camera_payload(distance=1.6), cluster_points(0, 3.5))
        self.assertEqual(st["fusion"]["state"], "CAMERA")
        self.assertIsNone(st["fusion"]["target_cluster_id"])

    def test_angle_gate_rejects_off_axis_cluster(self):
        # Raw LiDAR +40 deg is camera bearing -40 deg; outside the 25 deg gate.
        st = self.feed(0.0, camera_payload(distance=1.6), cluster_points(40, 1.6))
        self.assertEqual(st["fusion"]["state"], "CAMERA")

    def test_yaw_offset_hot_reload(self):
        scan_pts = cluster_points(-40, 1.6)
        st = self.feed(0.0, camera_payload(distance=1.6), scan_pts)
        self.assertEqual(st["fusion"]["state"], "CAMERA")
        self.assertEqual(st["extrinsics"]["yaw_offset_deg"], 0.0)

        written = self.engine.extrinsics.write(yaw_offset_deg=40.0)
        self.assertEqual(written["yaw_offset_deg"], 40.0)
        st = self.feed(0.1, camera_payload(distance=1.6), scan_pts)
        self.assertEqual(st["fusion"]["state"], "CAMERA+LIDAR")
        self.assertEqual(st["extrinsics"]["yaw_offset_deg"], 40.0)

    def test_occlusion_fallback_then_lost_and_search(self):
        cam = camera_payload(distance=1.6)
        st = self.feed(0.0, cam, cluster_points(0, 1.6))
        self.assertEqual(st["fusion"]["state"], "CAMERA+LIDAR")

        lost_cam = camera_payload(state="lost", track_id=7, distance=None)
        st = self.feed(0.1, lost_cam, cluster_points(0, 1.6))
        self.assertEqual(st["fusion"]["state"], "LIDAR_ONLY")
        self.assertTrue(st["fusion"]["valid"])
        self.assertTrue(st["control"]["has_track"])
        self.assertAlmostEqual(st["fusion"]["distance_m"], 1.6, places=2)

        # The LiDAR cluster moves; the LIDAR_ONLY track follows it.
        st = self.feed(0.5, lost_cam, cluster_points(10, 1.4))
        self.assertEqual(st["fusion"]["state"], "LIDAR_ONLY")
        self.assertAlmostEqual(st["fusion"]["bearing_deg"], -10.0, delta=1.0)
        self.assertLess(st["fusion"]["distance_m"], 1.6)

        # Camera sighting was at t=0; 3 s timeout elapsed.
        st = self.feed(3.2, lost_cam, cluster_points(10, 1.4))
        self.assertEqual(st["fusion"]["state"], "LOST")
        self.assertFalse(st["control"]["has_track"])

        # Lost long enough -> approved policy SEARCH spin.
        st = self.feed(3.7, lost_cam, cluster_points(10, 1.4))
        self.assertEqual(st["fusion"]["state"], "LOST")
        self.assertEqual(st["control"]["command"], "SEARCH")

    def test_no_camera_is_lidar_only_display_but_lost(self):
        st = self.feed(0.0, camera_payload(state="none", track_id=None),
                       cluster_points(0, 1.6))
        self.assertEqual(st["fusion"]["state"], "LOST")
        self.assertFalse(st["fusion"]["has_track"])
        self.assertEqual(st["control"]["command"], "STOP")
        self.assertGreater(len(st["lidar"]["clusters"]), 0)
        self.assertIsNotNone(st["lidar"]["scan"])
        self.assertGreater(len(st["lidar"]["scan"]["ranges"]), 300)

    def test_camera_freshness_prevents_stale_target(self):
        st = self.feed(0.0, camera_payload(distance=1.6), [])
        self.assertEqual(st["fusion"]["state"], "CAMERA")
        # No new camera snapshot for 2 s: stale, so the target cannot drive.
        st = self.engine.tick(now=2.0)
        self.assertFalse(st["camera"]["fresh"])
        self.assertEqual(st["fusion"]["state"], "LOST")
        self.assertFalse(st["control"]["has_track"])


if __name__ == "__main__":
    unittest.main()
