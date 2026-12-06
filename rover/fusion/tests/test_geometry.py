from __future__ import annotations

import math
import unittest

from fusion.geometry import (
    ScanView,
    associate_camera,
    bearing_from_px,
    cluster_scan,
    cluster_to_camera,
    ex_from_bearing,
    front_clearance,
    wrap180,
)
from tests.fakes import cluster_points, scan_payload


class GeometryTests(unittest.TestCase):
    def test_bearing_sign_and_ex(self):
        # Column right of centre -> positive bearing, positive ex (right).
        self.assertEqual(round(bearing_from_px(320, 640, 69.4), 3), 0.0)
        b = bearing_from_px(480, 640, 69.4)
        self.assertGreater(b, 15.0)
        self.assertAlmostEqual(ex_from_bearing(b, 69.4), 0.5, places=3)
        self.assertLess(bearing_from_px(100, 640, 69.4), 0.0)
        self.assertEqual(wrap180(190.0), -170.0)

    def test_cluster_segmentation_and_gap(self):
        pts = (cluster_points(-10, 1.6, width_deg=5)
               + cluster_points(12, 2.4, width_deg=5))
        scan = ScanView.from_payload(scan_payload(pts))
        clusters = cluster_scan(scan, gap_deg=5, min_points=3)
        self.assertEqual(len(clusters), 2)
        self.assertAlmostEqual(clusters[0].range_m, 1.6, places=2)
        self.assertAlmostEqual(clusters[1].range_m, 2.4, places=2)
        self.assertLess(clusters[0].raw_bearing_deg, clusters[1].raw_bearing_deg)

    def test_cluster_small_gap_merges(self):
        pts = (cluster_points(-10, 1.6, width_deg=4)
               + cluster_points(-3, 1.7, width_deg=4))
        scan = ScanView.from_payload(scan_payload(pts))
        clusters = cluster_scan(scan, gap_deg=5, min_points=3)
        self.assertEqual(len(clusters), 1)

    def test_cluster_seam_wrap(self):
        pts = [(-180, 1.0), (-179, 1.0), (-178, 1.0),
               (177, 1.0), (178, 1.0), (179, 1.0)]
        scan = ScanView.from_payload(scan_payload(pts))
        clusters = cluster_scan(scan, gap_deg=5, min_points=3)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0].points, 6)

    def test_association_angle_and_range_gate(self):
        cam_b = 0.0
        clusters = [{"bearing_deg": 0.0, "range_m": 1.6, "id": 1},
                    {"bearing_deg": 5.0, "range_m": 4.0, "id": 2}]
        hit = associate_camera(cam_b, 1.6, clusters, gate_deg=25, gate_m=1.2)
        self.assertEqual(hit["cluster"]["id"], 1)
        self.assertTrue(hit["range_gated"])

        # Inside the angle gate but outside the range gate -> no fusion.
        miss = associate_camera(cam_b, 1.6, [clusters[1]], gate_deg=25, gate_m=1.2)
        self.assertIsNone(miss["cluster"])
        self.assertEqual(miss["reason"], "range_gate")

        # Angle gate.
        miss2 = associate_camera(40.0, 1.6, clusters, gate_deg=25, gate_m=1.2)
        self.assertIsNone(miss2["cluster"])
        self.assertEqual(miss2["reason"], "angle_gate")

        # No depth: bearing-only association is allowed and flagged.
        hit2 = associate_camera(cam_b, None, [clusters[1]], gate_deg=25,
                                gate_m=1.2, use_range=True)
        self.assertIsNotNone(hit2["cluster"])
        self.assertFalse(hit2["range_gated"])

    def test_yaw_offset_and_translation(self):
        scan = ScanView.from_payload(scan_payload(cluster_points(-40, 1.6)))
        clusters = cluster_scan(scan, gap_deg=5, min_points=3)
        c = clusters[0]
        raw = cluster_to_camera(c, 0.0, [0, 0, 0], 69.4)
        self.assertAlmostEqual(raw["bearing_deg"], 40.0, places=1)
        yawed = cluster_to_camera(c, 40.0, [0, 0, 0], 69.4)
        self.assertAlmostEqual(yawed["bearing_deg"], 0.0, places=1)
        trans = cluster_to_camera(c, 40.0, [0.2, 0.0, 0.0], 69.4)
        self.assertGreater(trans["range_m"], yawed["range_m"])

    def test_front_clearance_sector_and_yaw(self):
        pts = cluster_points(0, 1.2, width_deg=8) + cluster_points(70, 3.0, width_deg=8)
        scan = ScanView.from_payload(scan_payload(pts))
        front, n = front_clearance(scan, 0.0, [0, 0, 0], half_angle_deg=30)
        self.assertIsNotNone(front)
        self.assertAlmostEqual(front, 1.2, places=2)
        self.assertGreater(n, 0)
        # Rotate the LiDAR 70 deg CCW: the near cluster leaves the front sector.
        front2, _ = front_clearance(scan, 70.0, [0, 0, 0], half_angle_deg=30)
        self.assertIsNone(front2)


if __name__ == "__main__":
    unittest.main()
