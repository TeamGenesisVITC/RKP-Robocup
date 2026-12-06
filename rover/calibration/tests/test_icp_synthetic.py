"""Tests for icp_calib.py: synthetic ICP validation plus guards."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CALIB = HERE.parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(HERE))

import icp_calib  # noqa: E402
from calib_common import BusyError  # noqa: E402
from mock_rig import MockRig  # noqa: E402

TOOL = CALIB / "icp_calib.py"


class IcpSyntheticTests(unittest.TestCase):
    def test_cli_synthetic_mode(self):
        proc = subprocess.run(
            [sys.executable, str(TOOL), "--synthetic", "--seed", "3",
             "--voxel", "0.06"],
            cwd=str(CALIB), capture_output=True, text=True, timeout=240)
        self.assertEqual(proc.returncode, 0,
                         msg=proc.stdout + proc.stderr)
        self.assertIn("3/3 synthetic cases passed", proc.stdout)
        self.assertEqual(proc.stdout.count("PASS"), 3)

    def test_optical_to_rover_convention(self):
        # Optical +Z (forward) must become rover +X (forward); optical +X
        # (right) must become rover -Y (right).
        forward = icp_calib.OPTICAL_TO_ROVER @ np.array([0.0, 0.0, 1.0])
        right = icp_calib.OPTICAL_TO_ROVER @ np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(forward, [1.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(right, [0.0, -1.0, 0.0], atol=1e-12)

    def test_shared_schema_matches_dashboard_contract(self):
        # Internal: camera is +2 deg left of LiDAR forward, so a target seen
        # at +9.5 deg in the LiDAR is at +2 deg in the camera (left+).
        # Dashboard: LiDAR angle a -> camera bearing -(a + yaw), right+.
        import math
        from calib_common import (shared_translation_from_cam_to_lidar,
                                  shared_yaw_from_cam_to_lidar)
        yaw_internal = 7.5
        shared = shared_yaw_from_cam_to_lidar(yaw_internal)
        self.assertAlmostEqual(shared, -7.5, places=9)
        a = math.radians(9.5)
        p = [math.cos(a), math.sin(a)]
        s, c = math.sin(math.radians(shared)), math.cos(math.radians(shared))
        x_cam = c * p[0] - s * p[1]
        y_cam = s * p[0] + c * p[1]
        bearing_right = math.degrees(math.atan2(-y_cam, x_cam))
        self.assertAlmostEqual(bearing_right, -2.0, places=6)

        R = icp_calib.rot_z(yaw_internal)
        t = [0.12, -0.05, 0.06]
        shared_t = shared_translation_from_cam_to_lidar(yaw_internal, t,
                                                        rotation=R)
        np.testing.assert_allclose(shared_t, -(R.T @ np.array(t)), atol=1e-12)

    def test_busy_device_guard_uses_app_status(self):
        with MockRig() as rig:
            with self.assertRaises(BusyError) as ctx:
                icp_calib.check_device_busy(rig.app_url, timeout=2.0)
        self.assertIn("busy", str(ctx.exception).lower())
        self.assertIn("Stop the 8099", str(ctx.exception))

    def test_validation_rejects_implausible_translation(self):
        opts = icp_calib.build_parser().parse_args([])
        base = {
            "yaw_cam_to_lidar_deg": 0.0,
            "yaw_offset_deg": 0.0,
            "pitch_deg": 0.0, "roll_deg": 0.0,
            "translation_cam_to_lidar_m": [5.0, 0.0, 0.0],
            "translation_m": [-5.0, 0.0, 0.0],
            "translation_norm_m": 5.0,
            "rotation_matrix": np.eye(3).tolist(), "tilt_deg": 0.0,
            "flatness": 0.5, "inliers": 1000, "inlier_ratio": 0.8,
            "residual_median_m": 0.02, "residual_rmse_m": 0.03,
            "coarse": [{"score": 0.1, "yaw": 0.0}],
        }
        reasons, _ = icp_calib.validate_result(base, opts)
        self.assertTrue(any("translation" in r for r in reasons))

    def test_validation_rejects_planar_and_high_residual(self):
        opts = icp_calib.build_parser().parse_args([])
        base = {
            "yaw_cam_to_lidar_deg": 0.0,
            "yaw_offset_deg": 0.0,
            "pitch_deg": 0.0, "roll_deg": 0.0,
            "translation_cam_to_lidar_m": [0.1, 0.0, 0.0],
            "translation_m": [-0.1, 0.0, 0.0],
            "translation_norm_m": 0.1,
            "rotation_matrix": np.eye(3).tolist(), "tilt_deg": 0.0,
            "flatness": 0.5, "inliers": 1000, "inlier_ratio": 0.8,
            "residual_median_m": 0.02, "residual_rmse_m": 0.03,
            "coarse": [{"score": 0.1, "yaw": 0.0}],
        }
        planar = dict(base, flatness=1e-5)
        reasons, _ = icp_calib.validate_result(planar, opts)
        self.assertTrue(any("degenerate" in r for r in reasons))

        noisy = dict(base, residual_median_m=0.5, residual_rmse_m=0.7)
        reasons, _ = icp_calib.validate_result(noisy, opts)
        self.assertTrue(any("residual" in r for r in reasons))


if __name__ == "__main__":
    unittest.main(verbosity=2)
