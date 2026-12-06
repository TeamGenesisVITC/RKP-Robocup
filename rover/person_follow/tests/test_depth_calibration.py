"""Depth sampling, missing-RealSense and IMU calibration tests (no hardware)."""

from __future__ import annotations

import importlib.util
import struct
import unittest
from unittest import mock

import numpy as np

try:
    from _helpers import ROOT
except ImportError:  # ``python -m unittest tests.test_depth_calibration``
    from tests._helpers import ROOT

from person_follow.config import Config
from person_follow.depth import sample_depth_bbox, sample_depth_for_bbox
from person_follow.sources import RealSenseSource, build_source
from person_follow.types import Detection


def _load_lidar_live():
    path = ROOT.parent / "L2_live_viewer" / "L2_live_viewer" / "lidar_live.py"
    spec = importlib.util.spec_from_file_location("lidar_live_under_test", path)
    if spec is None or spec.loader is None:
        raise unittest.SkipTest(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeRealSenseNoDevice:
    """Minimal pyrealsense2 stand-in that enumerates zero devices."""

    class camera_info:
        name = "name"
        serial_number = "serial_number"

    class context:
        def query_devices(self):
            return []


class DepthSamplingTests(unittest.TestCase):
    def test_median_ignores_zero_and_nan(self):
        depth = np.zeros((48, 64), dtype=np.float32)
        depth[10:30, 10:30] = 2.5
        depth[15:20, 15:20] = 0.0          # RealSense "no reading"
        depth[20:22, 20:22] = np.nan       # unprojectable
        bbox = Detection(8, 8, 32, 32)

        result = sample_depth_bbox(depth, bbox, min_valid_pixels=5)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["distance_m"], 2.5, places=3)
        self.assertEqual(result["valid_pixels"], 400 - 25 - 4)
        self.assertEqual(result["roi"], [8, 8, 32, 32])
        self.assertGreater(result["coverage"], 0.5)

    def test_empty_region_and_missing_depth_are_fail_soft(self):
        self.assertIsNone(sample_depth_bbox(None, Detection(0, 0, 10, 10)))
        empty = np.zeros((20, 20), dtype=np.float32)
        result = sample_depth_bbox(empty, Detection(2, 2, 18, 18))
        self.assertIsNotNone(result)
        self.assertIsNone(result["distance_m"])
        self.assertEqual(result["valid_pixels"], 0)

    def test_processing_bbox_is_scaled_to_depth_resolution(self):
        depth = np.full((720, 1280), 3.2, dtype=np.float32)
        # Processing frame is 640x360; the depth map is full 1280x720.
        result = sample_depth_for_bbox(depth, Detection(100, 50, 200, 150),
                                       frame_size=(640, 360))
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["distance_m"], 3.2, places=3)
        self.assertEqual(result["roi"], [200, 100, 400, 300])


class RealSenseMissingDeviceTests(unittest.TestCase):
    def test_no_device_reports_clear_error(self):
        source = RealSenseSource(rs_module=_FakeRealSenseNoDevice())
        try:
            status = source.status()
            self.assertFalse(status["connected"])
            self.assertEqual(status["device_count"], 0)
            self.assertIn("no RealSense device", status["last_error"])
            self.assertIsNone(source.read_packet())
        finally:
            source.close()

    def test_build_source_fails_soft_when_device_missing(self):
        cfg = Config(source_kind="realsense")
        with mock.patch("person_follow.sources._import_realsense",
                        return_value=_FakeRealSenseNoDevice()):
            source = build_source(cfg)
        try:
            status = source.status()
            self.assertEqual(status["kind"], "realsense")
            self.assertFalse(status["connected"])
            self.assertIn("no RealSense device", status["last_error"])
        finally:
            source.close()

    def test_missing_pyrealsense2_is_reported_not_raised(self):
        cfg = Config(source_kind="realsense")
        with mock.patch("person_follow.sources._import_realsense",
                        side_effect=ImportError("No module named 'pyrealsense2'")):
            source = build_source(cfg)
        try:
            status = source.status()
            self.assertFalse(status["connected"])
            self.assertIn("pyrealsense2 is not installed", status["last_error"])
        finally:
            source.close()


class LevelerCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lidar = _load_lidar_live()

    @staticmethod
    def _feed_seconds(leveler, seconds: float, accel, start: float = 0.0,
                      hz: float = 100.0):
        dt = 1.0 / hz
        now = start
        end = start + seconds + dt * 0.5
        while now <= end:
            leveler.feed_accel(accel[0], accel[1], accel[2],
                               0.0, 0.0, 0.0, now=now)
            now += dt
        return now

    def test_calibration_averages_once_then_freezes(self):
        log: list[str] = []
        leveler = self.lidar.Leveler(enabled=True, yaw_deg=0.0,
                                     sensor_height=1.1, calibrate_s=1.0,
                                     freeze=True, log=log.append)
        # Rejected samples must not enter the average.
        self.assertFalse(leveler.feed_accel(0.0, 0.0, 0.0, now=0.0))
        self.assertFalse(leveler.feed_accel(0.0, 0.0, 9.8, 1.0, 0.0, 0.0, now=0.0))

        self._feed_seconds(leveler, 1.0, (0.0, 0.0, 9.80665))
        self.assertTrue(leveler.calibrated)
        self.assertTrue(leveler.frozen)
        self.assertTrue(leveler.ready)
        self.assertAlmostEqual(leveler.roll_deg, 0.0, delta=0.05)
        self.assertAlmostEqual(leveler.pitch_deg, 0.0, delta=0.05)
        self.assertIn("calibration complete", " ".join(log))
        self.assertIn("frozen", " ".join(log))

        stable_rotation = tuple(tuple(row) for row in leveler.R)
        # A sideways bump after the freeze must NOT wobble the rotation.
        self._feed_seconds(leveler, 0.5, (9.8, 0.0, 0.0), start=2.0)
        self.assertEqual(tuple(tuple(row) for row in leveler.R), stable_rotation)

    def test_update_imu_packet_path_calibrates_and_freezes(self):
        clock = [0.0]
        log: list[str] = []
        leveler = self.lidar.Leveler(enabled=True, calibrate_s=1.0,
                                     freeze=True, log=log.append,
                                     clock=lambda: clock[0])
        packet = bytearray(68)
        struct.pack_into("<3f", packet, 44, 0.0, 0.0, 0.0)       # gyro
        struct.pack_into("<3f", packet, 56, 0.0, 0.0, 9.80665)    # accel
        for i in range(101):
            clock[0] = i * 0.01
            leveler.update_imu(packet)
        self.assertTrue(leveler.ready)
        self.assertTrue(leveler.calibrated)
        self.assertTrue(leveler.frozen)
        self.assertIn("calibration complete", " ".join(log))

    def test_leveling_rotation_maps_measured_up_to_world_z(self):
        leveler = self.lidar.Leveler(enabled=True, calibrate_s=1.0,
                                     freeze=True, log=lambda *_a: None)
        accel = (1.0, 0.0, 9.7)
        self._feed_seconds(leveler, 1.0, accel)
        self.assertTrue(leveler.ready)
        n = sum(v * v for v in accel) ** 0.5
        u = [v / n for v in accel]
        R = leveler.R
        z = R[2][0] * u[0] + R[2][1] * u[1] + R[2][2] * u[2]
        self.assertAlmostEqual(z, 1.0, places=6)
        self.assertLess(leveler.pitch_deg, 0.0)   # tilted towards +X

    def test_level_live_keeps_updating_after_calibration(self):
        leveler = self.lidar.Leveler(enabled=True, calibrate_s=0.5,
                                     freeze=False, log=lambda *_a: None)
        self._feed_seconds(leveler, 0.5, (0.0, 0.0, 9.80665))
        self.assertTrue(leveler.calibrated)
        self.assertFalse(leveler.frozen)
        first = tuple(tuple(row) for row in leveler.R)
        self._feed_seconds(leveler, 1.0, (1.0, 0.0, 9.7), start=1.0)
        self.assertNotEqual(tuple(tuple(row) for row in leveler.R), first)


if __name__ == "__main__":
    unittest.main()
