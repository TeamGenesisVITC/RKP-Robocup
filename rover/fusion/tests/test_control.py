from __future__ import annotations

import unittest

from fusion.controller import FusionController, ratio_from_distance
from tests.fakes import test_gains


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.c = FusionController(test_gains(), desired_distance_m=1.5,
                                  mode="metric")

    def step(self, distance, ratio=0.5, ex=0.0, front=None, metric_ok=True,
             lost=False, dt=0.1):
        return self.c.update(distance_m=distance, ratio=ratio, ex=ex, dt=dt,
                             lost=lost, front_m=front, metric_ok=metric_ok)

    def test_metric_forward_when_too_far(self):
        out = self.step(2.0)
        self.assertEqual(out["active_mode"], "metric")
        self.assertGreater(out["left"], 0)
        self.assertGreater(out["right"], 0)
        self.assertEqual(out["command"], "FORWARD")

    def test_metric_back_when_too_close(self):
        out = self.step(1.0)
        self.assertLess(out["left"], 0)
        self.assertLess(out["right"], 0)
        self.assertEqual(out["command"], "BACK")

    def test_metric_in_band_stops(self):
        out = self.step(1.5)
        self.assertEqual((out["left"], out["right"]), (0, 0))
        self.assertEqual(out["command"], "STOP")

    def test_lidar_front_clearance_blocks_forward(self):
        out = self.step(2.0, front=0.40)
        self.assertEqual((out["left"], out["right"]), (0, 0))
        self.assertEqual(out["command"], "STOP")

    def test_ratio_fallback_without_depth(self):
        out = self.step(3.1, ratio=0.35, metric_ok=False)
        self.assertEqual(out["active_mode"], "ratio")
        self.assertEqual(out["fallback_reason"], "no_metric_depth_use_ratio")
        self.assertEqual(out["command"], "FORWARD")

    def test_metric_fallback_when_ratio_requested_but_missing(self):
        self.c.mode = "ratio"
        out = self.step(2.0, ratio=0.0, metric_ok=True)
        self.assertEqual(out["active_mode"], "metric")
        self.assertEqual(out["fallback_reason"], "no_bbox_ratio_use_metric")
        self.assertEqual(out["command"], "FORWARD")

    def test_bearing_turns_right_and_left(self):
        # ex > 0 = target to the right -> positive w -> l > r.
        right = self.step(1.5, ex=0.6)
        self.assertGreater(right["left"], right["right"])
        self.assertEqual(right["command"], "RIGHT")
        self.c.reset()
        left = self.step(1.5, ex=-0.6)
        self.assertLess(left["left"], left["right"])
        self.assertEqual(left["command"], "LEFT")

    def test_desired_distance_validation_and_reset(self):
        with self.assertRaises(ValueError):
            self.c.desired_distance_m = 9.0
        self.c.desired_distance_m = 2.0
        out = self.step(2.0)
        self.assertEqual(out["command"], "STOP")

    def test_policy_is_the_imported_module(self):
        self.assertEqual(self.c.ratio_policy.__class__.__module__,
                         "follow_demo.policy")
        self.assertEqual(self.c.metric_policy.__class__.__module__,
                         "follow_demo.policy")
        self.assertEqual(self.c.metric_gains.desired_ratio, 1.0)

    def test_ratio_from_distance(self):
        self.assertAlmostEqual(ratio_from_distance(1.1, 1.1), 1.0, places=3)
        self.assertIsNone(ratio_from_distance(None))
        self.assertIsNone(ratio_from_distance(0.0))


if __name__ == "__main__":
    unittest.main()
