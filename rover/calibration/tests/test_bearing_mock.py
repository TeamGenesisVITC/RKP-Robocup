"""End-to-end tests for bearing_calib.py against an ephemeral mock rig.

Run from the calibration folder:

    python -m unittest discover -s tests -v

The mock binds 127.0.0.1:0 only, so it never collides with 8096-8099.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CALIB = HERE.parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(HERE))

from mock_rig import MockRig, Scenario  # noqa: E402

TOOL = CALIB / "bearing_calib.py"


def run_tool(rig: MockRig, out: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable, str(TOOL),
        "--app", rig.app_url,
        "--lidar", rig.lidar_url,
        "--out", str(out),
        "--seconds", "1.2",
        "--wait-seconds", "3",
        *extra,
    ]
    return subprocess.run(cmd, cwd=str(CALIB), capture_output=True,
                          text=True, timeout=90)


class BearingCalibrationTests(unittest.TestCase):
    def test_recovers_known_yaw_and_writes_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "extrinsics.json"
            with MockRig(Scenario(yaw_true=7.5, cam_bearing=2.0,
                                  depth=3.0)) as rig:
                proc = run_tool(rig, out)
            self.assertEqual(proc.returncode, 0,
                             msg=proc.stdout + proc.stderr)
            self.assertTrue(out.is_file())
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(set(payload), {"yaw_offset_deg",
                                            "translation_m", "updated",
                                            "source"})
            self.assertAlmostEqual(payload["yaw_offset_deg"], -7.5,
                                   delta=0.75)
            self.assertEqual(payload["translation_m"], [0.0, 0.0, 0.0])
            self.assertEqual(payload["source"], "bearing")
            self.assertTrue(payload["updated"].endswith("Z"))
            self.assertIn("confidence", proc.stdout.lower())

    def test_negative_internal_yaw_is_written_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "extrinsics.json"
            with MockRig(Scenario(yaw_true=-12.0, cam_bearing=1.0,
                                  depth=2.5)) as rig:
                proc = run_tool(rig, out)
            self.assertEqual(proc.returncode, 0,
                             msg=proc.stdout + proc.stderr)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertAlmostEqual(payload["yaw_offset_deg"], 12.0,
                                   delta=0.75)

    def test_dry_run_does_not_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "extrinsics.json"
            with MockRig(Scenario(yaw_true=5.0)) as rig:
                proc = run_tool(rig, out, "--dry-run")
            self.assertEqual(proc.returncode, 0,
                             msg=proc.stdout + proc.stderr)
            self.assertFalse(out.exists())
            self.assertIn("Would write", proc.stdout)

    def test_nearby_cluster_refused_as_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "extrinsics.json"
            scenario = Scenario(yaw_true=7.5, near_cluster=True,
                                near_offset=9.5, near_half_width=2.4)
            with MockRig(scenario) as rig:
                proc = run_tool(rig, out)
            self.assertEqual(proc.returncode, 2,
                             msg=proc.stdout + proc.stderr)
            self.assertFalse(out.exists())
            self.assertIn("ambiguous", proc.stdout.lower())

    def test_wide_cluster_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "extrinsics.json"
            scenario = Scenario(yaw_true=7.5, wide_target=True,
                                wide_half_width=40.0, wall=False)
            with MockRig(scenario) as rig:
                proc = run_tool(rig, out)
            self.assertEqual(proc.returncode, 2,
                             msg=proc.stdout + proc.stderr)
            self.assertFalse(out.exists())
            self.assertIn("too wide", proc.stdout.lower())

    def test_off_axis_operator_times_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "extrinsics.json"
            with MockRig(Scenario(ex_override=0.4)) as rig:
                proc = run_tool(rig, out, "--wait-seconds", "1")
            self.assertEqual(proc.returncode, 3,
                             msg=proc.stdout + proc.stderr)
            self.assertIn("off the optical axis", proc.stderr)
            self.assertFalse(out.exists())

    def test_lidar_down_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "extrinsics.json"
            with MockRig() as rig:
                cmd = [sys.executable, str(TOOL),
                       "--app", rig.app_url,
                       "--lidar", "http://127.0.0.1:1",
                       "--out", str(out), "--seconds", "1.2",
                       "--wait-seconds", "1", "--timeout", "0.5"]
                proc = subprocess.run(cmd, cwd=str(CALIB),
                                      capture_output=True, text=True,
                                      timeout=60)
            self.assertEqual(proc.returncode, 3)
            self.assertIn("L2 viewer", proc.stderr)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
