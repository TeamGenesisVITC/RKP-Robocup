from __future__ import annotations

import json
import os
import tempfile
import unittest

from fusion.extrinsics import Extrinsics


class ExtrinsicsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "extrinsics.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_absent_defaults_to_zero(self):
        e = Extrinsics(self.path)
        self.assertEqual(e.yaw_offset_deg, 0.0)
        self.assertEqual(e.translation_m, [0.0, 0.0, 0.0])
        self.assertEqual(e.source, "default")

    def test_write_read_and_extra_fields_preserved(self):
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump({"yaw_offset_deg": 1.0, "translation_m": [0.1, 0.2, 0.3],
                       "updated": None, "source": "bearing"}, fh)
        e = Extrinsics(self.path)
        self.assertEqual(e.yaw_offset_deg, 1.0)
        self.assertEqual(e.extra.get("source"), "bearing")
        written = e.write(yaw_offset_deg=5.0)
        self.assertEqual(written["source"], "bearing")
        with open(self.path, encoding="utf-8") as fh:
            data = json.load(fh)
        self.assertEqual(data["yaw_offset_deg"], 5.0)
        self.assertEqual(data["source"], "bearing")
        self.assertEqual(data["translation_m"], [0.1, 0.2, 0.3])

    def test_invalid_file_keeps_last_good(self):
        e = Extrinsics(self.path)
        e.write(yaw_offset_deg=7.0)
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        e.reload_if_changed(force=True)
        self.assertEqual(e.yaw_offset_deg, 7.0)
        self.assertIsNotNone(e.error)

    def test_hot_reload_on_mtime_change(self):
        e = Extrinsics(self.path)
        e.write(yaw_offset_deg=10.0)
        self.assertEqual(e.yaw_offset_deg, 10.0)
        time_ns = os.stat(self.path).st_mtime_ns
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump({"yaw_offset_deg": 20.0, "translation_m": [0, 0, 0],
                       "updated": None}, fh)
        os.utime(self.path, ns=(time_ns + 1_000_000, time_ns + 1_000_000))
        self.assertTrue(e.reload_if_changed())
        self.assertEqual(e.yaw_offset_deg, 20.0)


if __name__ == "__main__":
    unittest.main()
