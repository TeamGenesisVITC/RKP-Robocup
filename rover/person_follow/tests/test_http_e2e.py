"""End-to-end test of the HTTP API, click-to-lock and re-ID on the test source.

Uses the required port 8099.  The test fails fast if that port is occupied.
"""

from __future__ import annotations

import time
import unittest

import cv2
import numpy as np
import requests

try:
    from _helpers import http_json, port_in_use, read_mjpeg_frame, wait_until
except ImportError:  # ``python -m unittest tests.test_http_e2e``
    from tests._helpers import http_json, port_in_use, read_mjpeg_frame, wait_until

from person_follow.app import PersonFollowApp
from person_follow.config import Config

PORT = 8099
BASE = f"http://127.0.0.1:{PORT}/"


def _status() -> dict:
    return http_json(BASE, "api/status")


def _fresh_person(label: str | None = None) -> dict | None:
    status = _status()
    for det in status["detections"]:
        if not det["fresh"] or not det["confirmed"]:
            continue
        if label is None or det["label"] == label:
            return det
    return None


class HttpEndToEndTest(unittest.TestCase):
    def test_full_click_lock_lost_reid_flow(self):
        if port_in_use(PORT):
            self.fail(f"port {PORT} is already in use; stop the other server first")

        cfg = Config(
            host="127.0.0.1", port=PORT,
            source_kind="test", detector="synthetic",
            test_cycle_s=12.0, max_proc_fps=20.0,
            similarity_threshold=0.55,
        )
        app = PersonFollowApp(cfg)
        app.start()
        try:
            # --- wait for the synthetic people -------------------------
            det_a = wait_until(lambda: _fresh_person("person:A"), timeout=8,
                               message="synthetic person A")
            self.assertIsNotNone(det_a)
            wait_until(lambda: _fresh_person("person:B"), timeout=5,
                       message="synthetic person B")

            # --- UI + status endpoints --------------------------------
            page = requests.get(BASE, timeout=5)
            self.assertEqual(page.status_code, 200)
            self.assertIn("Person Follower", page.text)
            self.assertIn("Click a person", page.text)

            status = _status()
            self.assertTrue(status["ok"])
            self.assertEqual(status["pipeline"]["detector"]["backend"], "synthetic")
            self.assertEqual(status["pipeline"]["tracker"], "iou")
            self.assertGreater(status["pipeline"]["fps"], 5.0)
            self.assertEqual(status["pipeline"]["frame_size"], [640, 360])
            self.assertEqual(status["appearance"]["modalities"], ["hsv"])
            alias = http_json(BASE, "status.json")
            self.assertEqual(alias["target"]["state"], "none")

            # --- single JPEG frame -------------------------------------
            resp = requests.get(BASE + "api/frame.jpg", timeout=5)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers["Content-Type"], "image/jpeg")
            frame = cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape[:2], (360, 640))

            # --- MJPEG stream ------------------------------------------
            jpeg, stream_frame = read_mjpeg_frame(BASE + "stream", timeout=6)
            self.assertGreater(len(jpeg), 1000)
            self.assertEqual(stream_frame.shape[:2], (360, 640))

            # --- click where nobody is ---------------------------------
            miss = http_json(BASE, "api/enroll", {"x": 5, "y": 5})
            self.assertFalse(miss["ok"])
            self.assertIn("no person", miss["error"])

            # --- click the blue person to lock -------------------------
            det = wait_until(lambda: _fresh_person("person:A"), timeout=5,
                             message="person A for enrolment")
            b = det["bbox"]
            click = ((b[0] + b[2]) * 0.5, b[1] + (b[3] - b[1]) * 0.4)
            enrolled = http_json(BASE, "api/enroll", {"x": click[0], "y": click[1]})
            self.assertTrue(enrolled["ok"], enrolled)
            self.assertEqual(enrolled["label"], "person:A")
            old_id = enrolled["track_id"]

            acquired = wait_until(
                lambda: (lambda s: s if s["target"]["state"] == "acquired" else None)(_status()),
                timeout=5, message="target acquired")
            self.assertEqual(acquired["target"]["track_id"], old_id)
            self.assertGreater(acquired["target"]["similarity"], 0.8)

            # --- occlusion: must go LOST, then re-acquire a new ID ------
            lost = wait_until(
                lambda: (lambda s: s if s["target"]["state"] == "lost" else None)(_status()),
                timeout=10, message="target lost during occlusion")
            self.assertIsNone(lost["target"]["track_id"])
            self.assertGreaterEqual(lost["target"]["lost_seconds"], 0.0)

            reacquired = wait_until(
                lambda: (lambda s: s if (s["target"]["state"] == "acquired"
                                         and s["target"]["track_id"] != old_id
                                         and s["target"]["reid_count"] >= 1) else None)(_status()),
                timeout=10, message="re-identification after occlusion")
            self.assertNotEqual(reacquired["target"]["track_id"], old_id)
            self.assertGreater(reacquired["target"]["similarity"], 0.55)
            self.assertGreaterEqual(reacquired["target"]["reid_count"], 1)

            # --- click-to-lock by track ID on the distractor -----------
            det_b = wait_until(lambda: _fresh_person("person:B"), timeout=5,
                               message="person B for track lock")
            locked_b = http_json(BASE, "api/enroll_track", {"id": det_b["id"]})
            self.assertTrue(locked_b["ok"], locked_b)
            on_b = wait_until(
                lambda: (lambda s: s if (s["target"]["state"] == "acquired"
                                         and s["target"]["track_id"] == det_b["id"]) else None)(_status()),
                timeout=5, message="lock on person B")
            self.assertEqual(on_b["target"]["track_id"], det_b["id"])

            # --- clear ---------------------------------------------------
            cleared = http_json(BASE, "api/clear", {})
            self.assertTrue(cleared["ok"])
            self.assertEqual(_status()["target"]["state"], "none")

            # --- tuning endpoint ----------------------------------------
            tuned = http_json(BASE, "api/settings", {"similarity_threshold": 0.70})
            self.assertTrue(tuned["ok"])
            self.assertAlmostEqual(_status()["settings"]["similarity_threshold"], 0.70)
            http_json(BASE, "api/settings", {"similarity_threshold": 0.55})

            # --- runtime source switch ----------------------------------
            switched = http_json(BASE, "api/source", {"kind": "test", "test_cycle": 8})
            self.assertTrue(switched["ok"])
            wait_until(lambda: (lambda s: s if s["source"]["spec"]["test_cycle"] == 8
                                and s["pipeline"]["frames_processed"] > 0 else None)(_status()),
                       timeout=8, message="source switch to 8s test cycle")
            wait_until(lambda: _fresh_person("person:A"), timeout=8,
                       message="frames after source switch")
        finally:
            app.stop()

        self.assertFalse(app.pipeline.alive, "pipeline thread leaked")
        wait_until(lambda: not port_in_use(PORT), timeout=5,
                   message="port release after shutdown")


if __name__ == "__main__":
    unittest.main()
