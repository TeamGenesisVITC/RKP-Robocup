from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest

import requests

from fusion.server import FusionApp, create_server
from tests.fakes import FakeUpstream, camera_payload, cluster_points, test_gains


def wait_for(fn, timeout=6.0, interval=0.05):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            last = fn()
            if last:
                return last
        except Exception as exc:
            last = exc
        time.sleep(interval)
    raise AssertionError(f"condition not met in {timeout}s (last={last!r})")


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.a = FakeUpstream(camera_payload(distance=1.6), cluster_points(0, 1.6),
                              track_id=7, distance=1.6).start()
        self.b = FakeUpstream(camera_payload(distance=2.0, track_id=99,
                                             bbox=(290, 180, 350, 360)),
                              cluster_points(0, 2.0), track_id=99,
                              distance=2.0).start()
        self.app = FusionApp(
            self.a.camera_url, self.a.lidar_url, hz=10.0,
            extrinsics_path=self.tmp.name + "/extrinsics.json",
            gains=test_gains(), desired_distance_m=1.5, mode="metric",
            rover_url="",  # never actuate in tests
        )
        self.srv = create_server(self.app, "127.0.0.1", 0)
        self.app.start()
        self.thread = threading.Thread(target=self.srv.serve_forever,
                                       kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def tearDown(self):
        self.app.stop()
        self.srv.shutdown()
        self.srv.server_close()
        self.a.stop()
        self.b.stop()
        self.tmp.cleanup()

    def get(self, path, **kw):
        return requests.get(self.base + path, timeout=5, **kw)

    def post(self, path, body=None):
        return requests.post(self.base + path, json=body or {}, timeout=5)

    def state(self):
        r = self.get("/api/state")
        self.assertEqual(r.status_code, 200)
        return r.json()

    def test_state_fusion_resources_and_config(self):
        s = wait_for(lambda: (lambda x: x if (x["lidar"]["fresh"]
                              and x["fusion"]["state"] in
                              ("CAMERA", "CAMERA+LIDAR")) else None)(self.state()))
        self.assertEqual(s["fusion"]["track_id"], 7)
        self.assertEqual(s["camera"]["detections"][0]["id"], 7)
        self.assertTrue(s["lidar"]["fresh"])
        self.assertGreater(len(s["lidar"]["clusters"]), 0)
        self.assertEqual(s["sources"]["camera_url"], self.a.camera_url)
        self.assertGreater(s["resources"]["fusion_rss_mb"] or 0, 0)
        self.assertLessEqual(s["resources"]["fusion_rss_mb"], 200.0)
        cfg = self.get("/api/config").json()
        self.assertEqual(cfg["sources"]["lidar_url"], self.a.lidar_url)
        self.assertEqual(cfg["limits"]["fusion_mb"], 200.0)
        self.assertTrue(cfg["rover"]["enabled"] is False)
        self.assertEqual(self.get("/healthz").json()["ok"], True)

    def test_desired_distance_and_mode(self):
        self.post("/api/desired_distance", {"distance_m": 2.0})
        s = wait_for(lambda: (lambda x: x if abs(
            x["control"].get("desired_distance_m", 0) - 2.0) < 1e-6 else None)(self.state()))
        self.assertAlmostEqual(s["control"]["desired_distance_m"], 2.0)
        self.post("/api/mode", {"mode": "ratio"})
        s = wait_for(lambda: (lambda x: x if
                              x["control"].get("requested_mode") == "ratio" else None)(self.state()))
        self.assertEqual(s["control"]["requested_mode"], "ratio")
        self.assertEqual(s["control"]["active_mode"], "ratio")

    def test_extrinsics_write_and_hot_reload(self):
        r = self.post("/api/extrinsics", {"yaw_offset_deg": 12.5})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["written"]["yaw_offset_deg"], 12.5)
        with open(self.tmp.name + "/extrinsics.json", encoding="utf-8") as fh:
            data = json.load(fh)
        self.assertEqual(data["yaw_offset_deg"], 12.5)
        s = wait_for(lambda: (lambda x: x if
                              abs(x["extrinsics"]["yaw_offset_deg"] - 12.5) < 1e-6 else None)(self.state()))
        self.assertAlmostEqual(s["extrinsics"]["yaw_offset_deg"], 12.5)

    def test_runtime_source_switch_and_no_camera(self):
        r = self.post("/api/sources", {"camera_url": self.b.camera_url,
                                       "lidar_url": self.b.lidar_url})
        self.assertEqual(r.status_code, 200)
        s = wait_for(lambda: (lambda x: x if x["fusion"].get("track_id") == 99 else None)(self.state()))
        self.assertEqual(s["sources"]["camera_url"], self.b.camera_url)
        self.assertEqual(s["sources"]["tracker_port"], self.b.camera_server.server_address[1])

        # Camera off, LiDAR still live: anti-occlusion keeps the track for up
        # to 3 s (LIDAR_ONLY), then the fusion must drop it.  The dashboard
        # state stays available and carries a LiDAR-only display throughout.
        self.b.stop_camera()
        s = wait_for(lambda: (lambda x: x if x["fusion"]["state"] == "LIDAR_ONLY" else None)(self.state()),
                     timeout=3)
        self.assertTrue(s["fusion"]["has_track"])
        self.assertGreater(len(s["lidar"]["clusters"]), 0)
        s = wait_for(lambda: (lambda x: x if x["fusion"]["has_track"] is False else None)(self.state()),
                     timeout=6)
        self.assertFalse(s["camera"]["ok"])
        self.assertIsNotNone(s["camera"].get("error"))
        self.assertGreater(len(s["lidar"]["clusters"]), 0)
        self.assertIsNotNone(s["lidar"]["scan"])
        self.assertIn(s["control"]["command"], ("STOP", "SEARCH"))

    def test_camera_proxies(self):
        r = self.post("/api/follow_nearest")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertTrue(data.get("ok"))
        self.assertEqual(data.get("fallback"), "enroll_track")
        self.assertGreaterEqual(self.a.enrolled, 1)

        r = self.post("/api/clear")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json().get("ok"))
        self.assertGreaterEqual(self.a.cleared, 1)

        # Bad input is rejected without touching the camera.
        r = self.post("/api/sources", {"camera_url": "not-a-url"})
        self.assertEqual(r.status_code, 400)

    def test_mjpeg_proxy(self):
        r = requests.get(self.base + "/stream", stream=True, timeout=5)
        self.assertEqual(r.status_code, 200)
        self.assertIn("multipart/x-mixed-replace", r.headers.get("Content-Type", ""))
        chunk = next(r.iter_content(256))
        self.assertIn(b"FAKE!", chunk)
        r.close()


if __name__ == "__main__":
    unittest.main()
