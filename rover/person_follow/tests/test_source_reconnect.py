"""Camera disconnect/reconnect test against a local MJPEG server (port 8097)."""

from __future__ import annotations

import unittest

try:
    from _helpers import port_in_use, wait_until
    from _mjpeg_server import MjpegTestServer, SnapshotTestServer
except ImportError:  # ``python -m unittest tests.test_source_reconnect``
    from tests._helpers import port_in_use, wait_until
    from tests._mjpeg_server import MjpegTestServer, SnapshotTestServer

from person_follow.config import Config
from person_follow.pipeline import Pipeline

PORT = 8097


class MjpegReconnectTest(unittest.TestCase):
    def test_disconnect_and_reconnect(self):
        if port_in_use(PORT):
            self.fail(f"port {PORT} is in use; stop the other process first")

        cfg = Config(
            host="127.0.0.1", port=8099,
            source_kind="http", source_url=f"http://127.0.0.1:{PORT}/video",
            detector="hog", proc_width=320, max_proc_fps=10.0,
        )
        pipeline = Pipeline(cfg)
        helper = MjpegTestServer(PORT, width=320, fps=15)
        helper.start()
        pipeline.start()
        helper2 = None
        try:
            def connected_with_frames(min_frames=1):
                def check():
                    s = pipeline.status()
                    src = s["source"]
                    if src.get("connected") and src.get("frames", 0) >= min_frames:
                        return s
                    return None
                return check

            first = wait_until(connected_with_frames(5), timeout=10,
                               message="initial MJPEG frames")
            baseline = first["source"]["frames"]
            self.assertGreater(baseline, 0)
            self.assertIsNotNone(pipeline.latest_jpeg())
            self.assertEqual(first["pipeline"]["detector"]["backend"], "hog",
                             "HOG fallback must actually be active")

            helper.stop()

            def disconnected():
                s = pipeline.status()
                src = s["source"]
                if not src.get("connected") and src.get("reconnects", 0) >= 1:
                    return s
                return None

            dead = wait_until(disconnected, timeout=10, message="disconnect detection")
            self.assertFalse(dead["source"]["connected"])
            # Placeholder frames must keep flowing while the camera is gone.
            self.assertIsNotNone(pipeline.latest_jpeg(),
                                 "stream should serve a no-signal placeholder")

            helper2 = MjpegTestServer(PORT, width=320, fps=15)
            helper2.start()
            back = wait_until(connected_with_frames(baseline + 5), timeout=15,
                              message="reconnection")
            self.assertGreater(back["source"]["frames"], baseline)
            self.assertGreater(back["source"]["reconnects"], 0)
        finally:
            pipeline.stop()
            helper.stop()
            if helper2 is not None:
                helper2.stop()

        self.assertFalse(pipeline.alive, "pipeline thread leaked")
        wait_until(lambda: not port_in_use(PORT), timeout=5,
                   message="MJPEG helper port release")


class JpegSnapshotSourceTest(unittest.TestCase):
    def test_snapshot_url_is_polled(self):
        port = 8096
        if port_in_use(port):
            self.fail(f"port {port} is in use; stop the other process first")
        cfg = Config(
            host="127.0.0.1", port=8099,
            source_kind="http", source_url=f"http://127.0.0.1:{port}/shot.jpg",
            detector="hog", proc_width=160, max_proc_fps=8.0,
        )
        server = SnapshotTestServer(port, width=160)
        server.start()
        pipeline = Pipeline(cfg)
        pipeline.start()
        try:
            status = wait_until(
                lambda: (lambda s: s if s["source"].get("connected")
                         and s["source"].get("frames", 0) >= 3 else None)(pipeline.status()),
                timeout=10, message="JPEG snapshot frames")
            self.assertGreaterEqual(status["source"]["frames"], 3)
            self.assertEqual(status["source"]["reconnects"], 0,
                             "snapshot polling must not count as reconnect churn")
        finally:
            pipeline.stop()
            server.stop()

        self.assertFalse(pipeline.alive)
        wait_until(lambda: not port_in_use(port), timeout=5,
                   message="snapshot server port release")


if __name__ == "__main__":
    unittest.main()