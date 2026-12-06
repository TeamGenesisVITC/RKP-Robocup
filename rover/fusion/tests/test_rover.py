from __future__ import annotations

import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from fusion.rover import RoverLink


class _Rover:
    def __init__(self):
        self.calls: list[tuple[int, int]] = []
        self.lock = threading.Lock()
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _drive(self):
                q = parse_qs(urlparse(self.path).query)
                l = int(float(q.get("l", ["0"])[0]))
                r = int(float(q.get("r", ["0"])[0]))
                with outer.lock:
                    outer.calls.append((l, r))
                body = json.dumps({"ok": True}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._drive()

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                if n:
                    self.rfile.read(n)
                self._drive()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def count(self):
        with self.lock:
            return len(self.calls)

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


class RoverTests(unittest.TestCase):
    def test_gate_sends_only_while_track_exists(self):
        rover = _Rover()
        link = RoverLink(rover.url, hz=20, stale_after_s=0.25)
        try:
            link.start()
            link.submit(40, -20, has_track=True)
            time.sleep(0.25)
            self.assertGreater(rover.count(), 0)
            self.assertTrue(all(c == (40, -20) for c in rover.calls))

            link.submit(40, -20, has_track=False)
            time.sleep(0.12)          # let any in-flight POST finish
            n = rover.count()
            time.sleep(0.30)
            self.assertEqual(rover.count(), n,
                             "no /drive may be sent without a fused track")
            st = link.status()
            self.assertFalse(st["sending"])
            self.assertGreater(st["skipped_no_track"], 0)
        finally:
            link.stop()
            rover.stop()

    def test_disabled_never_sends(self):
        link = RoverLink("", hz=10)
        self.assertFalse(link.enabled)
        link.start()
        link.submit(60, 60, has_track=True)
        time.sleep(0.15)
        self.assertIsNone(link.status()["last_sent_age_s"])
        link.stop()


if __name__ == "__main__":
    unittest.main()
