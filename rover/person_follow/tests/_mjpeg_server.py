"""Tiny local MJPEG server used to test HTTP reading and reconnects."""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2

try:
    from _helpers import ROOT  # noqa: F401 - inserts project root into sys.path
except ImportError:
    from tests._helpers import ROOT  # noqa: F401
from person_follow.sources import render_scene


class _ReusableServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class MjpegTestServer:
    def __init__(self, port: int = 8097, width: int = 320, fps: float = 15.0):
        self.port = port
        self.width = width
        self.height = int(round(width * 9 / 16))
        self.interval = 1.0 / fps
        self.stop_event = threading.Event()
        self.httpd = _ReusableServer(("127.0.0.1", port), self._make_handler())
        self.httpd.daemon_threads = True
        self._thread = threading.Thread(target=self.httpd.serve_forever,
                                        kwargs={"poll_interval": 0.05},
                                        name=f"mjpeg-test-{port}", daemon=True)

    def _make_handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):  # noqa: N802
                if urlparse(self.path).path not in ("/video", "/"):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    while not outer.stop_event.is_set():
                        frame, _ = render_scene(outer.width, outer.height,
                                                time.monotonic(), 8.0)
                        ok, enc = cv2.imencode(".jpg", frame,
                                               [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                        if not ok:
                            continue
                        data = enc.tobytes()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(data)}\r\n\r\n".encode())
                        self.wfile.write(data)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                        time.sleep(outer.interval)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        return Handler

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self.httpd.shutdown()
        except Exception:
            pass
        try:
            self.httpd.server_close()
        except Exception:
            pass
        self._thread.join(timeout=3.0)


class SnapshotTestServer:
    """Serves a single JPEG per GET (``Content-Type: image/jpeg``)."""

    def __init__(self, port: int = 8096, width: int = 320):
        self.port = port
        self.width = width
        self.height = int(round(width * 9 / 16))
        self.stop_event = threading.Event()
        self.httpd = _ReusableServer(("127.0.0.1", port), self._make_handler())
        self.httpd.daemon_threads = True
        self._thread = threading.Thread(target=self.httpd.serve_forever,
                                        kwargs={"poll_interval": 0.05},
                                        name=f"snapshot-test-{port}", daemon=True)

    def _make_handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):  # noqa: N802
                frame, _ = render_scene(outer.width, outer.height,
                                        time.monotonic(), 8.0)
                ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if not ok:
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                data = enc.tobytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        return Handler

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self.httpd.shutdown()
        except Exception:
            pass
        try:
            self.httpd.server_close()
        except Exception:
            pass
        self._thread.join(timeout=3.0)
