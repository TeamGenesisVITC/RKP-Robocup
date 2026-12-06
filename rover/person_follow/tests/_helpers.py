"""Shared test helpers.  Run from the project root:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import pathlib
import socket
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import requests  # noqa: E402


def wait_until(fn, timeout: float = 10.0, interval: float = 0.1, message: str = "condition"):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = fn()
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"timed out after {timeout:.1f}s waiting for {message} (last={last!r})")


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((host, port)) == 0


def http_json(base: str, path: str, payload: dict | None = None, timeout: float = 5.0) -> dict:
    if payload is None:
        resp = requests.get(base + path, timeout=timeout)
    else:
        resp = requests.post(base + path, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def read_mjpeg_frame(url: str, timeout: float = 6.0) -> tuple[bytes, np.ndarray]:
    """Read exactly one JPEG out of a multipart MJPEG response."""
    deadline = time.monotonic() + timeout
    resp = requests.get(url, stream=True, timeout=timeout)
    try:
        if resp.status_code != 200:
            raise AssertionError(f"stream HTTP {resp.status_code}")
        ctype = resp.headers.get("Content-Type", "")
        if "multipart/x-mixed-replace" not in ctype:
            raise AssertionError(f"unexpected stream content type: {ctype}")
        buf = bytearray()
        for chunk in resp.iter_content(8192):
            buf.extend(chunk)
            start = buf.find(b"\xff\xd8")
            end = buf.find(b"\xff\xd9", start + 2) if start >= 0 else -1
            if start >= 0 and end > start:
                jpeg = bytes(buf[start:end + 2])
                frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise AssertionError("could not decode streamed JPEG")
                return jpeg, frame
            if time.monotonic() > deadline:
                raise AssertionError("timed out reading MJPEG frame")
        raise AssertionError("stream ended before a JPEG frame")
    finally:
        resp.close()
