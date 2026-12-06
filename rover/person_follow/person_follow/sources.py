"""Frame sources: phone MJPEG over HTTP, webcam, video file and a synthetic test scene.

Every source exposes ``read() -> ndarray | None`` and never blocks forever.  The
HTTP and webcam sources reconnect on their own; the pipeline only has to deal
with ``None`` meaning "no new frame right now".
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time

import cv2
import numpy as np
import requests

from .types import Detection, FramePacket

log = logging.getLogger(__name__)


def _import_realsense():
    """Import pyrealsense2 lazily so every other source works without it."""
    import pyrealsense2 as rs  # noqa: F401 - optional dependency
    return rs


class BaseSource:
    kind = "base"

    def read(self) -> np.ndarray | None:  # pragma: no cover - interface
        raise NotImplementedError

    def read_packet(self) -> FramePacket | None:
        """Return colour plus optional aligned depth for one capture.

        Sensors with depth override this; colour-only sources keep working
        through the default wrapper around ``read()``.
        """
        frame = self.read()
        if frame is None:
            return None
        return FramePacket(color=frame, timestamp=time.monotonic())

    def ground_truth(self) -> list[Detection] | None:
        """Only the synthetic source implements this (test-only detections)."""
        return None

    def close(self) -> None:
        pass

    def status(self) -> dict:
        return {"kind": self.kind, "describe": self.describe(), "connected": True,
                "last_error": None, "frames": 0, "reconnects": 0}

    def describe(self) -> str:
        return self.kind


class HttpMjpegSource(BaseSource):
    """Robust MJPEG / repeated-JPEG reader over HTTP (phone camera apps).

    A daemon thread owns the HTTP connection, splits the byte stream on JPEG
    SOI/EOI markers and keeps only the newest frame.  Slow consumers therefore
    never build an unbounded queue.
    """

    kind = "http"
    _SOI = b"\xff\xd8"
    _EOI = b"\xff\xd9"
    _MAX_BUFFER = 4 * 1024 * 1024
    _MAX_JPEG = 4 * 1024 * 1024

    def __init__(self, url: str):
        self.url = url
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self._latest_ts = 0.0
        self._frame_no = 0
        self._served_no = -1
        self._frame_count = 0
        self._decode_errors = 0
        self._connections = 0
        self._reconnects = 0
        self._connected = False
        self._last_error: str | None = None
        self._session: requests.Session | None = None
        self._thread = threading.Thread(target=self._run, name="mjpeg-reader", daemon=True)
        self._thread.start()

    # -- reader thread ---------------------------------------------------
    def _run(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            session = requests.Session()
            session.trust_env = False  # never route a LAN camera through a proxy
            with self._lock:
                self._session = session
            single_image = False
            success = False
            try:
                headers = {"User-Agent": "person-follower/1.0"}
                with session.get(self.url, stream=True, timeout=(5, 15), headers=headers) as resp:
                    resp.raise_for_status()
                    self._connected = True
                    self._last_error = None
                    self._connections += 1
                    backoff = 0.5
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    single_image = ctype.startswith("image/")
                    if single_image:
                        # Snapshot endpoint: one JPEG per request.
                        data = resp.content
                        if data:
                            buf = bytearray(data)
                            self._consume(buf)
                            success = True
                    else:
                        buf = bytearray()
                        for chunk in resp.iter_content(16384):
                            if self._stop.is_set():
                                break
                            if not chunk:
                                continue
                            buf.extend(chunk)
                            self._consume(buf)
                            if len(buf) > self._MAX_BUFFER:
                                # Corrupt / not JPEG at all: keep the tail only.
                                idx = buf.rfind(self._SOI)
                                del buf[: idx if idx > 0 else len(buf) - self._MAX_BUFFER // 2]
                        if not self._stop.is_set():
                            success = True
                            self._last_error = "stream ended"
            except Exception as exc:  # requests / socket / TLS errors
                if not self._stop.is_set():
                    self._last_error = f"{type(exc).__name__}: {exc}"
            finally:
                if not single_image:
                    self._connected = False
                with self._lock:
                    self._session = None
                try:
                    session.close()
                except Exception:
                    pass
            if self._stop.is_set():
                break
            if single_image and success:
                # Poll the snapshot at ~5 fps without counting each request as
                # a reconnect; stay "connected" between successful polls.
                self._stop.wait(0.2)
                continue
            self._connected = False
            self._reconnects += 1
            self._stop.wait(backoff)
            backoff = min(backoff * 1.6, 5.0)

    def _consume(self, buf: bytearray) -> None:
        while True:
            start = buf.find(self._SOI)
            if start < 0:
                # Keep one byte: an SOI marker may straddle two chunks.
                if len(buf) > 1:
                    del buf[:-1]
                return
            if start:
                del buf[:start]
            end = buf.find(self._EOI, 2)
            if end < 0:
                if len(buf) > self._MAX_JPEG:
                    self._decode_errors += 1
                    del buf[:2]
                    continue
                return
            jpeg = bytes(buf[: end + 2])
            del buf[: end + 2]
            frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                self._decode_errors += 1
                continue
            with self._frame_lock:
                self._latest = frame
                self._latest_ts = time.monotonic()
                self._frame_no += 1
                self._frame_count += 1

    # -- public API ------------------------------------------------------
    def read(self) -> np.ndarray | None:
        with self._frame_lock:
            if self._latest is None or self._frame_no == self._served_no:
                return None
            self._served_no = self._frame_no
            return self._latest

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            session = self._session
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
        self._thread.join(timeout=3.0)

    def describe(self) -> str:
        return self.url

    def status(self) -> dict:
        with self._frame_lock:
            age = time.monotonic() - self._latest_ts if self._latest is not None else None
            frames = self._frame_count
            decode_errors = self._decode_errors
        return {
            "kind": self.kind,
            "describe": self.url,
            "connected": self._connected,
            "last_error": self._last_error,
            "frames": frames,
            "decode_errors": decode_errors,
            "reconnects": self._reconnects,
            "connections": self._connections,
            "last_frame_age_s": round(age, 3) if age is not None else None,
        }


class WebcamSource(BaseSource):
    """Local webcam via OpenCV, with reopen-on-failure."""

    kind = "webcam"

    def __init__(self, index: int, width: int = 640, height: int = 480):
        self.index = int(index)
        self._width = width
        self._height = height
        self._cap: cv2.VideoCapture | None = None
        self._failures = 0
        self._next_open = 0.0
        self._last_error: str | None = None
        self._frames = 0
        self._reconnects = 0
        self._open()

    def _open(self) -> bool:
        self._next_open = time.monotonic() + 1.0
        cap = None
        try:
            if os.name == "nt":
                cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(self.index)
            else:
                cap = cv2.VideoCapture(self.index)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self._cap = cap
                self._last_error = None
                return True
            cap.release()
            self._last_error = f"cannot open webcam index {self.index}"
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            if cap is not None:
                cap.release()
        return False

    def read(self) -> np.ndarray | None:
        if self._cap is None:
            if time.monotonic() < self._next_open:
                return None
            self._reconnects += 1
            if not self._open():
                return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._failures += 1
            if self._failures >= 5:
                self._last_error = "webcam read failed; reopening"
                self._cap.release()
                self._cap = None
                self._failures = 0
                self._next_open = time.monotonic() + 1.0
            return None
        self._failures = 0
        self._frames += 1
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def describe(self) -> str:
        return f"webcam {self.index}"

    def status(self) -> dict:
        return {
            "kind": self.kind,
            "describe": self.describe(),
            "connected": self._cap is not None,
            "last_error": self._last_error,
            "frames": self._frames,
            "reconnects": self._reconnects,
        }


class RealSenseSource(BaseSource):
    """Intel RealSense colour stream with optional aligned metric depth.

    pyrealsense2 is imported lazily.  A missing library or a missing device is
    reported through ``status()['last_error']`` (and the pipeline placeholder)
    instead of raising, so the rest of the app stays usable on a laptop with no
    camera attached.  The first enumerated device is used unless a serial is
    configured explicitly; nothing is hard-coded.
    """

    kind = "realsense"

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30,
                 enable_depth: bool = True, serial: str = "",
                 rs_module=None):
        self._width = int(width)
        self._height = int(height)
        self._fps = int(fps)
        self._depth = bool(enable_depth)
        self._serial_wanted = str(serial or "").strip()
        self._rs = rs_module
        self._wants_depth = bool(enable_depth)
        self._pipeline = None
        self._align = None
        self._depth_scale: float | None = None
        self._depth_ok = False
        self._depth_error: str | None = None
        self._device_name: str | None = None
        self._serial: str | None = None
        self._device_count = 0
        self._connected = False
        self._last_error: str | None = None
        self._frames = 0
        self._reconnects = 0
        self._failures = 0
        self._last_frame_ts = 0.0
        self._next_open = 0.0
        self._open()

    # -- device / pipeline ----------------------------------------------
    def _open(self) -> bool:
        self._next_open = time.monotonic() + 2.0
        try:
            rs = self._rs or _import_realsense()
        except Exception as exc:
            self._last_error = ("pyrealsense2 is not installed: "
                                f"{type(exc).__name__}: {exc} (pip install pyrealsense2)")
            self._connected = False
            return False
        self._rs = rs
        self._close_pipeline()
        self._depth_ok = False
        self._depth_error = None
        try:
            ctx = rs.context()
            devices = list(ctx.query_devices())
            self._device_count = len(devices)
            if not devices:
                self._last_error = ("no RealSense device found (0 devices); "
                                    "check the USB 3 cable and power")
                self._connected = False
                return False
            device = self._select_device(rs, devices)
            if device is None:
                self._last_error = (f"RealSense serial {self._serial_wanted!r} not found "
                                    f"({self._device_count} device(s) present)")
                self._connected = False
                return False
            try:
                self._device_name = str(device.get_info(rs.camera_info.name))
            except Exception:
                self._device_name = "RealSense"
            try:
                self._serial = str(device.get_info(rs.camera_info.serial_number))
            except Exception:
                self._serial = self._serial_wanted or None
            try:
                self._start(rs, self._serial, self._wants_depth)
                self._depth_ok = self._wants_depth
                self._depth_error = None
            except Exception as exc:
                if not self._wants_depth:
                    raise
                # Depth is optional: retry colour-only rather than dropping the
                # whole camera.  The UI then shows "no depth".
                self._close_pipeline()
                self._start(rs, self._serial, False)
                self._depth_ok = False
                self._depth_error = f"depth stream unavailable: {type(exc).__name__}: {exc}"
                log.warning("RealSense depth unavailable, continuing colour-only: %s", exc)
            self._connected = True
            self._last_error = None
            self._failures = 0
            self._last_frame_ts = 0.0
            return True
        except Exception as exc:
            self._last_error = f"RealSense open failed: {type(exc).__name__}: {exc}"
            self._connected = False
            self._close_pipeline()
            return False

    def _select_device(self, rs, devices):
        if not self._serial_wanted:
            return devices[0]
        for device in devices:
            try:
                if str(device.get_info(rs.camera_info.serial_number)) == self._serial_wanted:
                    return device
            except Exception:
                continue
        return None

    def _start(self, rs, serial: str | None, with_depth: bool) -> None:
        config = rs.config()
        if serial:
            config.enable_device(serial)
        config.enable_stream(rs.stream.color, self._width, self._height,
                             rs.format.bgr8, self._fps)
        if with_depth:
            config.enable_stream(rs.stream.depth, self._width, self._height,
                                 rs.format.z16, self._fps)
        pipeline = rs.pipeline()
        try:
            profile = pipeline.start(config)
            depth_scale = None
            if with_depth:
                depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
        except Exception:
            try:
                pipeline.stop()
            except Exception:
                pass
            raise
        self._pipeline = pipeline
        self._align = rs.align(rs.stream.color) if with_depth else None
        self._depth_scale = depth_scale
        self._depth = with_depth

    def _close_pipeline(self) -> None:
        pipeline = self._pipeline
        self._pipeline = None
        self._align = None
        self._connected = False
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass

    # -- frame reading ---------------------------------------------------
    def read_packet(self) -> FramePacket | None:
        if self._pipeline is None:
            if time.monotonic() < self._next_open:
                return None
            self._reconnects += 1
            if not self._open():
                return None
        try:
            frames = self._pipeline.poll_for_frames()
        except Exception as exc:
            self._failures += 1
            self._last_error = f"RealSense read failed: {type(exc).__name__}: {exc}"
            if self._failures >= 5:
                self._close_pipeline()
                self._next_open = time.monotonic() + 1.0
            return None
        if not frames:
            now = time.monotonic()
            if self._last_frame_ts and now - self._last_frame_ts > 2.0:
                self._last_error = "RealSense stopped delivering frames; reopening"
                self._close_pipeline()
                self._next_open = now + 1.0
            return None
        try:
            if self._align is not None:
                frames = self._align.process(frames)
            color_frame = frames.get_color_frame()
            if not color_frame:
                return None
            color = np.asanyarray(color_frame.get_data())
            if not color.flags["C_CONTIGUOUS"]:
                color = np.ascontiguousarray(color)
            depth = None
            if self._align is not None:
                depth_frame = frames.get_depth_frame()
                if depth_frame is not None and self._depth_scale:
                    raw = np.asanyarray(depth_frame.get_data())
                    depth = raw.astype(np.float32) * self._depth_scale
        except Exception as exc:
            self._failures += 1
            self._last_error = f"RealSense frame conversion failed: {type(exc).__name__}: {exc}"
            if self._failures >= 5:
                self._close_pipeline()
                self._next_open = time.monotonic() + 1.0
            return None
        self._failures = 0
        self._last_frame_ts = time.monotonic()
        self._frames += 1
        self._last_error = None
        return FramePacket(color=color, depth=depth, timestamp=self._last_frame_ts,
                           depth_scale=self._depth_scale)

    def read(self) -> np.ndarray | None:
        packet = self.read_packet()
        return packet.color if packet is not None else None

    def close(self) -> None:
        self._close_pipeline()

    def describe(self) -> str:
        name = self._device_name or "RealSense D435"
        if self._serial:
            return f"{name} [{self._serial}]"
        return name

    def status(self) -> dict:
        return {
            "kind": self.kind,
            "describe": self.describe(),
            "connected": self._connected and self._pipeline is not None,
            "last_error": self._last_error,
            "frames": self._frames,
            "reconnects": self._reconnects,
            "device_count": self._device_count,
            "device": self._device_name,
            "serial": self._serial,
            "depth": bool(self._depth_ok),
            "depth_error": self._depth_error,
            "depth_scale_m": self._depth_scale,
            "stream": {
                "width": self._width, "height": self._height, "fps": self._fps,
            },
        }


class VideoFileSource(BaseSource):
    """Video file source, optionally looping (handy for repeatable demos)."""

    kind = "video"

    def __init__(self, path: str, loop: bool = True):
        self.path = path
        self.loop = bool(loop)
        self._cap: cv2.VideoCapture | None = None
        self._frames = 0
        self._reconnects = 0
        self._next_open = 0.0
        self._last_error: str | None = None
        self._eof = False
        self._open()

    def _open(self) -> bool:
        self._next_open = time.monotonic() + 1.0
        cap = cv2.VideoCapture(self.path)
        if cap.isOpened():
            self._cap = cap
            self._last_error = None
            return True
        cap.release()
        self._last_error = f"cannot open video: {self.path}"
        return False

    def read(self) -> np.ndarray | None:
        if self._eof:
            return None
        if self._cap is None:
            if time.monotonic() < self._next_open:
                return None
            self._reconnects += 1
            if not self._open():
                return None
        ok, frame = self._cap.read()
        if ok and frame is not None:
            self._frames += 1
            return frame
        if self.loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if ok and frame is not None:
                self._frames += 1
                return frame
        self._cap.release()
        self._cap = None
        self._eof = True
        self._last_error = "end of video"
        return None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def describe(self) -> str:
        return self.path

    def status(self) -> dict:
        return {
            "kind": self.kind,
            "describe": self.describe(),
            "connected": self._cap is not None,
            "last_error": self._last_error,
            "frames": self._frames,
            "reconnects": self._reconnects,
        }


# ---------------------------------------------------------------------------
# Synthetic scene (no camera, no model required)
# ---------------------------------------------------------------------------

_BLUE_TORSO = (200, 80, 45)     # BGR, hue ~105 (blue)
_RED_TORSO = (40, 45, 205)      # BGR, hue ~178 (red)
_SKIN = (150, 175, 215)         # BGR


def _draw_person(img: np.ndarray, cx: float, foot_y: float, height: float,
                 torso_bgr: tuple[int, int, int], arms_phase: float) -> tuple[int, int, int, int]:
    h, w = img.shape[:2]
    bw = height * 0.36
    x1 = int(round(cx - bw / 2))
    x2 = int(round(cx + bw / 2))
    top = int(round(foot_y - height))
    cx_i = int(round(cx))
    foot_i = int(round(foot_y))

    cv2.ellipse(img, (cx_i, foot_i), (max(4, int(bw * 0.55)), max(2, int(height * 0.025))),
                0, 0, 360, (55, 55, 55), -1)

    head_r = max(5, int(height * 0.075))
    head_cy = top + head_r
    cv2.circle(img, (cx_i, head_cy), head_r, _SKIN, -1)
    # hair cap
    cv2.ellipse(img, (cx_i, head_cy - head_r // 4), (head_r, int(head_r * 0.8)),
                0, 180, 360, (38, 42, 55), -1)

    ty1 = top + int(height * 0.16)
    ty2 = top + int(height * 0.55)
    tw = max(6, int(bw * 0.72))
    tx1, tx2 = cx_i - tw // 2, cx_i + tw // 2
    cv2.rectangle(img, (tx1, ty1), (tx2, ty2), torso_bgr, -1)
    dark = tuple(int(c * 0.8) for c in torso_bgr)
    light = tuple(min(255, int(c * 1.12)) for c in torso_bgr)
    stripe = max(2, tw // 6)
    cv2.rectangle(img, (tx1, ty1), (tx1 + stripe, ty2), dark, -1)
    cv2.rectangle(img, (tx2 - stripe, ty1), (tx2, ty2), light, -1)

    arm_w = max(3, int(bw * 0.13))
    swing = int(math.sin(arms_phase) * height * 0.03)
    shoulder_y = ty1 + int(height * 0.03)
    hip_y = ty2 + int(height * 0.05)
    cv2.line(img, (tx1 + 2, shoulder_y), (tx1 - arm_w + 2, hip_y + swing), torso_bgr, arm_w)
    cv2.line(img, (tx2 - 2, shoulder_y), (tx2 + arm_w - 2, hip_y - swing), torso_bgr, arm_w)

    leg_top = ty2
    gap = max(2, tw // 8)
    leg_w = max(3, (tw - gap) // 2)
    pants = (65, 70, 78)
    cv2.rectangle(img, (cx_i - gap // 2 - leg_w, leg_top), (cx_i - gap // 2, foot_i), pants, -1)
    cv2.rectangle(img, (cx_i + gap // 2, leg_top), (cx_i + gap // 2 + leg_w, foot_i), pants, -1)

    return (x1, top, x2, foot_i)


def _background(width: int, height: int) -> np.ndarray:
    top = np.array([58, 56, 52], dtype=np.float32)
    bottom = np.array([102, 102, 98], dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    img = (top * (1.0 - ramp) + bottom * ramp).astype(np.uint8)
    img = np.repeat(img, width, axis=1)
    # static "room" props for visual texture
    cv2.rectangle(img, (0, int(height * 0.78)), (width, height), (88, 86, 84), -1)
    cv2.rectangle(img, (int(width * 0.02), int(height * 0.30)),
                  (int(width * 0.18), int(height * 0.55)), (96, 76, 60), -1)
    cv2.rectangle(img, (int(width * 0.80), int(height * 0.26)),
                  (int(width * 0.97), int(height * 0.58)), (70, 88, 96), -1)
    cv2.rectangle(img, (int(width * 0.44), int(height * 0.08)),
                  (int(width * 0.56), int(height * 0.22)), (130, 132, 128), -1)
    return img


def render_scene(width: int, height: int, t: float, cycle_s: float = 24.0) -> tuple[np.ndarray, list[Detection]]:
    """Deterministic animated scene with two distinctly coloured people.

    Person A (blue torso) leaves the frame for ~17% of the cycle, which forces
    the tracker to assign a new ID on re-entry and exercises re-identification.
    """
    img = _background(width, height)
    phase = (t % cycle_s) / cycle_s if cycle_s > 0 else 0.0
    dets: list[Detection] = []

    # Person B (red) is always visible and acts as a distractor.
    b_x = (0.86 - 0.68 * phase) * width
    b_h = height * 0.52
    b_foot = height * 0.91
    bbox_b = _draw_person(img, b_x, b_foot, b_h, _RED_TORSO, t * 3.0 + math.pi)
    dets.append(Detection(*bbox_b, score=1.0, label="person:B"))

    # Person A (blue, the intended target) disappears between 45% and 62%.
    if not (0.45 <= phase < 0.62):
        if phase < 0.45:
            a_x = (0.15 + 0.65 * (phase / 0.45)) * width
        else:
            a_x = (0.82 - 0.65 * ((phase - 0.62) / 0.38)) * width
        a_h = height * 0.60
        a_foot = height * 0.93
        bbox_a = _draw_person(img, a_x, a_foot, a_h, _BLUE_TORSO, t * 3.4)
        dets.append(Detection(*bbox_a, score=1.0, label="person:A"))

    return img, dets


class SyntheticSource(BaseSource):
    """Test source: renders moving people and exposes exact boxes as detections."""

    kind = "test"

    def __init__(self, width: int = 640, cycle_s: float = 24.0):
        self.width = int(width)
        self.height = int(round(self.width * 9 / 16))
        self.cycle_s = max(2.0, float(cycle_s))
        self._t0 = time.monotonic()
        self._frames = 0
        self._truth: list[Detection] = []
        self._latest_shape = (self.height, self.width)

    def read(self) -> np.ndarray:
        t = time.monotonic() - self._t0
        frame, dets = render_scene(self.width, self.height, t, self.cycle_s)
        self._latest_shape = frame.shape[:2]
        self._truth = dets
        self._frames += 1
        return frame

    def ground_truth(self) -> list[Detection]:
        return list(self._truth)

    def describe(self) -> str:
        return f"synthetic {self.width}x{self.height}, cycle {self.cycle_s:.0f}s"

    def status(self) -> dict:
        return {
            "kind": self.kind,
            "describe": self.describe(),
            "connected": True,
            "last_error": None,
            "frames": self._frames,
            "reconnects": 0,
            "frame_size": [self._latest_shape[1], self._latest_shape[0]],
        }


def build_source(cfg) -> BaseSource:
    """Create a source from config (raises ValueError for bad config)."""
    if cfg.source_kind == "http":
        if not cfg.source_url.lower().startswith(("http://", "https://")):
            raise ValueError("source_url must start with http:// or https://")
        return HttpMjpegSource(cfg.source_url)
    if cfg.source_kind == "webcam":
        return WebcamSource(cfg.webcam_index)
    if cfg.source_kind == "video":
        if not cfg.video_path:
            raise ValueError("video_path is required for the video source")
        return VideoFileSource(cfg.video_path, cfg.video_loop)
    if cfg.source_kind == "test":
        return SyntheticSource(cfg.proc_width, cfg.test_cycle_s)
    if cfg.source_kind == "realsense":
        return RealSenseSource(
            width=cfg.realsense_width,
            height=cfg.realsense_height,
            fps=cfg.realsense_fps,
            enable_depth=cfg.realsense_depth,
            serial=cfg.realsense_serial,
        )
    raise ValueError(f"unknown source kind: {cfg.source_kind}")
