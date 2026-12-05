"""Live perception: ROS 2 camera subscriber, pluggable Pose/Face/Hand perceiver and a SQLite face DB (optional wheels degrade gracefully)."""
from __future__ import annotations

import math, os, sqlite3, threading, time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

COLOR_TOPIC = "/camera/color/image_raw"
DEPTH_TOPIC = "/camera/aligned_depth_to_color/image_raw"

def _has(m: str) -> bool:
    try:
        __import__(m)
        return True
    except Exception:
        return False

def image_to_numpy(msg) -> np.ndarray:
    """sensor_msgs/Image -> ndarray without cv_bridge."""
    dt = {"rgb8": (np.uint8, 3), "bgr8": (np.uint8, 3), "mono8": (np.uint8, 1), "16UC1": (np.uint16, 1), "32FC1": (np.float32, 1)}
    if msg.encoding not in dt:
        raise ValueError(f"unsupported encoding {msg.encoding}")
    d, c = dt[msg.encoding]
    a = np.frombuffer(bytes(msg.data), d).reshape(msg.height, msg.width, c)
    return a[:, :, 0] if c == 1 else a

@dataclass
class Detections:
    t: float = 0.0
    people: list = field(default_factory=list)  # [{bbox, pose:{i:(x,y,vis)}, hands, depth_m}]
    faces: list = field(default_factory=list)  # [{bbox, embedding, depth_m}]
    backend: str = "null"

class Perceiver:
    name = "base"

    def available(self): return False
    def process(self, rgb: np.ndarray, depth_m: Optional[np.ndarray]) -> Detections: raise NotImplementedError

class NullPerceiver(Perceiver):
    name = "null"

    def available(self): return True
    def process(self, rgb, depth_m) -> Detections: return Detections(t=time.time(), backend=self.name)

class MediaPipePerceiver(Perceiver):
    """MediaPipe Pose + Face detection + Hands (CPU), lazily built so import never fails."""
    name = "mediapipe"

    def __init__(self): self._m = None
    def available(self): return _has("mediapipe")

    def process(self, rgb, depth_m) -> Detections:
        if self._m is None:
            import mediapipe as mp
            self._m = dict(pose=mp.solutions.pose.Pose(model_complexity=0), face=mp.solutions.face_detection.FaceDetection(0.5),
                           hands=mp.solutions.hands.Hands(max_num_hands=2, model_complexity=0))
        h, w = rgb.shape[:2]
        det = Detections(t=time.time(), backend=self.name)
        def z(cx, cy):
            """Depth (m) at an RGB-pixel centre, looked up in the depth image's own resolution; None for no depth / no reading (0, NaN, inf, negative)."""
            if depth_m is None or not (math.isfinite(cx) and math.isfinite(cy)):
                return None
            dh, dw = depth_m.shape[:2]
            v = float(depth_m[min(max(int(cy * dh / h), 0), dh - 1), min(max(int(cx * dw / w), 0), dw - 1)])
            return v if math.isfinite(v) and v > 0 else None
        pr = self._m["pose"].process(rgb)
        if pr.pose_landmarks:
            lm = pr.pose_landmarks.landmark
            xs, ys = [p.x * w for p in lm], [p.y * h for p in lm]
            det.people.append(dict(bbox=[min(xs), min(ys), max(xs), max(ys)], pose={i: (p.x, p.y, p.visibility) for i, p in enumerate(lm)},
                                   depth_m=z(np.mean(xs), np.mean(ys))))
        for f in self._m["face"].process(rgb).detections or []:
            b = f.location_data.relative_bounding_box
            bb = [b.xmin * w, b.ymin * h, (b.xmin + b.width) * w, (b.ymin + b.height) * h]
            det.faces.append(dict(bbox=bb, embedding=None, depth_m=z((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)))
        hr = self._m["hands"].process(rgb)
        if hr.multi_hand_landmarks and det.people:
            det.people[0]["hands"] = [[(p.x, p.y) for p in hl.landmark] for hl in hr.multi_hand_landmarks]
        return det

def auto_perceiver() -> Perceiver:
    mp = MediaPipePerceiver()
    return mp if mp.available() else NullPerceiver()

class Embedder:
    name, dim = "base", 0

    def embed(self, rgb: np.ndarray, bbox) -> np.ndarray: raise NotImplementedError

class SFaceEmbedder(Embedder):
    """OpenCV FaceRecognizerSF (128-d); needs cv2 + RKP_SFACE_ONNX."""
    name, dim = "sface", 128

    def __init__(self, onnx: str = os.environ.get("RKP_SFACE_ONNX", "")): self.onnx, self._r = onnx, None
    def available(self): return _has("cv2") and bool(self.onnx) and os.path.exists(self.onnx)

    def embed(self, rgb, bbox):
        import cv2
        if self._r is None:
            self._r = cv2.FaceRecognizerSF.create(self.onnx, "")
        x0, y0, x1, y1 = [int(v) for v in bbox]
        h, w = rgb.shape[:2]                                  # clamp to the frame (>= 1 px): a negative x1/y1 used to slice from the far edge, an empty crop crashed cv2.resize
        x0, y0 = min(max(x0, 0), w - 1), min(max(y0, 0), h - 1)
        x1, y1 = min(max(x1, x0 + 1), w), min(max(y1, y0 + 1), h)
        crop = cv2.resize(cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2BGR), (112, 112))
        return self._r.feature(crop).flatten().astype(np.float32)

class PixelEmbedder(Embedder):
    """Dependency-free 8x8 grayscale thumbnail embedding; dev/roundtrip only, NOT identity-grade."""
    name, dim = "pixel8x8", 64

    def embed(self, rgb, bbox):
        x0, y0, x1, y1 = [int(v) for v in bbox]
        c = rgb[max(y0, 0):max(y1, y0 + 1), max(x0, 0):max(x1, x0 + 1)].astype(np.float32).mean(axis=2)
        v = c[np.ix_(np.linspace(0, c.shape[0] - 1, 8).astype(int), np.linspace(0, c.shape[1] - 1, 8).astype(int))].flatten()
        v -= v.mean()
        return v / (np.linalg.norm(v) + 1e-9)

def auto_embedder() -> Embedder:
    s = SFaceEmbedder()
    return s if s.available() else PixelEmbedder()

def _unit(v: np.ndarray) -> np.ndarray: return v / (np.linalg.norm(v) + 1e-9)

class FaceDB:
    """SQLite enrolment + cosine match (SFace threshold ~0.363) over a lazily built unit-normalised float32 matrix cache per embedding dim."""

    def __init__(self, path: str = ":memory:", threshold: float = 0.363):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS faces(id INTEGER PRIMARY KEY AUTOINCREMENT, person_id TEXT, name TEXT, dim INTEGER, emb BLOB, t REAL)")
        self.threshold, self._lock, self._cache = threshold, threading.Lock(), None  # _cache: {dim: (float32 [n,dim], [person_id])}

    def enroll(self, person_id: str, emb: np.ndarray, name: str = ""):
        e = np.asarray(emb, np.float32).flatten()
        with self._lock:
            self.db.execute("INSERT INTO faces(person_id,name,dim,emb,t) VALUES(?,?,?,?,?)", (person_id, name, e.size, e.tobytes(), time.time()))
            self.db.commit()
            self._cache = None

    def clear(self):
        with self._lock:
            self.db.execute("DELETE FROM faces")
            self.db.commit()
            self._cache = None

    def _matrices(self) -> dict:
        with self._lock:
            if self._cache is None:
                g: dict = {}
                with np.errstate(all="ignore"):
                    for pid, dim, blob in self.db.execute("SELECT person_id,dim,emb FROM faces ORDER BY id"):
                        ids, rows = g.setdefault(dim, ([], []))
                        ids.append(pid)
                        rows.append(_unit(np.frombuffer(blob, np.float32)))
                self._cache = {d: (np.stack(rows).astype(np.float32), ids) for d, (ids, rows) in g.items()}
            return self._cache

    def match(self, emb: np.ndarray) -> tuple[Optional[str], float]:
        e = np.asarray(emb, np.float32).flatten()
        mat, ids = self._matrices().get(e.size, (None, None))
        if mat is None:
            return None, -1.0
        with np.errstate(all="ignore"):
            s = mat @ _unit(e)
        s = np.where(np.isnan(s), -np.inf, s)  # NaN rows / NaN queries can never match
        i = int(np.argmax(s))  # first enrolled row wins ties
        score = max(float(min(s[i], 1.0)), -1.0)
        return (ids[i], score) if score >= self.threshold else (None, score)

class PerceptionNode:
    """Subscribes colour+depth, runs the perceiver in a worker thread and keeps `latest()` Detections (pass `node` to share an executor)."""

    def __init__(self, perceiver: Optional[Perceiver] = None, embedder: Optional[Embedder] = None, facedb: Optional[FaceDB] = None,
                 node=None, max_hz: float = 5.0, color_topic: str = COLOR_TOPIC, depth_topic: str = DEPTH_TOPIC):
        import rclpy
        from sensor_msgs.msg import Image
        self.perceiver, self.embedder, self.facedb = perceiver or auto_perceiver(), embedder or auto_embedder(), facedb or FaceDB()
        self._own = node is None
        if self._own:
            if not rclpy.ok():
                rclpy.init()
            node = rclpy.create_node("rkp_io_perception")
        self.node, self._lock = node, threading.Lock()
        self._rgb = self._depth = None
        self.rgb_count = self.depth_count = 0
        self._det, self._period, self._run = Detections(), 1.0 / max_hz, True
        node.create_subscription(Image, color_topic, self._on_rgb, 5)
        node.create_subscription(Image, depth_topic, self._on_depth, 5)
        self._ths = [threading.Thread(target=self._work, daemon=True)]
        if self._own:
            self._ex = rclpy.executors.SingleThreadedExecutor()
            self._ex.add_node(node)
            self._ths.append(threading.Thread(target=self._ex.spin, daemon=True))
        for t in self._ths:
            t.start()

    def _on_rgb(self, m):
        a = image_to_numpy(m)
        with self._lock:
            self._rgb, self.rgb_count = a, self.rgb_count + 1

    def _on_depth(self, m):
        a = image_to_numpy(m)
        d = a.astype(np.float32) / (1000.0 if a.dtype == np.uint16 else 1.0)
        with self._lock:
            self._depth, self.depth_count = d, self.depth_count + 1

    def _work(self):
        while self._run:
            t0 = time.time()
            rgb, dep = self.frames()
            if rgb is not None:
                try:
                    det = self.perceiver.process(rgb, dep)
                    for f in det.faces:
                        if f.get("embedding") is None and self.embedder:
                            f["embedding"] = self.embedder.embed(rgb, f["bbox"])
                        if f.get("embedding") is not None:
                            f["person_id"], f["score"] = self.facedb.match(f["embedding"])
                    with self._lock:
                        self._det = det
                except Exception as e:  # perception must never kill the run
                    self.node.get_logger().warn(f"perceiver error: {e!r}")
            time.sleep(max(self._period - (time.time() - t0), 0.01))

    def latest(self) -> Detections:
        with self._lock:
            return self._det

    def frames(self):
        with self._lock:
            return self._rgb, self._depth

    def wait_frames(self, timeout: float = 8.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout and not (self.rgb_count and self.depth_count):
            time.sleep(0.05)
        return bool(self.rgb_count and self.depth_count)

    def enroll_largest_face(self, person_id: str, name: str = "") -> bool:
        det, (rgb, _) = self.latest(), self.frames()
        if not det.faces or rgb is None:
            return False
        f = max(det.faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
        self.facedb.enroll(person_id, f["embedding"] if f.get("embedding") is not None else self.embedder.embed(rgb, f["bbox"]), name)
        return True

    def close(self):
        """Idempotent: join worker + spin threads BEFORE destroy_node (destroying under a live rcl wait aborts); borrowed nodes are left alone."""
        if getattr(self, "_closed", False):
            return
        self._closed, self._run = True, False
        if self._own:
            try:
                self._ex.shutdown()
            except Exception:
                pass
        for t in self._ths:
            if t is not threading.current_thread():
                t.join(timeout=3.0)
        if self._own and not any(t.is_alive() for t in self._ths):  # leaking a node beats aborting under a live spin thread
            for fn in (lambda: self._ex.remove_node(self.node), self.node.destroy_node):
                try:
                    fn()
                except Exception:
                    pass

def status() -> dict:
    return {"mediapipe_wheel": _has("mediapipe"), "cv2_wheel": _has("cv2"), "sface_onnx": SFaceEmbedder().available(),
            "perceiver": auto_perceiver().name, "embedder": auto_embedder().name}
