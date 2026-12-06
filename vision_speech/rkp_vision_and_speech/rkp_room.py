import re
import sqlite3
import time
from collections import defaultdict, deque
from pathlib import Path
from threading import Lock, Thread
from typing import NamedTuple

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
MOUTH_MOTION_WINDOW = 0.30
MAX_VISION_AGE = 0.25
MOUTH_MOTION_THRESHOLD = 1.8
MAX_SIDE_OFFSET = 0.30
FACE_DETECTION_CONFIDENCE = 0.78
MIN_FACE_SIZE = 48


class FaceObservation(NamedTuple):
    track: int | None
    name: str | None
    mouth_motion: float
    facing: bool


def faces_robot(face):
    landmarks = face[4:14].reshape(5, 2)
    if not np.isfinite(landmarks).all():
        return False
    right_eye, left_eye, nose, right_mouth, left_mouth = landmarks
    across = left_eye - right_eye
    eye_span_squared = float(across @ across)
    if eye_span_squared < 1:
        return False
    if (left_mouth - right_mouth) @ across < 0.20 * eye_span_squared:
        return False
    # Compare only the lateral positions in face coordinates. Looking down
    # compresses the eye-to-mouth distance without making it a sideways look.
    eyes = (right_eye + left_eye) / 2
    mouth = (right_mouth + left_mouth) / 2
    nose_offset = abs((nose - (eyes + mouth) / 2) @ across)
    mouth_offset = abs((mouth - eyes) @ across)
    return max(nose_offset, 0.60 * mouth_offset) <= MAX_SIDE_OFFSET * eye_span_squared


def box_overlap(first, second):
    x, y, w, h = first
    other_x, other_y, other_w, other_h = second
    width = max(0, min(x + w, other_x + other_w) - max(x, other_x))
    height = max(0, min(y + h, other_y + other_h) - max(y, other_y))
    intersection = width * height
    return intersection / (w * h + other_w * other_h - intersection)


def mouth_motion(gray, samples, now):
    # A short comparison interval catches lip movement that is too subtle
    # between consecutive camera frames.
    ts, previous = next(((ts, image) for ts, image in reversed(samples) if now - ts >= 0.06),
                        samples[-1])
    if now - ts > MAX_VISION_AGE:
        return 0.0
    diff = cv.absdiff(gray, previous)
    mouth = float(diff[78:106, 29:85].mean())
    cheek = float(diff[53:74, 23:89].mean())
    return max(0.0, mouth - cheek)


class Room:
    def __init__(self):
        self.lock = Lock()
        self.history = deque()
        self.tracks = {}
        self.counter = 0
        self.pending = None
        self.greeted = set()
        self.camera_error = None
        self.dbpath = ROOT / "faces.sqlite3"
        with sqlite3.connect(self.dbpath) as db:
            db.execute("CREATE TABLE IF NOT EXISTS faces "
                       "(name TEXT COLLATE NOCASE, vector BLOB NOT NULL)")
            self.gallery = defaultdict(list)
            for name, blob in db.execute("SELECT name, vector FROM faces"):
                self.gallery[name].append(np.frombuffer(blob, dtype="float32"))
        old = ROOT / "dhruv.npy"
        if old.exists() and not any(n.casefold() == "dhruv" for n in self.gallery):
            self.gallery["Dhruv"] = list(np.load(old, allow_pickle=False))
        Thread(target=self.camera, daemon=True).start()

    def name_for(self, vec):
        ranked = sorted(((max(float(v @ vec) for v in refs), name)
                         for name, refs in self.gallery.items()), reverse=True)
        if not ranked or ranked[0][0] < 0.50:
            return None
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.06:
            return None
        return ranked[0][1]

    def camera(self):
        cap = None
        try:
            detector = cv.FaceDetectorYN.create(
                str(ROOT / "yunet.onnx"), "", (640,480), FACE_DETECTION_CONFIDENCE
            )
            model = cv.FaceRecognizerSF.create(str(ROOT/"sface.onnx"), "")
            cap = cv.VideoCapture(0)
            if not cap.isOpened():
                raise RuntimeError("Camera 0 unavailable; close the standalone webcam demo.")
            cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
            image_size = None
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Webcam stopped delivering frames.")
                now = time.monotonic()
                height, width = frame.shape[:2]
                if image_size != (width, height):
                    image_size = (width, height)
                    detector.setInputSize(image_size)
                _, faces = detector.detect(frame)
                detections = [] if faces is None else faces
                preview = frame.copy()
                entries = []
                for face in detections:
                    x,y,w,h = map(int, face[:4])
                    box = (x,y,w,h)
                    if min(w,h) < MIN_FACE_SIZE:
                        entries.append(FaceObservation(None, None, 0.0, False))
                        cv.putText(preview, "Face too small", (x,max(20,y-6)),
                                   cv.FONT_HERSHEY_SIMPLEX,0.5,(0,190,255),1)
                        continue
                    facing = faces_robot(face)
                    crop = model.alignCrop(frame, face)
                    vec = model.feature(crop).flatten()
                    vec /= max(float(np.linalg.norm(vec)), 1e-8)
                    gray = cv.GaussianBlur(cv.cvtColor(crop, cv.COLOR_BGR2GRAY), (5,5), 0)
                    used = {row.track for row in entries}
                    with self.lock:
                        matches = sorted(((float(t["vec"] @ vec), i)
                                          for i,t in self.tracks.items()
                                          if i not in used and now-t["time"] < 0.65),
                                         reverse=True)
                        stable = (matches and matches[0][0] > 0.52 and
                                  (len(matches)==1 or matches[0][0]-matches[1][0] > 0.06))
                        same_location = False
                        if not stable and len(detections) == 1 and len(matches) == 1:
                            score, track_id = matches[0]
                            previous = self.tracks[track_id]
                            same_location = (score >= 0.25 and now-previous["time"] <= MAX_VISION_AGE
                                             and box_overlap(box, previous["box"]) >= 0.45)
                        if stable or same_location:
                            i = matches[0][1]
                            t = self.tracks[i]
                            if t["facing"] != facing:
                                t["motion_frames"].clear()
                            motion = mouth_motion(gray, t["motion_frames"], now) if t["motion_frames"] else 0.0
                        else:
                            self.counter += 1
                            i = self.counter
                            t = {"samples": deque(maxlen=20), "votes": deque(maxlen=5),
                                 "motion_frames": deque(maxlen=8)}
                            motion = 0.0
                        t["samples"].append(vec.copy())
                        t["votes"].append(self.name_for(vec))
                        name = t["votes"][-1]
                        if not name or t["votes"].count(name) < 3:
                            name = None
                        t["motion_frames"].append((now, gray))
                        t.update(vec=vec, box=box, time=now, name=name, facing=facing)
                        self.tracks[i] = t
                    entries.append(FaceObservation(i, name, motion, facing))
                    color = (80,220,100) if facing else (0,190,255)
                    state = "Facing" if facing else "Away"
                    label = f"{name or 'Guest'} | {state}"
                    cv.rectangle(preview,(x,y),(x+w,y+h),color,2)
                    cv.putText(preview, label, (x,max(20,y-6)),
                               cv.FONT_HERSHEY_SIMPLEX,0.5,color,1)
                with self.lock:
                    self.history.append((now,entries))
                    while self.history and now-self.history[0][0] > 32:
                        self.history.popleft()
                    self.tracks = {i:t for i,t in self.tracks.items() if now-t["time"] < 2}
                cv.imshow("RKP | vision + speech", preview)
                if cv.waitKey(1) & 255 == 27:
                    break
        except Exception as exc:
            print("Vision unavailable:", exc, flush=True)
        finally:
            with self.lock:
                self.history.clear()
                self.tracks.clear()
                self.camera_error = "Camera offline"
            if cap is not None:
                cap.release()
            cv.destroyAllWindows()

    def addressing(self, now):
        with self.lock:
            if not self.history or now - self.history[-1][0] > MAX_VISION_AGE:
                return frozenset(), frozenset()
            latest = self.history[-1][1]
            recent = []
            for ts, rows in reversed(self.history):
                if now - ts > MOUTH_MOTION_WINDOW:
                    break
                recent.append({row.track: row for row in rows if row.track is not None})

        facing = frozenset(row.track for row in latest if row.facing)
        moving = set()
        for face in latest:
            if face.track is None:
                continue
            motion_count = 0
            for snapshot in recent:
                previous = snapshot.get(face.track)
                if previous is None or previous.facing != face.facing:
                    break
                if previous.mouth_motion >= MOUTH_MOTION_THRESHOLD:
                    motion_count += 1
                    if motion_count == 2:
                        moving.add(face.track)
                        break
        return facing, frozenset(moving)

    def scene(self, ended, pcm, speaker_track):
        start = ended + 0.10 - len(pcm)/32000
        with self.lock:
            history = [(ts,rows) for ts,rows in self.history if start <= ts <= ended]
            error = self.camera_error
        empty = {"visible": [], "speaker": None, "solo": None,
                 "status": error or "speaker uncertain"}
        if len(history) < 4:
            return empty
        last = history[-1][1]
        visible = [row.name or "unrecognized person" for row in last]
        speaker = None
        if speaker_track is not None:
            speaker = next((row for row in last if row.track == speaker_track), None)
        # Require the same single face throughout enrollment, including small faces.
        solo = last[0].track if len(last)==1 and last[0].track == speaker_track else None
        if not all(len(rows)==1 and rows[0].track==solo for _,rows in history):
            solo = None
        return {"visible":visible, "speaker":speaker.name if speaker else None,
                "solo":solo, "status":"likely visible speaker" if speaker else "speaker uncertain"}


    def newcomer_greeting(self, now, can_speak):
        with self.lock:
            if not self.history or now - self.history[-1][0] > 0.7:
                return None
            latest = self.history[-1][1]
            if not latest:
                if getattr(self, "_empty_since", None) is None:
                    self._empty_since = now
                if now - self._empty_since >= 8:
                    self._guest_greeted = False
                return None
            self._empty_since = None
            if not can_speak or getattr(self, "_guest_greeted", False) or self.pending:
                return None
            recent = [(ts, rows) for ts, rows in self.history if now-ts <= 2.5]
            if len(recent) < 6 or recent[-1][0] - recent[0][0] < 2:
                return None
            if len(latest) != 1:
                return None
            face = latest[0]
            if face.track is None or face.name is not None:
                return None
            if not all(len(rows) == 1 and rows[0].track == face.track and rows[0].name is None
                       for _, rows in recent):
                return None
            self._guest_greeted = True
            return "Hey, I don't think we've met. What's your name?"

    def enrollment(self, words, scene):
        text = words.strip().rstrip(".!?। ").strip()
        intro = re.fullmatch(
            r"(?:my name is|you can call me|remember my face as|मेरा नाम)\s+(.+?)"
            r"(?:\s+है)?", text, re.I)
        yes = text.casefold() in {"yes","yes please","yes, please","sure","हाँ","हां","जी हाँ"}
        no = text.casefold() in {"no","no thanks","नहीं"}
        with self.lock:
            now = time.monotonic()
            i = scene["solo"]
            t = self.tracks.get(i)
            # Require a currently visible, single person as well as a single-person turn.
            live = self.history[-1][1] if self.history else []
            ready = (t is not None and now-t["time"] < 0.65 and len(live)==1
                     and live[0].track==i and len(t["samples"])>=3)
            if self.pending and (now > self.pending[2] or not ready or self.pending[0]!=i):
                self.pending = None
            if self.pending and (yes or no):
                _, name, _ = self.pending
                self.pending = None
                if no:
                    return "Okay, I won't save your face."
                if any(n.casefold()==name.casefold() for n in self.gallery):
                    return "That name already has a profile. Please use a different name."
                refs = [v.copy() for v in list(t["samples"])[::3]]
                with sqlite3.connect(self.dbpath) as db:
                    db.executemany("INSERT INTO faces VALUES (?,?)",
                                   [(name,v.tobytes()) for v in refs])
                self.gallery[name] = refs
                return f"Nice to meet you, {name}. I'll recognize you next time."
            if intro:
                name = intro.group(1).strip()
                if not 1 <= len(name) <= 45 or len(name.split())>4:
                    return "What short name should I use?"
                if not ready:
                    return "For face enrollment, please face the camera one at a time and tell me your name again."
                if t.get("name"):
                    return f"I already recognize you as {t['name']}."
                self.pending = (i,name,now+25)
                return f"Hi {name}. Should I save your face on this laptop so I can recognize you next time?"
            if self.pending:
                self.pending = None
        return None
