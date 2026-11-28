import re
import sqlite3
import time
from collections import defaultdict, deque
from pathlib import Path
from threading import Lock, Thread

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent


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
            detector = cv.FaceDetectorYN.create(str(ROOT/"yunet.onnx"), "", (640,480))
            model = cv.FaceRecognizerSF.create(str(ROOT/"sface.onnx"), "")
            cap = cv.VideoCapture(0)
            if not cap.isOpened():
                raise RuntimeError("Camera 0 unavailable; close the standalone webcam demo.")
            cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Webcam stopped delivering frames.")
                now = time.monotonic()
                detector.setInputSize((frame.shape[1], frame.shape[0]))
                _, faces = detector.detect(frame)
                preview = frame.copy()
                entries = []
                for face in ([] if faces is None else faces):
                    x,y,w,h = map(int, face[:4])
                    if min(w,h) < 65:
                        entries.append((None, None, 0.0))
                        continue
                    crop = model.alignCrop(frame, face)
                    vec = model.feature(crop).flatten()
                    vec /= max(float(np.linalg.norm(vec)), 1e-8)
                    gray = cv.GaussianBlur(cv.cvtColor(crop, cv.COLOR_BGR2GRAY), (5,5), 0)
                    used = {row[0] for row in entries}
                    with self.lock:
                        matches = sorted(((float(t["vec"] @ vec), i)
                                          for i,t in self.tracks.items()
                                          if i not in used and now-t["time"] < 0.65),
                                         reverse=True)
                        stable = (matches and matches[0][0] > 0.52 and
                                  (len(matches)==1 or matches[0][0]-matches[1][0] > 0.06))
                        if stable:
                            i = matches[0][1]
                            t = self.tracks[i]
                            diff = cv.absdiff(gray, t["gray"])
                            mouth = float(diff[78:106, 29:85].mean())
                            cheek = float(diff[53:74, 23:89].mean())
                            motion = max(0.0, mouth-cheek)
                        else:
                            self.counter += 1
                            i = self.counter
                            t = {"samples": deque(maxlen=20), "votes": deque(maxlen=5)}
                            motion = 0.0
                        t["samples"].append(vec.copy())
                        t["votes"].append(self.name_for(vec))
                        name = t["votes"][-1]
                        if not name or t["votes"].count(name) < 3:
                            name = None
                        t.update(vec=vec, gray=gray, time=now, name=name)
                        self.tracks[i] = t
                    entries.append((i,name,motion))
                    cv.rectangle(preview,(x,y),(x+w,y+h),(80,220,100),2)
                    cv.putText(preview, name or "Guest", (x,max(20,y-6)),
                               cv.FONT_HERSHEY_SIMPLEX,0.65,(80,220,100),2)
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

    def scene(self, ended, pcm):
        audio = np.frombuffer(pcm, dtype="<i2").astype("float32")
        start = ended + 0.10 - len(audio)/16000
        with self.lock:
            history = [(ts,rows) for ts,rows in self.history if start <= ts <= ended]
            error = self.camera_error
        empty = {"visible": [], "speaker": None, "solo": None,
                 "status": error or "speaker uncertain"}
        if len(history) < 4:
            return empty
        last = history[-1][1]
        visible = [name or "unrecognized person" for _,name,_ in last]
        scores = []
        times = [ts for ts,_ in history]
        for i,name,_ in last:
            if i is None:
                continue
            movement = [next((m for k,_,m in rows if k == i), None)
                        for _,rows in history]
            valid = [j for j,m in enumerate(movement) if m is not None]
            if len(valid) < max(4, 0.70*len(times)):
                continue
            energy, motion = [], []
            for j in valid:
                end = max(0,min(len(audio),round((times[j]-start)*16000)))
                chunk = audio[max(0,end-1280):end]
                if len(chunk) >= 320:
                    energy.append(np.log1p(np.sqrt(np.mean(chunk*chunk))))
                    motion.append(movement[j])
            if len(motion)<4 or np.std(energy)<0.10 or np.std(motion)<0.35:
                continue
            corr = float(np.corrcoef(energy,motion)[0,1])
            if np.isfinite(corr) and np.percentile(motion,75)>1.2:
                scores.append((corr,i,name))
        scores.sort(reverse=True)
        winner = None
        if scores and scores[0][0] >= 0.45 and (
                len(scores)==1 or scores[0][0]-scores[1][0]>=0.22):
            winner = scores[0]
        # Require the same single face throughout enrollment, including small faces.
        solo = last[0][0] if len(last)==1 else None
        if not all(len(rows)==1 and rows[0][0]==solo for _,rows in history):
            solo = None
        return {"visible":visible, "speaker":winner[2] if winner else None,
                "solo":solo, "status":"likely visible speaker" if winner else "speaker uncertain"}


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
            track, name, _ = latest[0]
            if track is None or name is not None:
                return None
            if not all(len(rows) == 1 and rows[0][0] == track and rows[0][1] is None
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
                     and live[0][0]==i and len(t["samples"])>=3)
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
