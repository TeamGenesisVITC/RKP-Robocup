"""Unified, thread-safe scene + guest memory for the HRI agent loop (stdlib + numpy + sqlite3 only; rclpy optional and never imported here).

One `SceneMemory` (a single RLock) holds everything a voice turn needs, and `snapshot()` freezes it atomically:
  * guests    SQLite `guests(name PRIMARY KEY, drink, seat, notes, updated_at)` (own connection, `check_same_thread=False`, every statement under the lock)
  * people    live face tracks: embeddings are matched against the shared `perception.FaceDB`, unknown faces are tracked frame to frame by embedding cosine
  * objects   live (label, location, xyz) tracks, `camera_ok` (False: no frame yet, frame stale, `frame_ok=False`, or black frame)
  * dialogue  rolling `maxlen=8` history
`SceneSnapshot.guard_context()` builds a typed `guards.GuardContext` straight from that state (never from re-parsing text); `context_text()` renders the
same state as the MEMORY / SENSORS / Transcript block the LLM reads. `PerceptionSync` keeps the memory fresh from a `perception.PerceptionNode` (or any
callable) in a daemon thread, without ever touching a voice turn.

Lock order is always SceneMemory lock -> FaceDB lock (FaceDB never calls back), so the two cannot deadlock."""
from __future__ import annotations

import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Optional

import numpy as np

from . import guards as G
from . import perception as P

__all__ = ["DEFAULT_TASK", "SLOT_NAMES", "PersonTrack", "ObjectTrack", "SceneSnapshot", "SceneMemory", "PerceptionSync"]

SLOT_NAMES = ("name", "drink")
# Deliberately free of the words the guards' GPSR heuristics key on (pick / place / fetch / bring); "guest" selects the receptionist reading.
DEFAULT_TASK = "Receptionist: greet each guest and learn their name and favourite drink. Need: name, drink."
_PREPOSITIONS = ("on ", "in ", "at ", "inside ", "under ", "near ", "by ", "next ", "behind ", "above ")
MAX_VALUE_CHARS = 40                       # same bound as the grammar's slot strings


def _clean(v: Any, limit: int = MAX_VALUE_CHARS) -> Optional[str]:
    s = " ".join(str(v).split()).strip(" \t\r\n?!.,;:") if v is not None else ""
    return s[:limit] or None


def _emb(e: Any) -> Optional[np.ndarray]:
    if e is None:
        return None
    try:
        a = np.asarray(e, np.float32).flatten()
    except (TypeError, ValueError):
        return None
    return a if a.size and bool(np.all(np.isfinite(a))) else None


def _cos(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None or a.size != b.size:
        return -1.0
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / d if d > 1e-9 else -1.0


def _xyz(v: Any) -> Optional[tuple]:
    try:
        t = tuple(float(x) for x in v)
        return t if len(t) == 3 and all(np.isfinite(t)) else None
    except (TypeError, ValueError):
        return None


def _depth(xyz: Optional[tuple], depth_m: Any) -> Optional[float]:
    try:
        d = float(depth_m) if depth_m is not None else (xyz[2] if xyz else None)
    except (TypeError, ValueError):
        return None
    return d if d is not None and np.isfinite(d) and d > 0 else None


@dataclass
class PersonTrack:
    track_id: str                              # FaceDB person_id once identified, else "unk<N>" / "anon<i>"
    person_id: Optional[str] = None            # FaceDB identity (None = unknown face)
    name: Optional[str] = None
    xyz: Optional[tuple] = None
    depth_m: Optional[float] = None
    score: float = 0.0                         # FaceDB cosine of the last match (-1..1)
    first_seen: float = 0.0
    last_seen: float = 0.0
    embedding: Optional[np.ndarray] = None
    bbox: Optional[tuple] = None
    pending: dict = field(default_factory=dict)  # slots heard before the guest had a name; dropped with the track


@dataclass
class ObjectTrack:
    id: str
    label: str
    location: str = ""
    xyz: Optional[tuple] = None
    last_seen: float = 0.0


@dataclass(frozen=True)
class SceneSnapshot:
    """Immutable, atomically taken view of the scene (only live, non-stale tracks; none at all while the camera is blind)."""
    t: float
    task: str
    camera_ok: bool
    camera_reason: str
    people: tuple
    active: Optional[PersonTrack]
    objects: tuple
    caption: Optional[str]
    memory: dict                               # the active person's saved facts: name / drink / seat / notes (+ not-yet-saved pending slots)
    history: tuple                             # ((role, text), ...) oldest first

    def summary(self) -> dict:
        return {"camera_ok": self.camera_ok, "camera_reason": self.camera_reason, "memory": dict(self.memory),
                "active": self.active.name or self.active.track_id if self.active else None,
                "people": [(p.name or p.track_id) for p in self.people], "objects": [o.label for o in self.objects]}

    @property
    def slots_resolved(self) -> bool:
        return all(self.memory.get(k) for k in SLOT_NAMES)

    def _people_line(self) -> str:
        if not self.camera_ok:
            return f"unknown (camera offline: {self.camera_reason})"
        if not self.people:
            return "none in view"
        return "; ".join(f"{p.name or 'unknown person'}{' (active)' if self.active and p.track_id == self.active.track_id else ''}"
                         f"{f' at {p.depth_m:.1f} m' if p.depth_m else ''}" for p in self.people)

    def _objects_line(self) -> str:
        if not self.camera_ok:
            return f"unknown (camera offline: {self.camera_reason})"
        return ", ".join(o.label + (f" {o.location if o.location.startswith(_PREPOSITIONS) else 'on ' + o.location}" if o.location else "")
                         for o in self.objects) or "none"

    def context_text(self, utterance: str, asr_confidence: Optional[float] = None) -> str:
        """The MEMORY / SENSORS / HISTORY / Transcript block the LLM reads (same state as `guard_context`)."""
        mem = ", ".join(f"{k}={v}" for k, v in self.memory.items() if v)
        lines = [f"TASK: {self.task}", f"MEMORY: {mem or 'none'}", f"SENSORS people: {self._people_line()}", f"SENSORS objects: {self._objects_line()}"]
        if self.caption and self.camera_ok:
            lines.append(f"SENSORS scene: {self.caption}")
        if self.history:
            lines.append("HISTORY: " + " | ".join(f"{r}: {t[:100]}" for r, t in self.history[-6:]))
        conf = f" (ASR confidence {asr_confidence:.2f})" if isinstance(asr_confidence, (int, float)) and not isinstance(asr_confidence, bool) \
            and asr_confidence == asr_confidence else ""
        lines.append(f'Transcript{conf}: "{" ".join((utterance or "").split())}"')
        return "\n".join(lines)

    def guard_context(self, utterance: str, asr_confidence: Optional[float] = None, **overrides) -> G.GuardContext:
        """Typed `GuardContext` filled from live state: ASR confidence, `sensor_blind = not camera_ok`, memory of the active person, `slots_resolved`,
        visible objects (as typed `Detection`s, so the ambiguity gate sees the real scene) and the named people in view. Extra kwargs override a field."""
        dets = []
        for o in self.objects:
            *adjs, noun = o.label.split()
            dets.append(G.Detection(noun, tuple(adjs), o.location))
        kw = dict(task=self.task, utterance=utterance or "", memory={k: v for k, v in self.memory.items() if v and k in SLOT_NAMES},
                  needed_slots=SLOT_NAMES, detections=dets, people=[p.name for p in self.people if p.name], person_nearby=bool(self.people),
                  sensors=f"SENSORS people: {self._people_line()} SENSORS objects: {self._objects_line()}", asr_confidence=asr_confidence,
                  sensor_blind=not self.camera_ok, slots_resolved=True if self.slots_resolved else None)    # None = guards derive it from the decision's slots
        kw.update(overrides)
        return G.GuardContext(**kw)


class SceneMemory:
    def __init__(self, facedb: Optional["P.FaceDB"] = None, db_path: str = ":memory:", clock: Callable[[], float] = time.monotonic,
                 people_ttl: float = 3.0, object_ttl: float = 5.0, frame_ttl: float = 2.0, history_len: int = 8, brightness_floor: float = 0.0,
                 task: str = DEFAULT_TASK, track_threshold: Optional[float] = None, max_tracks: int = 16):
        self.facedb = facedb if facedb is not None else P.FaceDB()
        self._clock, self.people_ttl, self.object_ttl, self.frame_ttl = clock, float(people_ttl), float(object_ttl), float(frame_ttl)
        self.brightness_floor, self.task, self.max_tracks = float(brightness_floor), task, int(max_tracks)
        self.track_threshold = float(self.facedb.threshold if track_threshold is None else track_threshold)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(db_path, check_same_thread=False, timeout=10.0)
        if db_path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS guests(name TEXT PRIMARY KEY COLLATE NOCASE, drink TEXT, seat TEXT, notes TEXT, updated_at REAL)")
        self._db.commit()
        self._people: dict = {}
        self._objects: dict = {}
        self._caption: Optional[str] = None
        self._caption_t = 0.0
        self._hist: deque = deque(maxlen=int(history_len))
        self._cam_t: Optional[float] = None       # clock time of the last good frame
        self._cam_ok, self._brightness = False, None
        self._unk = 0

    # ------------------------------------------------------------------ guests (SQLite)
    def upsert_guest(self, name: str, drink: Optional[str] = None, seat: Optional[str] = None, notes: Optional[str] = None) -> Optional[dict]:
        """Insert or update a guest; a None field never erases a saved value. Names are case-insensitive keys (first spelling wins)."""
        name = _clean(name, 64)
        if not name:
            return None
        with self._lock:
            self._db.execute("INSERT INTO guests(name,drink,seat,notes,updated_at) VALUES(?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET "
                             "drink=COALESCE(excluded.drink,drink), seat=COALESCE(excluded.seat,seat), notes=COALESCE(excluded.notes,notes), "
                             "updated_at=excluded.updated_at", (name, _clean(drink), _clean(seat), _clean(notes, 200), time.time()))
            self._db.commit()
            return self.get_guest(name)

    def get_guest(self, name: Optional[str]) -> Optional[dict]:
        if not name:
            return None
        with self._lock:
            r = self._db.execute("SELECT name,drink,seat,notes,updated_at FROM guests WHERE name=?", (str(name),)).fetchone()
        return dict(zip(("name", "drink", "seat", "notes", "updated_at"), r)) if r else None

    def guests(self) -> list:
        with self._lock:
            rows = self._db.execute("SELECT name,drink,seat,notes,updated_at FROM guests ORDER BY updated_at").fetchall()
        return [dict(zip(("name", "drink", "seat", "notes", "updated_at"), r)) for r in rows]

    def _name_for(self, pid: str) -> str:
        """Display name for a FaceDB person_id: the guest row, else the name stored with the enrolment, else the id itself."""
        if g := self.get_guest(pid):
            return g["name"]
        try:                                    # an identity enrolled elsewhere (e.g. PerceptionNode.enroll_largest_face(pid, name))
            with self.facedb._lock:
                r = self.facedb.db.execute("SELECT name FROM faces WHERE person_id=? AND name!='' ORDER BY id DESC LIMIT 1", (pid,)).fetchone()
            if r and r[0]:
                return r[0]
        except Exception:
            pass
        return pid

    # ------------------------------------------------------------------ camera state
    def _note_frame_locked(self, now: float, ok: bool, brightness: Optional[float]) -> None:
        self._cam_ok = bool(ok)
        if ok:
            self._cam_t, self._brightness = now, (float(brightness) if brightness is not None else None)
        else:
            self._brightness = None

    def note_frame(self, ok: bool = True, brightness: Optional[float] = None) -> None:
        with self._lock:
            self._note_frame_locked(self._clock(), ok, brightness)

    def _camera_locked(self, now: float) -> tuple:
        if self._cam_t is None:
            return False, "no frame received"
        if not self._cam_ok:
            return False, "frame not ok"
        if now - self._cam_t > self.frame_ttl:
            return False, f"frame stale ({now - self._cam_t:.1f}s)"
        if self._brightness is not None and self._brightness <= self.brightness_floor:
            return False, "black frame"
        return True, "ok"

    @property
    def camera_ok(self) -> bool:
        with self._lock:
            return self._camera_locked(self._clock())[0]

    # ------------------------------------------------------------------ live people
    def _expire_locked(self, now: float) -> None:
        for d, ttl in ((self._people, self.people_ttl), (self._objects, self.object_ttl)):
            for k in [k for k, v in d.items() if now - v.last_seen > ttl]:
                del d[k]
        if self._caption is not None and now - self._caption_t > self.object_ttl:
            self._caption = None

    def _key_locked(self, pid: Optional[str], emb: Optional[np.ndarray], seen: set, idx: int) -> Optional[str]:
        if pid:
            return pid if pid not in seen else None           # the same identity twice in one frame: keep the first
        if emb is None:
            return f"anon{idx}"
        best, best_s = None, self.track_threshold
        for k, t in self._people.items():
            if t.person_id is None and k not in seen and (s := _cos(emb, t.embedding)) >= best_s:
                best, best_s = k, s
        if best is None:
            self._unk += 1
            best = f"unk{self._unk}"
        return best

    def update_people(self, detections, frame_ok: bool = True, brightness: Optional[float] = None) -> list:
        """Fold one perception result in. `detections`: `perception.Detections` or a list of face dicts {embedding, bbox, depth_m, xyz}.
        Every embedding is matched against the FaceDB; a hit resolves the name, a miss becomes (or continues) an "unknown" track.
        `frame_ok=False` only marks the camera bad: tracks are left to expire by TTL. Returns the live person track ids seen this frame."""
        faces = list(getattr(detections, "faces", detections) or [])
        now, out = self._clock(), []
        with self._lock:
            self._note_frame_locked(now, frame_ok, brightness)
            self._expire_locked(now)
            if not frame_ok:
                return out
            seen: set = set()
            for i, f in enumerate(faces):
                if not isinstance(f, dict):
                    continue
                emb = _emb(f.get("embedding"))
                pid, score = self.facedb.match(emb) if emb is not None else (f.get("person_id"), f.get("score") or 0.0)
                key = self._key_locked(pid, emb, seen, i)
                if key is None:
                    continue
                seen.add(key)
                xyz = _xyz(f.get("xyz"))
                t = self._people.get(key) or PersonTrack(key, first_seen=now)
                t.person_id, t.name = pid, (self._name_for(pid) if pid else None)
                t.xyz, t.depth_m, t.score, t.last_seen = xyz, _depth(xyz, f.get("depth_m")), float(score), now
                t.embedding = emb if emb is not None else t.embedding
                t.bbox = tuple(f["bbox"]) if f.get("bbox") is not None and len(f["bbox"]) == 4 else t.bbox
                self._people[key] = t
                out.append(key)
            while len(self._people) > self.max_tracks:           # runaway detector: drop the stalest
                del self._people[min(self._people, key=lambda k: self._people[k].last_seen)]
        return out

    def _active_locked(self, now: float) -> Optional[PersonTrack]:
        live = [t for t in self._people.values() if now - t.last_seen <= self.people_ttl]
        return min(live, key=lambda t: (t.depth_m if t.depth_m else float("inf"), -t.last_seen)) if live else None

    def active_person(self) -> Optional[PersonTrack]:
        """The closest live person (by depth; no depth = most recently seen). A copy: safe to read without the lock."""
        with self._lock:
            t = self._active_locked(self._clock())
            return replace(t, pending=dict(t.pending)) if t else None

    def enroll_active_person(self, name: str, track_id: Optional[str] = None) -> Optional[str]:
        """Enrol the active UNKNOWN face under `name` (FaceDB person_id = the guest name), link it to the guest row and carry over pending slots.
        `track_id` pins the person the caller saw (a turn's snapshot) so a different face that walked in meanwhile is never enrolled.
        Returns the person_id, or None (nobody live / no embedding / the face already belongs to someone: never relabelled)."""
        name = _clean(name, 64)
        if not name:
            return None
        with self._lock:
            now = self._clock()
            ap = self._active_locked(now) if track_id is None else self._people.get(track_id)
            if ap is not None and now - ap.last_seen > self.people_ttl:
                ap = None
            if ap is None or ap.embedding is None:
                return None
            if ap.name:
                return ap.person_id if ap.name.lower() == name.lower() else None
            g = self.upsert_guest(name)
            pid = g["name"]                                       # canonical spelling of an existing guest, else `name`
            self.facedb.enroll(pid, ap.embedding, pid)
            self._people.pop(ap.track_id, None)
            ap.track_id, ap.person_id, ap.name, ap.score = pid, pid, pid, 1.0
            self._people[pid] = ap
            if ap.pending:
                self.upsert_guest(pid, **{k: v for k, v in ap.pending.items() if k in ("drink", "seat", "notes")})
                ap.pending.clear()
            return pid

    def note_active(self, slot: str, value: str, track_id: Optional[str] = None) -> bool:
        """Remember a slot said by a not-yet-named guest on their live track (saved to SQLite when they are enrolled)."""
        v = _clean(value)
        with self._lock:
            t = self._people.get(track_id) if track_id else self._active_locked(self._clock())
            if t is None or not v or slot not in SLOT_NAMES or slot == "name":
                return False
            t.pending[slot] = v
            return True

    # ------------------------------------------------------------------ live objects
    def update_objects(self, objects: Iterable, caption: Optional[str] = None, frame_ok: bool = True, brightness: Optional[float] = None) -> list:
        """Fold one object-detection result in. Items: {"label","location","xyz","id"} dicts or plain label strings. Returns the object ids seen."""
        now, out = self._clock(), []
        with self._lock:
            self._note_frame_locked(now, frame_ok, brightness)
            self._expire_locked(now)
            if not frame_ok:
                return out
            for o in objects or ():
                o = {"label": o} if isinstance(o, str) else o
                label = " ".join(str((o or {}).get("label") or (o or {}).get("name") or "").lower().split())
                if not label:
                    continue
                loc = " ".join(str(o.get("location") or o.get("loc") or "").lower().split())
                oid = str(o.get("id") or f"{label}@{loc}")
                self._objects[oid] = ObjectTrack(oid, label, loc, _xyz(o.get("xyz")), now)
                out.append(oid)
            if caption is not None:
                self._caption, self._caption_t = (_clean(caption, 200), now)
        return out

    # ------------------------------------------------------------------ dialogue
    def add_turn(self, role: str, text: str, meta: Optional[dict] = None) -> None:
        with self._lock:
            self._hist.append({"role": str(role), "text": " ".join(str(text or "").split()), "meta": dict(meta or {}), "t": self._clock()})

    def history(self) -> list:
        with self._lock:
            return [dict(h) for h in self._hist]

    # ------------------------------------------------------------------ snapshot
    def snapshot(self) -> SceneSnapshot:
        """One consistent view of vision + people + SQLite memory + history, taken under a single lock acquisition."""
        with self._lock:
            now = self._clock()
            self._expire_locked(now)
            cam_ok, why = self._camera_locked(now)
            people = tuple(sorted((replace(t, pending=dict(t.pending)) for t in self._people.values()), key=lambda t: (t.depth_m or 1e9, -t.last_seen))) \
                if cam_ok else ()
            ap = self._active_locked(now) if cam_ok else None
            active = replace(ap, pending=dict(ap.pending)) if ap else None
            objects = tuple(replace(o) for o in sorted(self._objects.values(), key=lambda o: (o.label, o.location))) if cam_ok else ()
            mem: dict = {}
            if active is not None:
                if active.name:
                    g = self.get_guest(active.name) or {}
                    mem = {"name": active.name, **{k: g[k] for k in ("drink", "seat", "notes") if g.get(k)}}
                for k, v in active.pending.items():
                    mem.setdefault(k, v)
            return SceneSnapshot(now, self.task, cam_ok, why, people, active, objects, self._caption if cam_ok else None, mem,
                                 tuple((h["role"], h["text"]) for h in self._hist))

    def close(self) -> None:
        with self._lock:
            try:
                self._db.close()
            except Exception:
                pass


class PerceptionSync:
    """Daemon thread that polls a perception source at `hz` and folds it into a `SceneMemory`, so voice turns never wait on vision.

    `source` is either a `perception.PerceptionNode`-like object (`latest()`, `frames()`, optional `rgb_count`) or a callable returning
    {"people": Detections|list, "objects": [...], "caption": str, "frame_ok": bool, "brightness": float}. For a node, brightness is the mean RGB of the
    newest frame (black frame -> camera blind), a detection older than the memory's `frame_ttl` is ignored, and `object_fn(rgb) -> list` optionally supplies
    objects (the node has no object detector). A poll that raises is counted in `errors`, never kills the thread."""

    def __init__(self, memory: SceneMemory, source, hz: float = 4.0, object_fn: Optional[Callable] = None, wall_clock: Callable[[], float] = time.time):
        if hz <= 0:
            raise ValueError("hz must be > 0")
        self.memory, self.source, self.hz, self.object_fn, self._wall = memory, source, float(hz), object_fn, wall_clock
        self._stop, self._thread, self._last_count = threading.Event(), None, None
        self.polls = self.errors = 0
        self.last_error: Optional[str] = None

    def _poll_node(self, node) -> dict:
        rgb, _ = node.frames()
        if rgb is None:
            self.memory.note_frame(False)
            return {"frame_ok": False}
        count = getattr(node, "rgb_count", None)
        if count is not None and count == self._last_count:
            return {"skipped": "no_new_frame"}                  # camera stalled: let the TTLs age it out rather than refreshing old data
        self._last_count = count
        bright = float(np.mean(rgb[::8, ::8]))
        det = node.latest()
        fresh = det is not None and self._wall() - float(getattr(det, "t", 0.0)) <= self.memory.frame_ttl
        self.memory.update_people(det if fresh else [], True, brightness=bright)
        if self.object_fn is not None:
            self.memory.update_objects(self.object_fn(rgb) or [], frame_ok=True, brightness=bright)
        return {"frame_ok": True, "brightness": bright, "faces": len(det.faces) if fresh else 0}

    def poll_once(self) -> dict:
        """One synchronous poll (also what the daemon thread runs, and what a `look` tool call uses)."""
        try:
            if hasattr(self.source, "frames") and hasattr(self.source, "latest"):
                r = self._poll_node(self.source)
            else:
                r = dict(self.source() or {})
                ok, br = r.get("frame_ok", True), r.get("brightness")
                if "people" in r or ok is False:
                    self.memory.update_people(r.get("people") or [], ok, brightness=br)
                if "objects" in r or "caption" in r:
                    self.memory.update_objects(r.get("objects") or [], caption=r.get("caption"), frame_ok=ok, brightness=br)
            self.polls += 1
            return r
        except Exception as e:
            self.errors, self.last_error = self.errors + 1, repr(e)
            return {"error": repr(e)}

    def _run(self) -> None:
        period = 1.0 / self.hz
        while not self._stop.is_set():
            t0 = time.perf_counter()
            self.poll_once()
            self._stop.wait(max(period - (time.perf_counter() - t0), 0.0))

    def start(self) -> "PerceptionSync":
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="perception-sync", daemon=True)
            self._thread.start()
        return self

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def join(self, timeout: Optional[float] = None) -> bool:
        """Wait for the thread to end (call `stop()` first). True when it is gone."""
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)
        return not self.running

    def stop(self, timeout: float = 3.0) -> bool:
        """Signal the loop and join it. Idempotent; True when the thread has exited."""
        self._stop.set()
        return self.join(timeout)

    def __enter__(self) -> "PerceptionSync":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
