"""Robin world-state modules: speaker voice DB, face ID smoothing, world model,
episodic memory and a semantic endpointer.

All classes are thread-safe (one lock per instance; SQLite connections are
opened with check_same_thread=False and only used under that lock).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from collections import deque
from typing import Optional

import numpy as np

DEFAULT_SPEAKER_MODEL = r"C:\robin\models\stt\speaker\nemo_en_speakerverification_speakernet.onnx"
DEFAULT_WORLD_PATH = r"C:\robin\models\world.json"
SR = 16000
MIN_VOICED_S = 0.5


def _unit(v: np.ndarray) -> Optional[np.ndarray]:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-8:
        return None
    return v / n


def voiced_seconds(audio: np.ndarray, sr: int = SR, frame_ms: int = 20) -> float:
    """Energy-based voiced duration: frames whose RMS exceeds an adaptive floor."""
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    hop = int(sr * frame_ms / 1000)
    n = len(a) // hop
    if n == 0:
        return 0.0
    rms = np.sqrt(np.mean(a[: n * hop].reshape(n, hop) ** 2, axis=1))
    floor = max(0.005, 0.05 * float(rms.max()))
    return float(np.count_nonzero(rms > floor)) * frame_ms / 1000.0


# --------------------------------------------------------------------------
# 1. Speaker voice DB
# --------------------------------------------------------------------------
class SpeakerVoiceDB:
    def __init__(self, db_path: str, model_path: str = DEFAULT_SPEAKER_MODEL,
                 threshold: float = 0.52, num_threads: int = 2):
        self.db_path = db_path
        self.model_path = model_path
        self.threshold = float(threshold)
        self._lock = threading.RLock()
        self._extractor = None
        self.load_error: Optional[str] = None
        self.dim = 0
        try:
            if not os.path.isfile(model_path):
                raise FileNotFoundError(model_path)
            import sherpa_onnx  # noqa: WPS433
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=model_path, num_threads=int(num_threads), debug=False, provider="cpu")
            ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            self.dim = int(ex.dim)
            self._extractor = ex
        except Exception as e:  # missing file, missing package, bad model
            self.load_error = f"{type(e).__name__}: {e}"
        d = os.path.dirname(os.path.abspath(db_path))
        os.makedirs(d, exist_ok=True)
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        with self._lock:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS speakers(id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "name TEXT NOT NULL, dim INTEGER NOT NULL, emb BLOB NOT NULL, t REAL NOT NULL)")
            self._db.commit()

    @property
    def available(self) -> bool:
        return self._extractor is not None

    def extract(self, audio_f32_16k: np.ndarray) -> Optional[np.ndarray]:
        if not self.available or audio_f32_16k is None:
            return None
        a = np.ascontiguousarray(np.asarray(audio_f32_16k, dtype=np.float32).reshape(-1))
        if a.size == 0 or not np.all(np.isfinite(a)) or voiced_seconds(a) < MIN_VOICED_S:
            return None
        with self._lock:
            s = self._extractor.create_stream()
            s.accept_waveform(SR, a)
            s.input_finished()
            if not self._extractor.is_ready(s):
                return None
            emb = self._extractor.compute(s)
        return _unit(np.asarray(emb, dtype=np.float32))

    def enroll(self, name: str, audio_f32_16k: np.ndarray) -> dict:
        name = (name or "").strip()
        if not name:
            return {"ok": False, "error": "empty name"}
        if not self.available:
            return {"ok": False, "error": f"speaker model unavailable ({self.load_error})"}
        emb = self.extract(audio_f32_16k)
        if emb is None:
            return {"ok": False, "error": f"need >= {MIN_VOICED_S} s of voiced 16 kHz audio"}
        with self._lock:
            self._db.execute("INSERT INTO speakers(name, dim, emb, t) VALUES (?,?,?,?)",
                             (name, int(emb.size), emb.astype(np.float32).tobytes(), time.time()))
            self._db.commit()
            n = self._db.execute("SELECT COUNT(*) FROM speakers WHERE name=?", (name,)).fetchone()[0]
        return {"ok": True, "name": name, "samples": int(n)}

    def _rows(self) -> list[tuple[str, np.ndarray]]:
        with self._lock:
            rows = self._db.execute("SELECT name, dim, emb FROM speakers").fetchall()
        out = []
        for name, dim, blob in rows:
            v = np.frombuffer(blob, dtype=np.float32)
            if v.size == dim:
                out.append((name, v))
        return out

    def identify(self, audio_f32_16k: np.ndarray,
                 threshold: Optional[float] = None) -> tuple[Optional[str], float]:
        thr = self.threshold if threshold is None else float(threshold)
        emb = self.extract(audio_f32_16k)
        if emb is None:
            return None, 0.0
        best_name, best = None, -1.0
        for name, v in self._rows():
            if v.size != emb.size:
                continue
            s = float(np.dot(emb, v))
            if s > best:
                best_name, best = name, s
        if best_name is None:
            return None, 0.0
        return (best_name, best) if best >= thr else (None, best)

    def list_speakers(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._db.execute(
                "SELECT DISTINCT name FROM speakers ORDER BY name").fetchall()]

    def clear(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM speakers")
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()


# --------------------------------------------------------------------------
# 2. Face ID temporal smoother
# --------------------------------------------------------------------------
class _Track:
    __slots__ = ("shown", "shown_score", "cand", "cand_n", "embs")

    def __init__(self, emb_window: int):
        self.shown: Optional[str] = None
        self.shown_score = 0.0
        self.cand: Optional[str] = None
        self.cand_n = 0
        self.embs: deque = deque(maxlen=emb_window)


class FaceTemporalSmoother:
    """Flip a track's displayed identity only after `confirm_frames` consecutive
    frames agree on the new name (None = unknown counts as a name)."""

    def __init__(self, confirm_frames: int = 2, emb_window: int = 3):
        self.confirm_frames = max(1, int(confirm_frames))
        self.emb_window = max(1, int(emb_window))
        self._tracks: dict[str, _Track] = {}
        self._lock = threading.Lock()

    def update(self, track_id: str, raw_name: Optional[str], score: float,
               emb: Optional[np.ndarray]) -> tuple[Optional[str], float]:
        with self._lock:
            tr = self._tracks.get(track_id)
            if tr is None:
                tr = self._tracks[track_id] = _Track(self.emb_window)
            if emb is not None:
                u = _unit(emb)
                if u is not None:
                    if tr.embs and tr.embs[-1].size != u.size:
                        tr.embs.clear()
                    tr.embs.append(u)
            if raw_name == tr.shown:
                tr.cand, tr.cand_n = None, 0
                tr.shown_score = float(score)
                return tr.shown, tr.shown_score
            if raw_name == tr.cand and tr.cand_n > 0:
                tr.cand_n += 1
            else:
                tr.cand, tr.cand_n = raw_name, 1
            if tr.cand_n >= self.confirm_frames:
                tr.shown, tr.shown_score = tr.cand, float(score)
                tr.cand, tr.cand_n = None, 0
            return tr.shown, tr.shown_score

    def averaged_embedding(self, track_id: str) -> Optional[np.ndarray]:
        with self._lock:
            tr = self._tracks.get(track_id)
            if tr is None or not tr.embs:
                return None
            return _unit(np.mean(np.stack(list(tr.embs)), axis=0))

    def drop(self, track_id: str) -> None:
        with self._lock:
            self._tracks.pop(track_id, None)

    def clear(self) -> None:
        with self._lock:
            self._tracks.clear()


# --------------------------------------------------------------------------
# 3. World model
# --------------------------------------------------------------------------
class WorldModel:
    def __init__(self, path: str = DEFAULT_WORLD_PATH):
        self.path = path
        self._lock = threading.Lock()
        with open(path, "r", encoding="utf-8") as f:
            self._data = json.load(f)
        self._data.setdefault("rooms", {})
        self._data.setdefault("items", {})

    @staticmethod
    def _norm(s: str) -> str:
        s = re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower())
        s = re.sub(r"^(the|my|our|a|an)\s+", "", s.strip())
        return re.sub(r"\s+", " ", s).strip()

    def rooms(self) -> list[str]:
        with self._lock:
            return list(self._data["rooms"].keys())

    def where_is(self, item: str) -> Optional[str]:
        q = self._norm(item)
        if not q:
            return None
        with self._lock:
            items = {self._norm(k): v for k, v in self._data["items"].items()}
            hit = items.get(q)
            if hit is None and q.endswith("s"):
                hit = items.get(q[:-1])
            if hit is None:
                hit = items.get(q + "s")
            if hit is None:
                return None
            room = hit.get("room", "")
            label = self._data["rooms"].get(room, {}).get("label", room.replace("_", " "))
            place = hit.get("place")
        return f"{place} in the {label}" if place else f"the {label}"

    def summary_text(self) -> str:
        with self._lock:
            rooms = self._data["rooms"]
            by_room: dict[str, list[str]] = {r: [] for r in rooms}
            for name, v in self._data["items"].items():
                by_room.setdefault(v.get("room", "?"), []).append(f"{name}@{v.get('place', '?')}")
            parts = []
            for r, info in rooms.items():
                furn = ",".join(info.get("furniture", []))
                its = ",".join(by_room.get(r, []))
                parts.append(f"{r}[{furn}]{{{its}}}" if its else f"{r}[{furn}]")
        return "World: " + "; ".join(parts)


# --------------------------------------------------------------------------
# 4. Episodic memory
# --------------------------------------------------------------------------
class EpisodicMemory:
    def __init__(self, db_path: str):
        d = os.path.dirname(os.path.abspath(db_path))
        os.makedirs(d, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        with self._lock:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS episodes(id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "ts REAL NOT NULL, speaker TEXT, heard TEXT, say TEXT, tool TEXT)")
            self._db.commit()

    def record(self, speaker: Optional[str], heard: str, say: str, tool: str = "none") -> None:
        with self._lock:
            self._db.execute("INSERT INTO episodes(ts, speaker, heard, say, tool) VALUES (?,?,?,?,?)",
                             (time.time(), speaker, heard, say, tool))
            self._db.commit()

    def recent(self, limit: int = 5, speaker: Optional[str] = None) -> list[dict]:
        sql = "SELECT id, ts, speaker, heard, say, tool FROM episodes"
        args: tuple = ()
        if speaker is not None:
            sql += " WHERE speaker=?"
            args = (speaker,)
        sql += " ORDER BY id DESC LIMIT ?"
        args += (max(0, int(limit)),)
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        keys = ("id", "ts", "speaker", "heard", "say", "tool")
        return [dict(zip(keys, r)) for r in reversed(rows)]  # oldest -> newest

    def clear(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM episodes")
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()


# --------------------------------------------------------------------------
# 5. Semantic endpointer
# --------------------------------------------------------------------------
_FILLERS = {"um", "uh", "er", "erm", "hmm", "mm", "uhh", "umm", "like", "so", "well", "and"}
_DANGLING = {"and", "but", "or", "so", "because", "to", "for", "of", "the", "a", "an", "in",
             "on", "with", "my", "your", "is", "are", "was", "um", "uh", "like", "that",
             "if", "when"}
_WORD = re.compile(r"[a-z0-9']+")


def recommended_hold_ms(partial_text: str, base_ms: int = 420) -> int:
    t = (partial_text or "").strip().lower()
    words = _WORD.findall(t)
    if not words:
        return min(1100, base_ms + 380)
    if t.endswith(","):
        return min(1200, base_ms + 480)
    if t[-1] in ".!?":
        return max(320, base_ms)
    if len(words) == 1 and words[0] in _FILLERS:
        return min(1100, base_ms + 380)
    if words[-1] in _DANGLING:
        return min(1200, base_ms + 480)
    if len(words) >= 3:
        return max(320, base_ms)
    return base_ms
