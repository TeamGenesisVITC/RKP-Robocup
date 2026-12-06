"""RoboCup@Home multi-modal enrollment + structured `people` world-model store.

Five steps: (1) start enrollment, (2) LLM JSON extraction of name/drink from the transcript,
(3) spoken confirmation, (4) commit to the SQLite `people` table, (5) inject a compact
factual summary of that table into the LLM prompt via `PeopleStore.format_world_context`.
"""
from __future__ import annotations

from typing import Optional

import difflib
import json
import os
import sqlite3
import sys
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Callable, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stream_core import decode_spelled_name  # noqa: E402

# Opt-in rulebook lists. They are NOT applied unless passed explicitly as known_names /
# known_drinks, so a real name such as "Abdur" is never snapped to "Arthur" by default.
ROBOCUP_KNOWN_NAMES: tuple[str, ...] = (
    "Adel", "Angel", "Axel", "Charlie", "Jane", "Jules", "Morgan", "Paris", "Robin", "Simone",
)
ROBOCUP_KNOWN_DRINKS: tuple[str, ...] = (
    "cola", "coffee", "water", "milk", "orange juice", "iced tea", "red wine", "tropical juice",
)


@dataclass
class PersonRecord:
    person_id: str
    name: str
    favorite_drink: Optional[str] = None
    appearance: str = ""
    face_embedding_ref: str = ""
    reid_embedding_ref: str = ""
    last_seen_room: str = "current"
    is_seated: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


_COLS = [f.name for f in fields(PersonRecord)]


class PeopleStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS people (person_id TEXT PRIMARY KEY, name TEXT NOT NULL, "
            "favorite_drink TEXT, appearance TEXT DEFAULT '', face_embedding_ref TEXT DEFAULT '', "
            "reid_embedding_ref TEXT DEFAULT '', last_seen_room TEXT DEFAULT 'current', "
            "is_seated INTEGER DEFAULT 0, updated_at REAL)"
        )
        self._conn.commit()

    @staticmethod
    def _row(row) -> PersonRecord:
        d = dict(zip(_COLS, row))
        d["is_seated"] = bool(d["is_seated"])
        return PersonRecord(**d)

    def _select(self, where: str = "", args: tuple = ()) -> list[PersonRecord]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {', '.join(_COLS)} FROM people {where} ORDER BY person_id", args
            ).fetchall()
        return [self._row(r) for r in rows]

    def next_person_id(self) -> str:
        with self._lock:
            ids = [r[0] for r in self._conn.execute("SELECT person_id FROM people")]
        nums = [int(i[6:]) for i in ids if i.startswith("guest_") and i[6:].isdigit()]
        return f"guest_{(max(nums) + 1 if nums else 1):02d}"

    def upsert(self, record: PersonRecord) -> PersonRecord:
        if not record.person_id:
            record.person_id = self.next_person_id()
        vals = [getattr(record, c) for c in _COLS]
        vals[_COLS.index("is_seated")] = int(record.is_seated)
        with self._lock:
            self._conn.execute(
                f"INSERT OR REPLACE INTO people ({', '.join(_COLS)}, updated_at) "
                f"VALUES ({', '.join('?' * len(_COLS))}, ?)", (*vals, time.time())
            )
            self._conn.commit()
        return record

    def get(self, person_id: str) -> Optional[PersonRecord]:
        rows = self._select("WHERE person_id = ?", (person_id,))
        return rows[0] if rows else None

    def find_by_name(self, name: str) -> Optional[PersonRecord]:
        rows = self._select("WHERE lower(name) = lower(?)", ((name or "").strip(),))
        return rows[0] if rows else None

    def all(self) -> list[PersonRecord]:
        return self._select()

    def update_appearance(self, person_id: str, appearance: str, is_seated: Optional[bool] = None) -> Optional[PersonRecord]:
        rec = self.get(person_id)
        if rec is None:
            return None
        rec.appearance = appearance
        if is_seated is not None:
            rec.is_seated = bool(is_seated)
        return self.upsert(rec)

    def delete(self, person_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM people WHERE person_id = ?", (person_id,))
            self._conn.commit()

    def reset(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM people")
            self._conn.commit()

    def format_world_context(self, in_view_names: list[str] | tuple[str, ...] = (), *,
                             camera_live: bool = False, unknown_in_view: int = 0) -> str:
        """Known-people table. With `camera_live`, every row states whether that person is in view
        and unrecognised faces are counted, so a known name is never implied to be the stranger
        on camera (left implicit, the LLM binds the only known name to whoever is in the frame)."""
        people = self.all()
        if not people:
            return ""
        in_view = {n.strip().lower() for n in in_view_names if n}
        lines = [f"Known people ({len(people)}):"]
        for p in people:
            bits = [f"{p.name} ({p.person_id})"]
            if p.favorite_drink:
                bits.append(f"drinks {p.favorite_drink}")
            if p.appearance:
                bits.append(p.appearance)
            bits.append("seated" if p.is_seated else "standing")
            bits.append(f"last seen: {p.last_seen_room}")
            if p.name.lower() in in_view:
                bits.append("IN VIEW NOW")
            elif camera_live:
                bits.append("not in view")
            lines.append("- " + "; ".join(bits))
        if camera_live and unknown_in_view > 0:
            lines.append(f"In view now: {unknown_in_view} unrecognised person(s) (not enrolled).")
        return "\n".join(lines)


class EnrollmentPhase(str, Enum):
    IDLE = "IDLE"
    COLLECTING = "COLLECTING"
    CONFIRMING = "CONFIRMING"
    COMMITTED = "COMMITTED"


def fuzzy_match_known(value: Optional[str], known: tuple[str, ...], cutoff: float = 0.78) -> Optional[str]:
    if not value or not known:
        return value
    lowered = {k.lower(): k for k in known}
    hit = difflib.get_close_matches(value.strip().lower(), list(lowered), n=1, cutoff=cutoff)
    return lowered[hit[0]] if hit else value


def _default_http(url: str, payload: dict, timeout: float = 10.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


_EXTRACT_SYS = (
    "Extract the guest's details from the transcript. Reply with JSON only: "
    '{"name": string|null, "favorite_drink": string|null, "confirmed": true|false|null}. '
    "Use null for anything not stated. confirmed=true only for an explicit yes, false for an explicit no."
)


def extract_profile_json(transcript: str, llm_url: str, *, known_names: tuple[str, ...] = (),
                         known_drinks: tuple[str, ...] = (),
                         http_fn: Optional[Callable[[str, dict], dict]] = None) -> dict:
    spelled = decode_spelled_name(transcript or "")
    payload = {
        "messages": [{"role": "system", "content": _EXTRACT_SYS}, {"role": "user", "content": transcript or ""}],
        "response_format": {"type": "json_object"},
        "temperature": 0.0,
        "max_tokens": 80,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        resp = (http_fn or _default_http)(llm_url.rstrip("/") + "/v1/chat/completions", payload)
        raw = json.loads(resp["choices"][0]["message"]["content"])
        if not isinstance(raw, dict):
            raw = {}
    except Exception:
        raw = {}
    name = raw.get("name") if isinstance(raw.get("name"), str) and raw.get("name").strip() else None
    drink = raw.get("favorite_drink") if isinstance(raw.get("favorite_drink"), str) and raw.get("favorite_drink").strip() else None
    confirmed = raw.get("confirmed") if isinstance(raw.get("confirmed"), bool) else None
    if spelled:
        name = spelled  # explicit spelling always wins and is never fuzzy-overwritten
    else:
        if name and name.strip().lower() not in (transcript or "").lower():
            name = None  # hallucination guard: the name must have been said
        if name and known_names:
            name = fuzzy_match_known(name.strip(), known_names)
    if drink and known_drinks:
        drink = fuzzy_match_known(drink.strip(), known_drinks)
    return {"name": name.strip() if name else None, "favorite_drink": drink.strip() if drink else None,
            "confirmed": confirmed}


class EnrollmentSession:
    def __init__(self, store: Optional[PeopleStore] = None):
        self.store = store
        self.phase = EnrollmentPhase.IDLE
        self._clear()

    def _clear(self) -> None:
        self.name: Optional[str] = None
        self.favorite_drink: Optional[str] = None
        self.face_frames = 0
        self.person_id: Optional[str] = None

    def start(self) -> EnrollmentPhase:
        self._clear()
        self.phase = EnrollmentPhase.COLLECTING
        return self.phase

    def cancel(self) -> EnrollmentPhase:
        self._clear()
        self.phase = EnrollmentPhase.IDLE
        return self.phase

    def add_face_frame(self) -> int:
        self.face_frames += 1
        return self.face_frames

    def _confirm_prompt(self) -> str:
        return f"Did you say {self.name} and {self.favorite_drink}?" if self.favorite_drink else f"Did you say {self.name}?"

    def _commit(self) -> tuple[EnrollmentPhase, str]:
        self.phase = EnrollmentPhase.COMMITTED
        if self.store is not None:
            rec = self.store.find_by_name(self.name) or PersonRecord(person_id="", name=self.name)
            rec.favorite_drink = self.favorite_drink or rec.favorite_drink
            self.person_id = self.store.upsert(rec).person_id
        return self.phase, f"Lovely to meet you, {self.name}."

    def apply_extraction(self, extracted: dict) -> tuple[EnrollmentPhase, str]:
        new_name, new_drink = extracted.get("name"), extracted.get("favorite_drink")
        confirmed = extracted.get("confirmed")
        if self.phase == EnrollmentPhase.COLLECTING:
            self.name = new_name or self.name
            self.favorite_drink = new_drink or self.favorite_drink
            if not self.name:
                return self.phase, "What's your name?"
            self.phase = EnrollmentPhase.CONFIRMING
            return self.phase, self._confirm_prompt()
        if self.phase == EnrollmentPhase.CONFIRMING:
            corrected = bool(new_name and new_name != self.name) or bool(new_drink and new_drink != self.favorite_drink)
            self.name = new_name or self.name
            self.favorite_drink = new_drink or self.favorite_drink
            if confirmed is True:
                return self._commit()
            if corrected:  # "No, it's Jules" -> re-confirm the corrected value
                return self.phase, self._confirm_prompt()
            if confirmed is False:
                self.name = None
                self.phase = EnrollmentPhase.COLLECTING
                return self.phase, "Sorry about that — what's your name?"
            return self.phase, self._confirm_prompt()
        if self.phase == EnrollmentPhase.COMMITTED:
            return self.phase, ""
        return self.phase, ""

    def to_dict(self) -> dict:
        return {"phase": self.phase.value, "name": self.name, "favorite_drink": self.favorite_drink,
                "face_frames": self.face_frames, "person_id": self.person_id}


# ---- multi-person spatial targeting (pure; used by robin_pipecat_vision) ----

LEFT_CX, RIGHT_CX = 0.38, 0.62


def spatial_position(cx: float) -> str:
    """Normalised horizontal face centre (0 = left edge of the displayed frame) -> 'left' | 'center' | 'right'."""
    return "left" if cx < LEFT_CX else ("right" if cx > RIGHT_CX else "center")


def person_label(p: dict) -> str:
    """'Abdur' for recognised faces, 'Unknown #2' for unknowns (slot keeps several unknowns distinguishable)."""
    return str(p["name"]) if p.get("name") else f"Unknown #{p.get('slot')}"


def format_in_view_summary(people: list) -> str:
    """'2 people in view: Abdur [left], Unknown #2 [right]' when 2+ people are tracked, else ''."""
    if len(people) < 2:
        return ""
    return f"{len(people)} people in view: " + ", ".join(
        f"{person_label(p)} [{p.get('position', 'center')}]" for p in people)


def select_tracked_person(people: list, target: str = "closest") -> Optional[dict]:
    """Pick one tracked face by spatial / slot / name target. Pure: works on the dicts in `_tracked_people`."""
    if not people:
        return None
    t = " ".join(str(target or "").strip().lower().replace("_", " ").replace("#", " ").split())
    by_area = lambda p: float(p.get("area") or 0.0)  # noqa: E731
    by_cx = lambda p: float(p.get("cx", 0.5))  # noqa: E731
    if t in ("", "closest", "largest", "nearest", "active"):
        return max(people, key=by_area)
    if t in ("left", "leftmost"):
        return min(people, key=by_cx)
    if t in ("right", "rightmost"):
        return max(people, key=by_cx)
    if t in ("center", "centre", "middle"):
        return min(people, key=lambda p: abs(by_cx(p) - 0.5))
    if t in ("unknown", "new", "stranger"):
        unknown = [p for p in people if not p.get("name")]
        return max(unknown, key=by_area) if unknown else None
    toks = t.split()
    if toks and toks[-1].isdigit() and (len(toks) == 1 or toks[0] in ("unknown", "person", "slot", "guest", "face")):
        slot = int(toks[-1])
        return next((p for p in people if int(p.get("slot") or 0) == slot), None)
    return next((p for p in people if p.get("name") and str(p["name"]).strip().lower() == t), None)


def expand_person_bbox(bbox, w: int, h: int, x_scale: float = 2.5, down_scale: float = 3.5) -> tuple:
    """Face bbox [x, y, fw, fh] -> head+torso crop (x0, y0, x1, y1): ~2.5x wider, ~3.5 face-heights downward."""
    x, y, fw, fh = (float(v) for v in bbox)
    cx = x + fw / 2.0
    half = fw * x_scale / 2.0
    x0, x1 = int(max(0, cx - half)), int(min(w, cx + half))
    y0, y1 = int(max(0, y - 0.4 * fh)), int(min(h, y + fh * down_scale))
    return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)

