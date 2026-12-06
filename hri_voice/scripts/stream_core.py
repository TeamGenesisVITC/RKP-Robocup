"""Streaming primitives for the low-latency HRI runtime.

1. SentenceChunker     : lossless, abbreviation-safe, protected-span-safe TTS chunker
2. PronunciationStore  : single-pass O(N) cycle-free word-boundary regex rewriter
3. parse_wake          : anchored wake-phrase matcher ("hey/ok robin", "hey/ok rkp")
4. decode_spelled_name : "A-B-D-U-R" -> "Abdur"
5. check_safety_reflex : closed, side-effect-free emergency stop matcher
6. is_filler_only      : whole-utterance hesitation filler matcher ("um", "uh hmm")
"""
from __future__ import annotations

import re
import sqlite3
import threading
from typing import Iterable, Optional


class SentenceChunker:
    """Losslessly splits streamed text into TTS-sized chunks.

    Split points, in order of preference:
      1. sentence-ending punctuation (.!?) followed by whitespace,
      2. clause punctuation (,;:) followed by whitespace, once the chunk has `min_chars`,
      3. a word cap (`max_words`), only when the buffer offers no punctuation split.

    Every cut lands on whitespace, so words (and decimals such as "3.5") are never broken.
    A cut is never placed after a known abbreviation ("Dr.") or inside a protected phrase.
    A phrase that is still arriving at the end of the buffer holds back cuts behind it until
    it either completes or diverges, so chunk boundaries do not depend on token boundaries.
    """

    SENTENCE_END = frozenset(".!?")
    CLAUSE = frozenset(",;:")
    CLOSERS = frozenset("\"')]}”’")
    ABBREVIATIONS = frozenset({"dr", "mr", "mrs", "ms", "prof", "st", "jr", "sr", "vs", "e.g", "i.e"})

    def __init__(self, min_chars: int = 14, max_words: int = 18,
                 protected_phrases: Optional[Iterable[str]] = None):
        self.min_chars = max(1, min_chars)
        self.max_words = max(1, max_words)
        phrases = set()
        for p in protected_phrases or ():
            norm = " ".join(str(p).lower().split())
            if " " in norm:  # single words cannot be split: every cut is on whitespace
                phrases.add(norm)
        self._phrases = tuple(sorted(phrases))
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        return self._drain(final=False)

    def flush(self) -> list[str]:
        out = self._drain(final=True)
        rest = self._buf.strip()
        self._buf = ""
        if rest:
            out.append(rest)
        return out

    def _drain(self, final: bool) -> list[str]:
        out: list[str] = []
        while True:
            cut = self._find_split(final)
            if cut is None:
                return out
            part = self._buf[:cut].strip()
            self._buf = self._buf[cut:].lstrip()
            if part:
                out.append(part)

    @staticmethod
    def _match_phrase(s: str, a: int, p: str) -> Optional[int]:
        """End index of phrase `p` matched at s[a:], len(s)+1 if s ends mid-phrase, else None."""
        i, n = a, len(s)
        for pc in p:
            if i >= n:
                return n + 1
            if pc == " ":
                if not s[i].isspace():
                    return None
                while i < n and s[i].isspace():
                    i += 1
            else:
                if s[i].lower() != pc:
                    return None
                i += 1
        if i < n and s[i].isalnum() and p[-1].isalnum():
            return None
        return i

    def _protected_spans(self, final: bool) -> list[tuple[int, int]]:
        """Half-open spans [a, e) that no cut may fall strictly inside."""
        if not self._phrases:
            return []
        s, n = self._buf, len(self._buf)
        spans = []
        for a in range(n):
            ch = s[a].lower()
            for p in self._phrases:
                if p[0] != ch:
                    continue
                if a > 0 and s[a - 1].isalnum() and p[0].isalnum():
                    continue
                e = self._match_phrase(s, a, p)
                if e is None or (e > n and final):
                    continue
                spans.append((a, e))
        return spans

    def _after_abbreviation(self, i: int) -> bool:
        """True if the '.' at index i terminates a known abbreviation."""
        s = self._buf
        start = i
        while start > 0 and not s[start - 1].isspace():
            start -= 1
        word = s[start:i].lower()
        k = 0
        while k < len(word) and not word[k].isalnum():
            k += 1
        return word[k:] in self.ABBREVIATIONS

    def _find_split(self, final: bool) -> Optional[int]:
        s, n = self._buf, len(self._buf)
        spans = self._protected_spans(final)

        def undecided(cut: int) -> bool:
            # a phrase still arriving at the end of the buffer straddles this cut
            return any(a < cut and e > n for a, e in spans)

        def allowed(cut: int) -> bool:
            if s[cut - 1] == "." and self._after_abbreviation(cut - 1):
                return False
            return not any(a < cut < e for a, e in spans)

        # Ends of complete words (followed by whitespace). The cap applies once `max_words`
        # of them exist; punctuation beyond the cap is ignored so that the result depends
        # only on the text, never on how it was tokenised.
        ends = [m.end() for m in re.finditer(r"\S+", s) if m.end() < n]
        cap = ends[self.max_words - 1] if len(ends) >= self.max_words else None

        # 1 + 2: punctuation followed by whitespace
        for i, ch in enumerate(s):
            if cap is not None and i >= cap:
                break
            is_sentence = ch in self.SENTENCE_END
            if not is_sentence and ch not in self.CLAUSE:
                continue
            cut = i + 1
            while cut < n and s[cut] in self.CLOSERS:
                cut += 1
            if cut >= n or not s[cut].isspace():
                continue
            if is_sentence:
                if ch == "." and self._after_abbreviation(i):
                    continue
            elif len(s[:cut].strip()) < self.min_chars:
                continue
            if undecided(cut):
                return None
            if any(a < cut < e for a, e in spans):
                continue
            return cut

        # 3: word cap; prefer the latest legal cut within the cap, else the first one after it
        if cap is None:
            return None
        if undecided(cap):
            return None
        for k in range(self.max_words, 0, -1):
            if allowed(ends[k - 1]):
                return ends[k - 1]
        for k in range(self.max_words + 1, len(ends) + 1):
            if undecided(ends[k - 1]):
                return None
            if allowed(ends[k - 1]):
                return ends[k - 1]
        return None


class PronunciationStore:
    """Single-pass O(N), cycle-free, longest-match-first, word-boundary-safe pronunciation rewriter."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.RLock()
        self._cache: dict[str, str] = {}
        self._pattern: Optional[re.Pattern] = None
        self._lower_map: dict[str, str] = {}
        if db_path != ":memory:":
            with sqlite3.connect(self.db_path) as c:
                c.execute("CREATE TABLE IF NOT EXISTS pronunciations (word TEXT PRIMARY KEY, phonetic TEXT NOT NULL)")
                c.commit()
            self._reload()

    def _compile(self):
        if not self._cache:
            self._pattern = None
            self._lower_map = {}
            return
        keys = sorted(self._cache.keys(), key=len, reverse=True)
        self._lower_map = {k.lower(): self._cache[k] for k in keys}
        # One union regex applied in a single pass: replacements are never rescanned (cycle-free),
        # and length-descending alternation makes the longest key win.
        self._pattern = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in keys) + r")\b", re.IGNORECASE)

    def _reload(self):
        with self._lock:
            with sqlite3.connect(self.db_path) as c:
                rows = c.execute("SELECT word, phonetic FROM pronunciations").fetchall()
            self._cache = {w: p for w, p in rows}
            self._compile()

    def set(self, word: str, phonetic: str):
        word, phonetic = word.strip(), phonetic.strip()
        if not word or not phonetic:
            return
        with self._lock:
            if self.db_path != ":memory:":
                with sqlite3.connect(self.db_path) as c:
                    c.execute("INSERT OR REPLACE INTO pronunciations(word, phonetic) VALUES (?, ?)", (word, phonetic))
                    c.commit()
            self._cache[word] = phonetic
            self._compile()

    def clear(self):
        with self._lock:
            if self.db_path != ":memory:":
                with sqlite3.connect(self.db_path) as c:
                    c.execute("DELETE FROM pronunciations")
                    c.commit()
            self._cache.clear()
            self._compile()

    def all(self) -> dict[str, str]:
        with self._lock:
            return dict(self._cache)

    def apply(self, text: str) -> str:
        with self._lock:
            pat = self._pattern
            lmap = self._lower_map
        if pat is None or not text:
            return text
        return pat.sub(lambda m: lmap[m.group(0).lower()], text)


# "hey|ok(ay) robin|rkp", where rkp may be spelled out with separators ("r k p", "R.K.P.").
WAKE_RE = re.compile(
    r"^\s*(?:hey|ok(?:ay)?)[\s,]+(?:robin|r[\s.\-]*k[\s.\-]*p)\b[\s,.:!?-]*",
    re.IGNORECASE,
)


def parse_wake(text: str) -> tuple[bool, str]:
    s = (text or "").strip()
    m = WAKE_RE.match(s)
    if not m:
        return False, s
    return True, s[m.end():].strip()


def decode_spelled_name(text: str) -> Optional[str]:
    if not text:
        return None
    # Match explicit hyphenated/spaced/comma-separated letter sequences of >=3 single letters (e.g., A-B-D-U-R or A, B, D, U, R)
    m = re.findall(r"(?<![A-Za-z])[A-Za-z](?:[\s,.\-]+[A-Za-z]){2,}(?![A-Za-z])", text)
    if not m:
        return None
    parts = []
    for chunk in m:
        letters = re.sub(r"[\s,.\-]+", "", chunk)
        if len(letters) >= 3 and letters.lower() not in {"the", "and", "for", "you", "are", "not", "can", "yes"}:
            parts.append(letters.capitalize())
    return " ".join(parts) if parts else None


_SAFETY_STOP_RE = re.compile(r"^\W*(?:stop|halt|quiet|shut\s+up|cancel)\W*$", re.IGNORECASE)


def check_safety_reflex(text: str) -> Optional[str]:
    """Return "STOP" iff the whole utterance is a bare stop command, else None. Pure function."""
    if text and _SAFETY_STOP_RE.match(text):
        return "STOP"
    return None


_FILLERS = frozenset({"um", "uh", "umm", "uhh", "hmm", "hm", "er", "erm", "ah", "mm", "mhm"})


def is_filler_only(text: str) -> bool:
    """True iff the whole utterance is 1-2 hesitation fillers, ignoring punctuation/whitespace/case.

    Pure and closed: every word must be in `_FILLERS`, so real words ("yes", "no", "ok") never match.
    """
    if not isinstance(text, str):
        return False
    words = re.sub(r"[^\w\s]|_", " ", text.lower()).split()
    return 1 <= len(words) <= 2 and all(w in _FILLERS for w in words)
