"""Robin web-search grounding: one compact, calibrated Serper call per turn.

Design (see CRAG / Self-RAG / RetrievalQA): the harness, not the 9B model,
decides calibration. The tool returns a tiny payload (direct_answer + <=3 trimmed
snippets), a deterministic `confidence` label and one `guidance` line, and refuses
a second call in the same turn so the model cannot loop.
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

SERPER_URL = "https://google.serper.dev/search"
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"

WEB_SEARCH_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Use ONLY for live, current, or time-sensitive facts (weather, news, scores, "
            "prices, current events, specific unknown entities). Never call for general "
            "knowledge, cooking recipes, math, or what is in the camera. Call at most once "
            "per turn and answer from the result."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Short web query, 2-8 words."}},
            "required": ["query"],
        },
    },
}

GUIDANCE = {
    "high": "Answer directly in 1-2 spoken sentences.",
    "medium": "Answer concisely; mention the source or that details may be unclear if dates or facts differ.",
    "low": "Say you couldn't verify that right now rather than guessing.",
}

_STOP = set("a an the is are was were of in on at to for and or what whats who how when where "
            "which does do did today now current latest me my i you it s".split())
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


@dataclass
class SearchConfig:
    timeout_s: float = 3.5
    max_results: int = 3
    max_snippet_chars: int = 220
    cache_ttl_s: float = 120.0
    max_calls_per_turn: int = 1
    cache_size: int = 64
    gl: str = "gb"


def load_env(path: Path = ENV_PATH) -> None:
    """Minimal .env loader; never overrides variables already set."""
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except OSError:
        pass


def _clean(text: Any, limit: int) -> str:
    s = _WS_RE.sub(" ", _TAG_RE.sub(" ", _URL_RE.sub("", str(text or "")))).strip()
    if len(s) <= limit:
        return s
    cut = s[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return cut + "…"


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 1}


def _make_transport(timeout_s: float) -> Callable[[str, dict, dict], dict]:
    """Persistent keep-alive client (httpx) with urllib fallback. Raises TimeoutError on timeout."""
    try:
        import httpx

        try:
            import h2  # noqa: F401
            http2 = True
        except ImportError:
            http2 = False
        client = httpx.Client(http2=http2, timeout=timeout_s,
                              limits=httpx.Limits(max_keepalive_connections=2, keepalive_expiry=300))

        def post(url: str, headers: dict, payload: dict) -> dict:
            try:
                r = client.post(url, headers=headers, json=payload)
            except httpx.TimeoutException as e:
                raise TimeoutError(str(e)) from e
            r.raise_for_status()
            return r.json()
        return post
    except ImportError:
        import socket
        import urllib.error
        import urllib.request

        def post(url: str, headers: dict, payload: dict) -> dict:
            req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as r:
                    return json.loads(r.read())
            except urllib.error.URLError as e:
                if isinstance(e.reason, (socket.timeout, TimeoutError)):
                    raise TimeoutError(str(e)) from e
                raise
        return post


class SerperSearchClient:
    def __init__(self, api_key: str | None = None, config: SearchConfig | None = None,
                 transport: Callable[[str, dict, dict], dict] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if api_key is None:
            load_env()
            api_key = os.environ.get("SERPER_API_KEY")
        self.api_key = api_key
        self.cfg = config or SearchConfig()
        self._post = transport or _make_transport(self.cfg.timeout_s)
        self._clock = clock
        self._cache: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._calls_this_turn = 0
        self.network_calls = 0

    def new_turn(self) -> None:
        self._calls_this_turn = 0

    def search(self, query: str) -> dict:
        query = _WS_RE.sub(" ", (query or "")).strip()
        if not self.api_key:
            return self._fail(query, "missing_api_key")
        if not query:
            return self._fail(query, "empty_query")
        if self._calls_this_turn >= self.cfg.max_calls_per_turn:
            return {"ok": False, "query": query, "error": "search_limit_reached", "confidence": "low",
                    "guidance": "Do not search again; answer from what you already have or say you couldn't verify it."}
        self._calls_this_turn += 1
        key = query.lower()
        hit = self._cache.get(key)
        if hit and self._clock() - hit[0] < self.cfg.cache_ttl_s:
            self._cache.move_to_end(key)
            return {**hit[1], "cached": True}
        try:
            self.network_calls += 1
            raw = self._post(SERPER_URL, {"X-API-KEY": self.api_key, "Content-Type": "application/json"},
                             {"q": query, "num": max(5, self.cfg.max_results), "gl": self.cfg.gl})
        except TimeoutError:
            return self._fail(query, "timeout")
        except Exception as e:  # network/HTTP/JSON errors all abstain
            return self._fail(query, f"search_error:{type(e).__name__}")
        result = self._compact(query, raw if isinstance(raw, dict) else {})
        self._cache[key] = (self._clock(), result)
        while len(self._cache) > self.cfg.cache_size:
            self._cache.popitem(last=False)
        return result

    def _fail(self, query: str, error: str) -> dict:
        return {"ok": False, "query": query, "error": error, "confidence": "low", "guidance": GUIDANCE["low"]}

    def _direct_answer(self, raw: dict) -> str:
        n = self.cfg.max_snippet_chars
        ab = raw.get("answerBox") or {}
        for k in ("answer", "snippet", "title"):
            if ab.get(k):
                return _clean(ab[k], n)
        sr = raw.get("sportsResults") or {}
        if sr.get("title"):
            games = sr.get("games") or []
            g = games[0] if games and isinstance(games[0], dict) else {}
            extra = " ".join(str(v) for v in g.values() if isinstance(v, (str, int)))
            return _clean(f"{sr['title']} {extra}", n)
        kg = raw.get("knowledgeGraph") or {}
        if kg.get("description"):
            return _clean(f"{kg.get('title', '')}: {kg['description']}".lstrip(": "), n)
        return ""

    def _compact(self, query: str, raw: dict) -> dict:
        n, qterms = self.cfg.max_snippet_chars, _terms(query)
        results, relevant = [], 0
        for item in (raw.get("organic") or [])[: self.cfg.max_results]:
            snippet = _clean(item.get("snippet"), n)
            if not snippet:
                continue
            title = _clean(item.get("title"), 90)
            link = str(item.get("link") or "")
            source = re.sub(r"^www\.", "", link.split("/")[2]) if link.count("/") >= 2 else ""
            r = {"title": title, "snippet": snippet, "source": source}
            if item.get("date"):
                r["date"] = _clean(item["date"], 30)
            results.append(r)
            relevant += bool(qterms & _terms(f"{title} {snippet}"))
        direct = self._direct_answer(raw)
        has_date = any("date" in r for r in results)
        conf = "high" if direct or (relevant >= 2 and has_date) else "medium" if relevant >= 1 else "low"
        out: dict[str, Any] = {"ok": True, "query": query}
        if direct:
            out["direct_answer"] = direct
        out.update(results=results, confidence=conf, guidance=GUIDANCE[conf])
        return out
