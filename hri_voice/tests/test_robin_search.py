import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from robin_search import (  # noqa: E402
    GUIDANCE,
    WEB_SEARCH_TOOL_SCHEMA,
    SearchConfig,
    SerperSearchClient,
)


class FakeTransport:
    def __init__(self, response=None, exc=None):
        self.response, self.exc, self.calls = response, exc, []

    def __call__(self, url, headers, payload):
        self.calls.append((url, headers, payload))
        if self.exc:
            raise self.exc
        return self.response


def make(response=None, exc=None, **cfg):
    t = FakeTransport(response, exc)
    clock = {"t": 1000.0}
    c = SerperSearchClient(api_key="test-key", config=SearchConfig(**cfg), transport=t,
                           clock=lambda: clock["t"])
    return c, t, clock


def test_answer_box_is_direct_answer_and_high():
    c, t, _ = make({"answerBox": {"answer": "14°C and cloudy"},
                    "organic": [{"title": "London weather", "snippet": "Cloudy today.", "link": "https://www.bbc.co.uk/weather"}]})
    r = c.search("weather in London")
    assert r["ok"] and r["direct_answer"] == "14°C and cloudy"
    assert r["confidence"] == "high" and r["guidance"] == GUIDANCE["high"]
    assert r["results"][0]["source"] == "bbc.co.uk"
    assert t.calls[0][1]["X-API-KEY"] == "test-key"


def test_knowledge_graph_fallback():
    c, _, _ = make({"knowledgeGraph": {"title": "Keir Starmer", "description": "Prime Minister of the UK."}})
    r = c.search("who is keir starmer")
    assert r["direct_answer"] == "Keir Starmer: Prime Minister of the UK." and r["confidence"] == "high"


def test_organic_trimmed_no_urls_html_and_capped():
    long = "<b>Arsenal</b> beat Chelsea 2-1 at https://example.com/x " + "word " * 200
    organic = [{"title": f"Arsenal result {i}", "snippet": long, "link": f"https://site{i}.com/a",
                "date": "2 hours ago"} for i in range(6)]
    c, _, _ = make({"organic": organic})
    r = c.search("arsenal score")
    assert len(r["results"]) == 3
    for item in r["results"]:
        assert len(item["snippet"]) <= 221 and item["snippet"].endswith("…")
        assert "http" not in item["snippet"] and "<b>" not in item["snippet"]
        assert set(item) == {"title", "snippet", "source", "date"}
    assert r["confidence"] == "high"  # 3 corroborating relevant results
    assert len(json.dumps(r, ensure_ascii=False)) < 1200  # ~<300 tokens of prefill


def test_single_relevant_snippet_is_medium():
    c, _, _ = make({"organic": [
        {"title": "Bitcoin price", "snippet": "BTC trades near $90k.", "link": "https://a.com"},
        {"title": "Unrelated", "snippet": "Gardening tips for spring.", "link": "https://b.com"}]})
    r = c.search("bitcoin price")
    assert r["confidence"] == "medium" and r["guidance"] == GUIDANCE["medium"]


def test_empty_results_low_abstain():
    c, _, _ = make({"organic": []})
    r = c.search("obscure rumour xyz")
    assert r["ok"] and r["results"] == [] and r["confidence"] == "low"
    assert "couldn't verify" in r["guidance"]


def test_timeout_and_error_low_and_not_cached():
    c, t, _ = make(exc=TimeoutError("slow"))
    r = c.search("news today")
    assert r == {"ok": False, "query": "news today", "error": "timeout", "confidence": "low",
                 "guidance": GUIDANCE["low"]}
    c2, _, _ = make(exc=ConnectionError("down"))
    r2 = c2.search("news today")
    assert not r2["ok"] and r2["error"].startswith("search_error") and r2["confidence"] == "low"
    c.new_turn()
    c.search("news today")
    assert len(t.calls) == 2  # failures are never cached


def test_ttl_cache_hit_zero_network_calls_then_expiry():
    c, t, clock = make({"answerBox": {"answer": "42"}})
    c.search("Answer  to  life")
    c.new_turn()
    r = c.search("answer to life")
    assert r["cached"] and len(t.calls) == 1
    clock["t"] += 121
    c.new_turn()
    c.search("answer to life")
    assert len(t.calls) == 2


def test_one_call_per_turn_prevents_loops():
    c, t, _ = make({"answerBox": {"answer": "x"}})
    c.search("price of gold")
    r = c.search("gold price today")
    assert not r["ok"] and r["error"] == "search_limit_reached" and len(t.calls) == 1
    c.new_turn()
    assert c.search("gold price today")["ok"]


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    t = FakeTransport({})
    c = SerperSearchClient(api_key="", transport=t)
    r = c.search("weather")
    assert r["ok"] is False and r["error"] == "missing_api_key" and r["confidence"] == "low"
    assert t.calls == []


def test_tool_schema_precondition():
    fn = WEB_SEARCH_TOOL_SCHEMA["function"]
    assert fn["name"] == "web_search" and fn["parameters"]["required"] == ["query"]
    for phrase in ("live, current, or time-sensitive", "Never call for general knowledge", "camera"):
        assert phrase in fn["description"]
