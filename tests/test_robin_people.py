import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from robin_people import (  # noqa: E402
    EnrollmentPhase, EnrollmentSession, PeopleStore, PersonRecord, extract_profile_json, fuzzy_match_known,
)


@pytest.fixture
def store(tmp_path):
    return PeopleStore(str(tmp_path / "people.db"))


def fake_llm(content: dict, calls: list | None = None):
    def _fn(url, payload):
        if calls is not None:
            calls.append((url, payload))
        return {"choices": [{"message": {"content": json.dumps(content)}}]}
    return _fn


# ---- PeopleStore ----

def test_store_crud_and_next_id(store):
    assert store.all() == [] and store.next_person_id() == "guest_01"
    a = store.upsert(PersonRecord(person_id=store.next_person_id(), name="Abdur", favorite_drink="tea"))
    assert store.next_person_id() == "guest_02"
    b = store.upsert(PersonRecord(person_id="", name="Charlie"))  # empty id -> auto-assigned
    assert b.person_id == "guest_02"
    assert store.get("guest_01").to_dict() == a.to_dict()
    assert store.find_by_name("abdur").person_id == "guest_01"
    assert store.find_by_name("Nobody") is None
    store.delete("guest_01")
    assert store.get("guest_01") is None and [p.name for p in store.all()] == ["Charlie"]
    assert store.next_person_id() == "guest_03"  # monotonic past existing ids


def test_upsert_replaces_existing(store):
    store.upsert(PersonRecord("guest_01", "Abdur", favorite_drink="tea"))
    store.upsert(PersonRecord("guest_01", "Abdur", favorite_drink="coffee"))
    assert len(store.all()) == 1 and store.get("guest_01").favorite_drink == "coffee"


def test_update_appearance(store):
    store.upsert(PersonRecord("guest_01", "Abdur"))
    rec = store.update_appearance("guest_01", "black hoodie, glasses", is_seated=True)
    assert rec.appearance == "black hoodie, glasses" and rec.is_seated is True
    rec = store.update_appearance("guest_01", "black hoodie")
    assert store.get("guest_01").is_seated is True and rec.appearance == "black hoodie"
    assert store.update_appearance("guest_99", "x") is None


def test_format_world_context_and_reset(store):
    assert store.format_world_context() == ""
    store.upsert(PersonRecord("guest_01", "Abdur", favorite_drink="tea", appearance="black hoodie", is_seated=True))
    store.upsert(PersonRecord("guest_02", "Charlie"))
    ctx = store.format_world_context(["abdur"])
    assert ctx.startswith("Known people (2):")
    assert "Abdur (guest_01); drinks tea; black hoodie; seated; last seen: current; IN VIEW NOW" in ctx
    assert "Charlie (guest_02); standing; last seen: current" in ctx and ctx.count("IN VIEW NOW") == 1
    store.reset()
    assert store.all() == [] and store.format_world_context() == ""


# ---- extraction ----

def test_extract_request_shape():
    calls = []
    extract_profile_json("I'm Charlie", "http://llm:8080/", http_fn=fake_llm({"name": "Charlie"}, calls))
    url, payload = calls[0]
    assert url == "http://llm:8080/v1/chat/completions"
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["temperature"] == 0.0 and payload["max_tokens"] == 80
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


def test_spelled_name_has_priority():
    out = extract_profile_json("My name is Poplar, spelled A B D U R", "http://x",
                               known_names=("Arthur", "Poplar"),
                               http_fn=fake_llm({"name": "Poplar", "favorite_drink": None, "confirmed": None}))
    assert out["name"] == "Abdur"


def test_hallucinated_name_rejected():
    out = extract_profile_json("Can you enroll me?", "http://x",
                               http_fn=fake_llm({"name": "Aarav", "favorite_drink": None, "confirmed": None}))
    assert out == {"name": None, "favorite_drink": None, "confirmed": None}


def test_fuzzy_rulebook_match_opt_in():
    fn = fake_llm({"name": "Charlee", "favorite_drink": "orange juise", "confirmed": True})
    out = extract_profile_json("I'm Charlee and I like orange juise", "http://x", known_names=("Charlie",),
                               known_drinks=("orange juice",), http_fn=fn)
    assert out == {"name": "Charlie", "favorite_drink": "orange juice", "confirmed": True}
    # without a rulebook list the heard name is kept verbatim
    assert extract_profile_json("I'm Charlee", "http://x", http_fn=fn)["name"] == "Charlee"


def test_fuzzy_never_mangles_real_name_by_default():
    assert fuzzy_match_known("Abdur", ()) == "Abdur"
    assert fuzzy_match_known("Abdur", ("Arthur",)) == "Abdur"
    assert fuzzy_match_known(None, ("Charlie",)) is None


def test_llm_failure_degrades_to_nulls():
    def boom(url, payload):
        raise OSError("down")
    assert extract_profile_json("hello", "http://x", http_fn=boom)["name"] is None
    assert extract_profile_json("spelled A B D U R", "http://x", http_fn=boom)["name"] == "Abdur"


# ---- EnrollmentSession ----

def test_session_full_lifecycle_commits_to_store(store):
    s = EnrollmentSession(store)
    assert s.phase is EnrollmentPhase.IDLE
    assert s.start() is EnrollmentPhase.COLLECTING
    assert s.apply_extraction({"name": None}) == (EnrollmentPhase.COLLECTING, "What's your name?")
    s.add_face_frame()
    phase, say = s.apply_extraction({"name": "Abdur", "favorite_drink": "tea"})
    assert (phase, say) == (EnrollmentPhase.CONFIRMING, "Did you say Abdur and tea?")
    phase, _ = s.apply_extraction({"confirmed": True})
    assert phase is EnrollmentPhase.COMMITTED
    assert s.to_dict() == {"phase": "COMMITTED", "name": "Abdur", "favorite_drink": "tea",
                           "face_frames": 1, "person_id": "guest_01"}
    assert store.get("guest_01").favorite_drink == "tea"


def test_session_rejection_and_correction_loop():
    s = EnrollmentSession()
    s.start()
    assert s.apply_extraction({"name": "Arthur"}) == (EnrollmentPhase.CONFIRMING, "Did you say Arthur?")
    assert s.apply_extraction({"confirmed": False}) == (EnrollmentPhase.COLLECTING, "Sorry about that — what's your name?")
    assert s.name is None
    assert s.apply_extraction({"name": "Abdur"}) == (EnrollmentPhase.CONFIRMING, "Did you say Abdur?")
    # "No, it's Abdul" -> correction re-confirms instead of wiping
    assert s.apply_extraction({"name": "Abdul", "confirmed": False}) == (EnrollmentPhase.CONFIRMING, "Did you say Abdul?")
    # correction + confirmation in one turn commits directly
    phase, _ = s.apply_extraction({"name": "Abdur", "confirmed": True})
    assert phase is EnrollmentPhase.COMMITTED and s.name == "Abdur" and s.person_id is None


def test_session_cancel_and_restart():
    s = EnrollmentSession()
    s.start()
    s.apply_extraction({"name": "Abdur"})
    assert s.cancel() is EnrollmentPhase.IDLE
    assert s.to_dict() == {"phase": "IDLE", "name": None, "favorite_drink": None, "face_frames": 0, "person_id": None}
    assert s.apply_extraction({"name": "X"}) == (EnrollmentPhase.IDLE, "")
    s.start()
    assert s.phase is EnrollmentPhase.COLLECTING and s.name is None
