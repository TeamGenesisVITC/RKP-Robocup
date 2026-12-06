import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from robin_people import (  # noqa: E402
    EnrollmentPhase, EnrollmentSession, PeopleStore, PersonRecord, expand_person_bbox, extract_profile_json,
    format_in_view_summary, fuzzy_match_known, select_tracked_person, spatial_position,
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
    live = store.format_world_context(["abdur"], camera_live=True, unknown_in_view=1)
    assert "Charlie (guest_02); standing; last seen: current; not in view" in live
    assert live.count("not in view") == 1 and live.endswith("In view now: 1 unrecognised person(s) (not enrolled).")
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


# ---- multi-person spatial targeting (synthetic 1280x720 frame, no webcam) ----

@pytest.fixture
def three_people():
    # Abdur left (mid-size), Unknown #2 center (largest = closest), Unknown #3 right (smallest)
    return [
        {"slot": 1, "track_id": "t7", "name": "Abdur", "score": 0.81, "position": "left",
         "bbox": [150, 200, 140, 170], "area": 140 * 170, "dist_m": 1.14, "cx": 0.17},
        {"slot": 2, "track_id": "t9", "name": None, "score": 0.0, "position": "center",
         "bbox": [560, 180, 180, 220], "area": 180 * 220, "dist_m": 0.89, "cx": 0.51},
        {"slot": 3, "track_id": "t12", "name": None, "score": 0.0, "position": "right",
         "bbox": [1000, 220, 100, 120], "area": 100 * 120, "dist_m": 1.6, "cx": 0.82},
    ]


def test_spatial_position_thresholds():
    assert [spatial_position(c) for c in (0.0, 0.37, 0.38, 0.5, 0.62, 0.63, 1.0)] ==         ["left", "left", "center", "center", "center", "right", "right"]


@pytest.mark.parametrize("target,tid", [
    ("left", "t7"), ("leftmost", "t7"), ("right", "t12"), ("rightmost", "t12"),
    ("center", "t9"), ("middle", "t9"), ("closest", "t9"), ("", "t9"), ("largest", "t9"),
    ("unknown", "t9"), ("new", "t9"), ("2", "t9"), ("unknown_2", "t9"), ("person_3", "t12"), ("1", "t7"),
    ("Abdur", "t7"), ("abdur", "t7"), ("  ABDUR ", "t7"),
])
def test_select_tracked_person_targets(three_people, target, tid):
    assert select_tracked_person(three_people, target)["track_id"] == tid


def test_select_tracked_person_misses(three_people):
    assert select_tracked_person(three_people, "4") is None
    assert select_tracked_person(three_people, "Charlie") is None
    assert select_tracked_person([], "closest") is None
    assert select_tracked_person([three_people[0]], "unknown") is None  # only a recognised face in view


def test_unknown_picks_largest_unrecognised(three_people):
    three_people[1]["name"] = "Charlie"                                 # center now recognised
    assert select_tracked_person(three_people, "unknown")["track_id"] == "t12"
    assert select_tracked_person(three_people, "charlie")["slot"] == 2


def test_in_view_summary(three_people):
    assert format_in_view_summary(three_people) ==         "3 people in view: Abdur [left], Unknown #2 [center], Unknown #3 [right]"
    assert format_in_view_summary(three_people[:1]) == ""
    assert format_in_view_summary([]) == ""


def test_expand_person_bbox_clamped(three_people):
    x0, y0, x1, y1 = expand_person_bbox(three_people[0]["bbox"], 1280, 720)
    assert (x0, y0, x1, y1) == (45, 132, 395, 720)                      # 2.5x wide, clamped at frame bottom
    assert expand_person_bbox([1250, 10, 60, 60], 1280, 720) == (1205, 0, 1280, 220)
    # crops of neighbours do not swallow each other's faces
    lx1 = expand_person_bbox(three_people[0]["bbox"], 1280, 720)[2]
    cx0 = expand_person_bbox(three_people[1]["bbox"], 1280, 720)[0]
    assert lx1 <= three_people[1]["bbox"][0] and cx0 >= three_people[0]["bbox"][0] + three_people[0]["bbox"][2]
