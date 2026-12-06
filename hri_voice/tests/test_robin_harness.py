import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from robin_harness import (  # noqa: E402
    VALID_TRANSITIONS,
    HarnessConfig,
    HarnessStateMachine,
    VisionMode,
    PerceptionSnapshot,
    TurnPhase as P,
    STALE_FRAME_MARKER,
    inject_perception_into_messages,
    merge_split_tool_call_messages,
)


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def advance(self, ms):
        self.t += ms / 1000.0


SNAP = PerceptionSnapshot(frame_b64="QUJD", frame_age_ms=40.0, frame_bytes=3,
                          recognised_names=("Abdur",), camera_open=True, fps=15.0)


def images(msgs):
    return sum(1 for m in msgs if isinstance(m.get("content"), list)
               for p in m["content"] if p.get("type") == "image_url")


# --- transition graph ------------------------------------------------------------------
def test_every_phase_has_transitions_and_targets_are_phases():
    assert set(VALID_TRANSITIONS) == set(P)
    for frm, tos in VALID_TRANSITIONS.items():
        assert tos and all(isinstance(t, P) for t in tos), frm


def test_normal_turn_with_metrics():
    clk = FakeClock()
    sm = HarnessStateMachine(clock=clk)
    assert sm.on_user_speech_start() and sm.phase is P.LISTENING and sm.turn_id == 1
    clk.advance(300)
    assert sm.on_stt_complete(120) and sm.phase is P.TRANSCRIBING
    clk.advance(10)
    assert sm.on_perception_injected(SNAP, 4.5) and sm.phase is P.THINKING
    clk.advance(250)
    sm.on_llm_first_token()
    clk.advance(50)
    sm.on_llm_first_token()  # second call must not overwrite TTFT
    clk.advance(100)
    assert sm.on_tts_first_audio() and sm.phase is P.SPEAKING
    assert sm.on_tts_first_audio()  # later audio chunks are a no-op
    assert sm.on_turn_complete() and sm.phase is P.IDLE
    m = sm.last_metrics
    assert sm.current_metrics is None
    assert (m.turn_id, m.stt_ms, m.vision_inject_ms, m.llm_ttft_ms, m.tts_first_audio_ms) == (1, 120, 4.5, 250, 410)
    assert m.had_vision_frame and m.recognised_names == ("Abdur",)
    assert sm.invalid_transition_count == 0
    assert [h["to"] for h in sm.history] == ["listening", "transcribing", "injecting_perception",
                                              "thinking", "speaking", "idle"]


def test_barge_in_during_speaking_and_thinking():
    sm = HarnessStateMachine()
    sm.on_user_speech_start(); sm.on_stt_complete(100); sm.on_perception_injected(SNAP, 1)
    sm.on_tts_first_audio()
    assert sm.on_interrupt() and sm.phase is P.INTERRUPTED
    assert sm.last_metrics.turn_id == 1 and sm.current_metrics is None
    assert sm.on_user_speech_start() and sm.phase is P.LISTENING and sm.turn_id == 2
    sm.on_stt_complete(90); sm.on_perception_injected(PerceptionSnapshot(), 0.1)
    assert sm.on_interrupt() and sm.phase is P.INTERRUPTED  # barge-in before any audio
    assert sm.transition(P.IDLE, "user_went_quiet", strict=True)
    assert sm.invalid_transition_count == 0


def test_tool_call_loop():
    sm = HarnessStateMachine()
    sm.on_user_speech_start(); sm.on_stt_complete(80); sm.on_perception_injected(SNAP, 1)
    assert sm.transition(P.THINKING, "tool_call", strict=True)
    assert sm.transition(P.THINKING, "tool_result", strict=True)
    sm.on_tts_first_audio()
    assert sm.transition(P.THINKING, "tool_after_filler", strict=True)
    sm.on_tts_first_audio()
    assert sm.on_turn_complete() and sm.invalid_transition_count == 0


def test_text_only_path_skips_perception():
    sm = HarnessStateMachine()
    sm.on_user_speech_start(); sm.on_stt_complete(80)
    assert sm.transition(P.THINKING, "no_camera", strict=True)


def test_error_recovery_and_reset():
    sm = HarnessStateMachine()
    sm.on_user_speech_start(); sm.on_stt_complete(80)
    assert sm.transition(P.ERROR, "llm_timeout", strict=True)
    assert sm.transition(P.IDLE, "recovered", strict=True)
    sm.on_user_speech_start()
    sm.transition(P.SPEAKING)  # invalid, counted
    sm.reset()
    assert sm.phase is P.IDLE and sm.turn_id == 0 and sm.invalid_transition_count == 0
    assert sm.current_metrics is None and sm.last_metrics is None and len(sm.history) == 0


@pytest.mark.parametrize("frm,to", [(P.IDLE, P.SPEAKING), (P.IDLE, P.THINKING), (P.LISTENING, P.SPEAKING),
                                    (P.INJECTING_PERCEPTION, P.IDLE), (P.INTERRUPTED, P.SPEAKING),
                                    (P.ERROR, P.SPEAKING), (P.IDLE, P.IDLE)])
def test_invalid_transitions_strict_and_lenient(frm, to):
    assert to not in VALID_TRANSITIONS[frm]
    sm = HarnessStateMachine()
    sm.phase = frm
    with pytest.raises(ValueError):
        sm.transition(to, "bad", strict=True)
    assert sm.phase is frm and sm.invalid_transition_count == 0
    assert sm.transition(to, "bad") is False
    assert sm.phase is to and sm.invalid_transition_count == 1
    assert sm.history[-1]["valid"] is False


def test_history_bounded_and_snapshot_json_safe():
    sm = HarnessStateMachine()
    for _ in range(15):
        sm.on_user_speech_start(); sm.on_stt_complete(1); sm.on_perception_injected(SNAP, 1)
        sm.on_tts_first_audio(); sm.on_turn_complete()
    assert len(sm.history) == 20
    snap = sm.snapshot_dict()
    blob = json.dumps(snap)
    assert "QUJD" not in blob  # raw frame never in /state
    assert snap["phase"] == "idle" and snap["turn_id"] == 15
    assert snap["last_perception"]["has_frame"] is True
    assert set(snap) == {"phase", "turn_id", "invalid_transitions", "last_perception",
                         "current_metrics", "last_metrics", "recent_transitions"}


def test_perception_to_dict_excludes_frame():
    d = SNAP.to_dict()
    assert "frame_b64" not in d and d["has_frame"] and d["recognised_names"] == ["Abdur"]
    assert PerceptionSnapshot().to_dict()["has_frame"] is False


# --- inject_perception_into_messages ---------------------------------------------------
def test_at_most_one_image_across_ten_turns():
    msgs = [{"role": "system", "content": "You are Robin."}]
    for turn in range(10):
        msgs.append({"role": "user", "content": f"question {turn}"})
        snap = PerceptionSnapshot(frame_b64=f"FRAME{turn}", recognised_names=("Abdur",))
        stripped = inject_perception_into_messages(msgs, snap)
        assert stripped == (1 if turn else 0)
        assert images(msgs) == 1
        assert msgs[-1]["content"][0]["image_url"]["url"] == f"data:image/jpeg;base64,FRAME{turn}"
        msgs.append({"role": "assistant", "content": f"answer {turn}"})
    # older user turns flattened to text, marked stale once, and keep their prefix exactly once
    assert msgs[1]["content"] == f"{STALE_FRAME_MARKER} [In view: Abdur] question 0"


def test_stale_frames_marked_full_history_kept():
    """Visual follow-ups ("what about now?"): every earlier frame-bearing turn is kept verbatim
    but marked stale, text-only turns stay unmarked, and only the live frame is an image."""
    msgs = []
    for turn, (q, frame) in enumerate([("how many fingers?", "F4"), ("tell me a joke", None),
                                       ("what about now?", "F4b"), ("what about now?", "F2")]):
        msgs.append({"role": "user", "content": q})
        inject_perception_into_messages(msgs, PerceptionSnapshot(frame_b64=frame))
        msgs.append({"role": "assistant", "content": f"a{turn}"})
    msgs.pop()
    before = json.dumps(msgs)
    assert inject_perception_into_messages(msgs, PerceptionSnapshot(frame_b64="F2")) == 0
    assert json.dumps(msgs) == before  # idempotent: no double marker
    assert len(msgs) == 7 and images(msgs) == 1
    assert [m["content"] for m in msgs[:-1]] == [
        f"{STALE_FRAME_MARKER} how many fingers?", "a0", "tell me a joke", "a1",
        f"{STALE_FRAME_MARKER} what about now?", "a2"]
    assert msgs[-1]["content"] == [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,F2"}},
                                   {"type": "text", "text": "what about now?"}]


def test_text_only_fallback_without_frame():
    msgs = [{"role": "user", "content": "hello"}]
    assert inject_perception_into_messages(msgs, PerceptionSnapshot()) == 0
    assert msgs == [{"role": "user", "content": "hello"}]
    msgs = [{"role": "user", "content": "hi"}]
    inject_perception_into_messages(msgs, PerceptionSnapshot(recognised_names=("Sam", "Ali")))
    assert msgs[0]["content"] == "[In view: Sam, Ali] hi"
    # a stale image on the newest message is dropped when no frame is available
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}},
                                         {"type": "text", "text": "yo"}]}]
    assert inject_perception_into_messages(msgs, PerceptionSnapshot()) == 1
    assert msgs[0]["content"] == "yo" and images(msgs) == 0


def test_idempotent():
    msgs = [{"role": "user", "content": "old", }, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "what do you see?"}]
    inject_perception_into_messages(msgs, SNAP)
    first = json.dumps(msgs)
    assert inject_perception_into_messages(msgs, SNAP) == 0
    assert json.dumps(msgs) == first
    assert msgs[-1]["content"][1]["text"].count("[In view:") == 1
    assert msgs[-1]["content"][1]["text"] == "[In view: Abdur] what do you see?"


def test_never_touches_non_user_messages():
    tool_img = [{"type": "image_url", "image_url": {"url": "data:tool"}}]
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:old"}},
                                         {"type": "text", "text": "q1"}]},
            {"role": "assistant", "content": "a1", "tool_calls": [{"id": "1"}]},
            {"role": "tool", "content": tool_img, "tool_call_id": "1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "partial"}]
    before = json.loads(json.dumps(msgs))
    assert inject_perception_into_messages(msgs, SNAP) == 1
    for i in (0, 2, 3, 5):
        assert msgs[i] == before[i]
    assert msgs[1]["content"] == f"{STALE_FRAME_MARKER} q1"
    assert msgs[4]["content"][1]["text"] == "[In view: Abdur] q2"


def test_no_user_message_is_noop():
    msgs = [{"role": "system", "content": "sys"}]
    assert inject_perception_into_messages(msgs, SNAP) == 0
    assert msgs == [{"role": "system", "content": "sys"}]


def test_vision_off_strips_images_and_attaches_none():
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:old"}},
                                         {"type": "text", "text": "q1"}]},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:new"}},
                                         {"type": "text", "text": "q2"}]}]
    assert inject_perception_into_messages(msgs, SNAP, vision_mode=VisionMode.OFF) == 2
    assert images(msgs) == 0
    assert msgs[0]["content"] == f"{STALE_FRAME_MARKER} q1"
    assert msgs[2]["content"] == "[In view: Abdur] q2"
    assert inject_perception_into_messages(msgs, SNAP, vision_mode="off") == 0  # idempotent, str ok


def test_inject_identity_false_skips_prefix():
    msgs = [{"role": "user", "content": "hi"}]
    inject_perception_into_messages(msgs, SNAP, inject_identity=False)
    assert msgs[0]["content"][1]["text"] == "hi" and images(msgs) == 1
    msgs = [{"role": "user", "content": "hi"}]
    inject_perception_into_messages(msgs, SNAP, vision_mode=VisionMode.OFF, inject_identity=False)
    assert msgs == [{"role": "user", "content": "hi"}]


# --- HarnessConfig ---------------------------------------------------------------------
def test_config_defaults_and_to_dict_json_safe():
    cfg = HarnessConfig()
    d = cfg.to_dict()
    assert d["vision_mode"] == "always" and d["tts_voice"] == "alan" and d["llm_max_tokens"] == 120
    assert json.loads(json.dumps(d)) == d and len(d) == 13


def test_config_valid_update():
    cfg = HarnessConfig()
    out = cfg.update({"vision_mode": "off", "inject_identity": False, "vad_stop_secs": 0.6,
                      "llm_max_tokens": 256, "llm_temperature": 0, "tts_voice": "northern",
                      "tts_length_scale": 1.4})
    assert cfg.vision_mode is VisionMode.OFF and out["vision_mode"] == "off"
    assert cfg.inject_identity is False and cfg.vad_stop_secs == 0.6 and cfg.llm_max_tokens == 256
    assert isinstance(cfg.llm_temperature, float) and cfg.tts_voice == "northern"
    assert out == cfg.to_dict()
    assert cfg.update({}) == out


@pytest.mark.parametrize("bad", [
    {"vad_stop_secs": 0.6, "nope": 1},                 # unknown key
    {"vad_stop_secs": 0.6, "llm_max_tokens": 10},      # out of range
    {"vad_stop_secs": 0.6, "vad_min_volume": 0.99},    # out of range
    {"vad_stop_secs": 0.6, "tts_voice": "bob"},        # not in set
    {"vad_stop_secs": 0.6, "vision_mode": "sometimes"},
    {"vad_stop_secs": 0.6, "tools_enabled": "yes"},    # wrong type
    {"vad_stop_secs": 0.6, "llm_temperature": True},   # bool is not a number
    {"vad_stop_secs": 0.6, "llm_max_tokens": 100.5},   # non-integer
    {"vad_stop_secs": 0.6, "speech_timeout_secs": "0.1"},
])
def test_config_update_is_atomic_on_error(bad):
    cfg = HarnessConfig()
    before = cfg.to_dict()
    with pytest.raises(ValueError):
        cfg.update(bad)
    assert cfg.to_dict() == before


def test_merge_split_tool_call_messages_folds_preamble_into_one_turn():
    call = {"id": "c1", "type": "function", "function": {"name": "enroll_user", "arguments": "{}"}}
    msgs = [
        {"role": "user", "content": "enrol me as Sam"},
        {"role": "assistant", "content": "Sure, enrolling you now."},  # Pipecat's split shape
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "actually it's Samuel"},
        {"role": "assistant", "tool_calls": [call]},  # no preamble: left alone
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
    ]
    assert merge_split_tool_call_messages(msgs) == 1
    assert msgs[1] == {"role": "assistant", "content": "Sure, enrolling you now.", "tool_calls": [call]}
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant", "user", "assistant", "tool"]
    assert merge_split_tool_call_messages(msgs) == 0  # idempotent: the merged turn has tool_calls now
