"""Explicit turn / perception / context state machine for the Robin voice harness.

Stdlib only. Makes the implicit states in robin_pipecat.py explicit and testable:
  - TurnPhase + VALID_TRANSITIONS: the legal voice-HRI turn graph.
  - PerceptionSnapshot / TurnMetrics: tiny JSON-safe records for /state and /health.
  - HarnessStateMachine: validated transitions, per-turn metrics, bounded history.
  - inject_perception_into_messages: pure, idempotent "at most one image" context rule.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Callable

log = logging.getLogger("robin.harness")

IN_VIEW_PREFIX = "[In view:"
# Replaces a stripped historical image so old visual answers read as observations of a past
# frame, not of the live one (same idea as placeholder text for cleared tool results).
STALE_FRAME_MARKER = "[earlier camera frame, no longer visible]"


class VisionMode(str, Enum):
    ALWAYS = "always"
    OFF = "off"


TTS_VOICES = frozenset({"alan", "northern", "cori"})
_RANGES: dict[str, tuple[float, float]] = {
    "vad_stop_secs": (0.15, 2.0), "vad_start_secs": (0.05, 1.0), "vad_min_volume": (0.05, 0.95),
    "speech_timeout_secs": (0.0, 1.0), "llm_temperature": (0.0, 1.5), "llm_max_tokens": (20, 512),
    "tts_length_scale": (0.55, 1.40),
}


@dataclass
class HarnessConfig:
    """Every runtime knob of the harness, validated. update() is atomic."""
    vision_mode: VisionMode = VisionMode.ALWAYS
    inject_identity: bool = True
    tools_enabled: bool = True
    vad_stop_secs: float = 0.45
    vad_start_secs: float = 0.12
    vad_min_volume: float = 0.35
    speech_timeout_secs: float = 0.05
    llm_temperature: float = 0.2
    llm_max_tokens: int = 120
    enable_thinking: bool = False
    tts_voice: str = "alan"
    tts_length_scale: float = 0.84
    tts_trim_silence: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["vision_mode"] = self.vision_mode.value
        return d

    @staticmethod
    def _coerce(key: str, typ: str, value: object) -> object:
        if key == "vision_mode":
            try:
                return VisionMode(value)
            except ValueError:
                raise ValueError(f"vision_mode must be one of {[m.value for m in VisionMode]}") from None
        if key == "tts_voice":
            if value not in TTS_VOICES:
                raise ValueError(f"tts_voice must be one of {sorted(TTS_VOICES)}, got {value!r}")
            return value
        if typ == "bool":
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be bool, got {type(value).__name__}")
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number, got {type(value).__name__}")
        if typ == "int":
            if isinstance(value, float) and not value.is_integer():
                raise ValueError(f"{key} must be an integer, got {value!r}")
            value = int(value)
        else:
            value = float(value)
        lo, hi = _RANGES[key]
        if not lo <= value <= hi:
            raise ValueError(f"{key}={value} out of range [{lo}, {hi}]")
        return value

    def update(self, patch: dict) -> dict:
        """Validate the whole patch first, then apply it; on any error nothing changes."""
        if not isinstance(patch, dict):
            raise ValueError("patch must be a dict")
        types = {f.name: f.type for f in fields(self)}
        unknown = sorted(set(patch) - set(types))
        if unknown:
            raise ValueError(f"unknown config keys: {unknown}")
        staged = {k: self._coerce(k, str(types[k]), v) for k, v in patch.items()}
        for k, v in staged.items():
            setattr(self, k, v)
        return self.to_dict()


class TurnPhase(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    INJECTING_PERCEPTION = "injecting_perception"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    ERROR = "error"


P = TurnPhase
VALID_TRANSITIONS: dict[TurnPhase, frozenset[TurnPhase]] = {
    P.IDLE: frozenset({P.LISTENING, P.ERROR}),
    # VAD false start -> back to IDLE.
    P.LISTENING: frozenset({P.TRANSCRIBING, P.IDLE, P.ERROR}),
    # Empty transcript -> IDLE/LISTENING; no camera -> straight to THINKING.
    P.TRANSCRIBING: frozenset({P.INJECTING_PERCEPTION, P.THINKING, P.LISTENING, P.IDLE, P.ERROR}),
    P.INJECTING_PERCEPTION: frozenset({P.THINKING, P.ERROR}),
    # THINKING -> THINKING is a tool-call loop; THINKING -> INTERRUPTED is barge-in before audio.
    P.THINKING: frozenset({P.THINKING, P.SPEAKING, P.INTERRUPTED, P.IDLE, P.ERROR}),
    # SPEAKING -> THINKING: spoke a filler, then a tool call; SPEAKING -> LISTENING: user takes the floor.
    P.SPEAKING: frozenset({P.IDLE, P.LISTENING, P.THINKING, P.INTERRUPTED, P.ERROR}),
    P.INTERRUPTED: frozenset({P.LISTENING, P.IDLE, P.ERROR}),
    P.ERROR: frozenset({P.IDLE, P.LISTENING}),
}


@dataclass(frozen=True)
class PerceptionSnapshot:
    frame_b64: str | None = None
    frame_age_ms: float | None = None
    frame_bytes: int = 0
    recognised_names: tuple[str, ...] = ()
    unknown_count: int = 0
    camera_source: str = "laptop"
    camera_open: bool = False
    fps: float = 0.0

    def to_dict(self) -> dict:
        return {
            "has_frame": self.frame_b64 is not None,
            "frame_age_ms": self.frame_age_ms,
            "frame_bytes": self.frame_bytes,
            "recognised_names": list(self.recognised_names),
            "unknown_count": self.unknown_count,
            "camera_source": self.camera_source,
            "camera_open": self.camera_open,
            "fps": self.fps,
        }


@dataclass
class TurnMetrics:
    turn_id: int
    stt_ms: int | None = None
    vision_inject_ms: float | None = None
    llm_ttft_ms: int | None = None          # THINKING entry -> first LLM token
    tts_first_audio_ms: int | None = None   # end of STT -> first TTS audio (voice-to-voice)
    had_vision_frame: bool = False
    recognised_names: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["recognised_names"] = list(self.recognised_names)
        return d


class HarnessStateMachine:
    def __init__(self, clock: Callable[[], float] = time.monotonic, history_len: int = 20):
        self._clock = clock
        self._history_len = history_len
        self.reset()

    def reset(self) -> None:
        self.phase = TurnPhase.IDLE
        self.turn_id = 0
        self.history: deque[dict] = deque(maxlen=self._history_len)
        self.current_metrics: TurnMetrics | None = None
        self.last_metrics: TurnMetrics | None = None
        self.last_perception = PerceptionSnapshot()
        self.invalid_transition_count = 0
        self._t_stt_done: float | None = None
        self._t_thinking: float | None = None

    def transition(self, to: TurnPhase, reason: str = "", *, strict: bool = False) -> bool:
        """Move to `to`. Returns True if legal. Illegal: raise if strict, else count, log, move anyway."""
        to = TurnPhase(to)
        frm = self.phase
        valid = to in VALID_TRANSITIONS[frm]
        if not valid:
            if strict:
                raise ValueError(f"invalid transition {frm.value} -> {to.value} ({reason})")
            self.invalid_transition_count += 1
            log.warning("invalid transition %s -> %s (%s)", frm.value, to.value, reason)
        self.history.append({"t": self._clock(), "from": frm.value, "to": to.value,
                             "reason": reason, "valid": valid, "turn_id": self.turn_id})
        self.phase = to
        if to is TurnPhase.THINKING and frm is not TurnPhase.THINKING:
            self._t_thinking = self._clock()
        return valid

    # --- turn lifecycle -------------------------------------------------------------
    def _finish_turn(self) -> None:
        if self.current_metrics is not None:
            self.last_metrics = self.current_metrics
            self.current_metrics = None

    def on_user_speech_start(self) -> bool:
        self._finish_turn()
        self.turn_id += 1
        self.current_metrics = TurnMetrics(turn_id=self.turn_id)
        self._t_stt_done = self._t_thinking = None
        return self.transition(TurnPhase.LISTENING, "user_speech_start")

    def on_stt_complete(self, stt_ms: int) -> bool:
        ok = self.transition(TurnPhase.TRANSCRIBING, "stt_complete")
        self._t_stt_done = self._clock()
        if self.current_metrics is not None:
            self.current_metrics.stt_ms = int(stt_ms)
        return ok

    def on_perception_injected(self, snapshot: PerceptionSnapshot, inject_ms: float) -> bool:
        self.last_perception = snapshot
        ok = self.transition(TurnPhase.INJECTING_PERCEPTION, "perception")
        if self.current_metrics is not None:
            m = self.current_metrics
            m.vision_inject_ms = float(inject_ms)
            m.had_vision_frame = snapshot.frame_b64 is not None
            m.recognised_names = tuple(snapshot.recognised_names)
        return self.transition(TurnPhase.THINKING, "llm_request") and ok

    def on_llm_first_token(self) -> None:
        m = self.current_metrics
        if m is not None and m.llm_ttft_ms is None and self._t_thinking is not None:
            m.llm_ttft_ms = round((self._clock() - self._t_thinking) * 1000)

    def on_tts_first_audio(self) -> bool:
        m = self.current_metrics
        if m is not None and m.tts_first_audio_ms is None and self._t_stt_done is not None:
            m.tts_first_audio_ms = round((self._clock() - self._t_stt_done) * 1000)
        if self.phase is TurnPhase.SPEAKING:
            return True
        return self.transition(TurnPhase.SPEAKING, "tts_first_audio")

    def on_turn_complete(self) -> bool:
        ok = self.transition(TurnPhase.IDLE, "turn_complete")
        self._finish_turn()
        return ok

    def on_interrupt(self) -> bool:
        ok = self.transition(TurnPhase.INTERRUPTED, "barge_in")
        self._finish_turn()
        return ok

    def snapshot_dict(self) -> dict:
        return {
            "phase": self.phase.value,
            "turn_id": self.turn_id,
            "invalid_transitions": self.invalid_transition_count,
            "last_perception": self.last_perception.to_dict(),
            "current_metrics": self.current_metrics.to_dict() if self.current_metrics else None,
            "last_metrics": self.last_metrics.to_dict() if self.last_metrics else None,
            "recent_transitions": list(self.history),
        }


# --- context rule --------------------------------------------------------------------
def _is_image(part: object) -> bool:
    return isinstance(part, dict) and part.get("type") == "image_url"


def _text_of(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content
                        if isinstance(p, dict) and p.get("type") == "text" and p.get("text")).strip()
    return ""


def merge_split_tool_call_messages(msgs: list[dict]) -> int:
    """Fold a spoken preamble and its tool call back into ONE assistant turn, in place.

    Pipecat's assistant aggregator stores "text, then tool call" as two consecutive assistant
    messages: {"content": "I'll enroll you now."} + {"tool_calls": [...]}. Chat templates (Qwen3.5)
    render that as a finished text-only turn followed by a second assistant turn, so the history
    teaches the model that "I'll enroll you now.<|im_end|>" is a complete reply, and it copies
    that on later turns instead of calling the tool. The OpenAI wire shape the templates
    expect is a single message with both `content` and `tool_calls`. Idempotent; returns merges made.
    """
    merged = 0
    i = 0
    while i < len(msgs) - 1:
        a, b = msgs[i], msgs[i + 1]
        if (isinstance(a, dict) and isinstance(b, dict)
                and a.get("role") == "assistant" and b.get("role") == "assistant"
                and not a.get("tool_calls") and _text_of(a.get("content"))
                and b.get("tool_calls") and not _text_of(b.get("content"))):
            a["tool_calls"] = b["tool_calls"]
            del msgs[i + 1]
            merged += 1
        i += 1
    return merged


def inject_perception_into_messages(msgs: list[dict], snap: PerceptionSnapshot, *,
                                    vision_mode: VisionMode = VisionMode.ALWAYS,
                                    inject_identity: bool = True) -> int:
    """Mutate `msgs` so only the newest user message may carry an image (snap's frame).

    Older user messages are flattened to text, and each one that loses an image is prefixed
    with STALE_FRAME_MARKER so its Q&A is not read as describing the live frame (full history
    is kept; no truncation). Assistant/system/tool messages are never touched. Idempotent.
    Returns the number of image parts removed (a re-attached identical frame is not counted). VisionMode.OFF strips every user image and attaches
    none; inject_identity=False skips the "[In view: ...]" prefix.
    """
    newest = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "user"), None)
    use_frame = VisionMode(vision_mode) is VisionMode.ALWAYS and snap.frame_b64
    new_url = f"data:image/jpeg;base64,{snap.frame_b64}" if use_frame else None
    stripped = 0
    for i, m in enumerate(msgs):
        if m.get("role") != "user" or not isinstance(m.get("content"), list):
            continue
        imgs = [p for p in m["content"] if _is_image(p)]
        if i == newest:
            stripped += sum(1 for p in imgs if p.get("image_url", {}).get("url") != new_url)
        elif imgs:
            stripped += len(imgs)
            m["content"] = f"{STALE_FRAME_MARKER} {_text_of(m['content'])}".rstrip()
    if newest is None:
        return stripped
    m = msgs[newest]
    text = _text_of(m.get("content"))
    if inject_identity and snap.recognised_names and not text.startswith(IN_VIEW_PREFIX):
        text = f"{IN_VIEW_PREFIX} {', '.join(snap.recognised_names)}] {text}"
    if new_url:
        m["content"] = [{"type": "image_url", "image_url": {"url": new_url}},
                        {"type": "text", "text": text}]
    else:
        m["content"] = text
    return stripped
