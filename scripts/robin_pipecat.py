"""Robin real-time voice HRI server on Pipecat 1.17.0 (SmallWebRTC + Silero VAD).

Pipeline per WebRTC call:
    transport.input -> Parakeet STT -> user aggregator (Silero VAD + fast
    speech-timeout turn stop) -> Qwen LLM (+ vision tools) -> local TTS
    -> transport.output -> assistant aggregator

Turn-taking: Pipecat's default stop strategy is Smart Turn v3, which kept
returning INCOMPLETE and fell through to its 3 s timeout (+2 s) on every turn.
We replace it with SpeechTimeoutUserTurnStopStrategy: the turn ends
``vad_stop_secs + max(speech_timeout_secs, Parakeet decode)`` after the user
goes quiet (both live-tunable via HarnessConfig / POST /config).

Transcript: final USER / RKP lines come from the stock aggregator events
(``on_user_turn_stopped`` / ``on_assistant_turn_stopped``; Pipecat 1.17 has no
TranscriptProcessor). LiveTranscriptTap only streams LLM tokens to /events.

Usage:
    python scripts/robin_pipecat.py --host 127.0.0.1 --port 8095 --llm-url http://127.0.0.1:8082
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from collections import deque
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pipecat
import sherpa_onnx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMTextFrame,
    TranscriptionFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.tts_service import TTSService
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_start import TranscriptionUserTurnStartStrategy, VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.time import time_now_iso8601

from robin_harness import (
    HarnessConfig,
    HarnessStateMachine,
    PerceptionSnapshot,
    inject_perception_into_messages,
    merge_split_tool_call_messages,
)
from robin_people import PeopleStore, PersonRecord
from robin_search import SerperSearchClient, WEB_SEARCH_TOOL_SCHEMA
import stream_core as SC
try:  # sibling worker modules; optional until they land
    from robin_tts_engine import LocalTTSEngine
except Exception as _e:  # noqa: BLE001
    LocalTTSEngine = None
    logger.warning(f"robin_tts_engine unavailable ({_e}); using built-in Piper loader")
try:
    from robin_pipecat_vision import VisionToolsRuntime
except Exception as _e:  # noqa: BLE001
    VisionToolsRuntime = None
    logger.warning(f"robin_pipecat_vision unavailable ({_e}); camera/tools disabled")

ROOT = Path(__file__).resolve().parents[1]
STT_DIR = ROOT / "models" / "stt" / "parakeet-tdt-0.6b-v2-int8"
PIPER_ONNX = ROOT / "models" / "piper" / "en_GB-northern_english_male-medium.onnx"
STT_RATE = 16000
ICE_SERVERS = ["stun:stun.l.google.com:19302"]
STT_TTFS_P99 = 0.35  # < stop_secs, so the STT safety-net wait collapses to 0

SYSTEM_PROMPT = (
    "You are RKP, a helpful, sharp voice assistant sharing the room with the user. "
    "Talk like a real person in one or two short spoken sentences — plain English only, no markdown, emojis, or customer-service filler. "
    "Each user message includes a live camera frame so you can see what is around you if relevant; "
    "never announce that you see someone in the frame, and ignore the frame for general knowledge questions (recipes, facts, pronunciation, chat). "
    "When asked about what you see, only mention things actually in the frame. "
    "To enroll a face, save a preference, or store a pronunciation, you MUST call the tool immediately with no preamble — never claim you enrolled or saved anything without calling the tool first."
)

class TranscriptFeed:
    """Last 25 UI transcript lines + wake-ups for /events SSE listeners."""

    def __init__(self, maxlen: int = 25) -> None:
        self.lines: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self.listeners: set[asyncio.Queue] = set()
        self._seq = 0

    def notify(self) -> None:
        for q in list(self.listeners):
            try:
                q.put_nowait(None)
            except asyncio.QueueFull:
                pass

    def add(self, role: str, text: str, *, streaming: bool = False, **extra: Any) -> dict[str, Any]:
        self._seq += 1
        entry = {"id": self._seq, "role": role, "text": text, "streaming": streaming,
                 "t": round(time.time() * 1000), **extra}
        self.lines.append(entry)
        self.notify()
        if not streaming:
            self._log(entry, extra)
        return entry

    def append(self, entry: dict[str, Any], token: str) -> None:
        entry["text"] += token
        self.notify()

    def finish(self, entry: dict[str, Any], text: str | None = None, **extra: Any) -> None:
        entry["text"] = (text or entry["text"]).strip()
        entry["streaming"] = False
        entry.update(extra)
        self.notify()
        self._log(entry, extra)

    def clear(self) -> None:
        self.lines.clear()
        self.notify()

    def snapshot(self) -> list[dict[str, Any]]:
        return list(self.lines)

    @staticmethod
    def _log(entry: dict[str, Any], extra: dict[str, Any]) -> None:
        timing = " ".join(f"{k}={v}" for k, v in extra.items())
        logger.info(f"{entry['role']}: {entry['text']}" + (f"  [{timing}]" if timing else ""))


FEED = TranscriptFeed()


def vad_params(cfg: HarnessConfig) -> VADParams:
    return VADParams(stop_secs=cfg.vad_stop_secs, start_secs=cfg.vad_start_secs, min_volume=cfg.vad_min_volume)


# ---------------------------------------------------------------- shared models
class PiperFallbackEngine:
    """Same surface as LocalTTSEngine, built on piper_tts directly."""

    def __init__(self) -> None:
        import onnxruntime as ort
        from piper_tts import PiperVoice, SynthesisConfig

        self.voice = PiperVoice.load(PIPER_ONNX)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.voice.session = ort.InferenceSession(
            str(PIPER_ONNX), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.voice_name = PIPER_ONNX.stem
        self.sample_rate = int(self.voice.config.sample_rate)
        self._cfg = SynthesisConfig(length_scale=0.94)

    def synth_pcm16(self, text: str) -> bytes:
        return b"".join(c.audio_int16_bytes for c in self.voice.synthesize(text, syn_config=self._cfg))


class SharedModels:
    """Heavy model objects, loaded once and reused by every call."""

    def __init__(self, llm_url: str) -> None:
        logger.info("Loading Parakeet TDT 0.6B v2 int8 ...")
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(STT_DIR / "encoder.int8.onnx"),
            decoder=str(STT_DIR / "decoder.int8.onnx"),
            joiner=str(STT_DIR / "joiner.int8.onnx"),
            tokens=str(STT_DIR / "tokens.txt"),
            model_type="nemo_transducer",
            num_threads=6,
            provider="cpu",
        )
        self.stt_lock = threading.Lock()

        logger.info("Loading TTS ...")
        self.tts = None
        if LocalTTSEngine is not None:
            try:
                self.tts = LocalTTSEngine()
            except Exception:  # noqa: BLE001
                logger.exception("LocalTTSEngine failed; falling back to Piper loader")
        if self.tts is None:
            self.tts = PiperFallbackEngine()
        self.tts_rate = int(self.tts.sample_rate)
        self.tts_lock = threading.Lock()
        self.config = HarnessConfig(
            tts_voice=getattr(self.tts, "voice_key", "alan"),
            tts_length_scale=float(getattr(self.tts, "length_scale", 0.84)),
            tts_trim_silence=bool(getattr(self.tts, "trim_silence", True)),
        )

        self.people = PeopleStore(str(ROOT / "logs" / "demo_hri_memory.db"))
        self.search = SerperSearchClient()
        self.vision = None
        if VisionToolsRuntime is not None:
            try:
                self.vision = VisionToolsRuntime(llm_url)
            except Exception:  # noqa: BLE001
                logger.exception("VisionToolsRuntime failed; camera/tools disabled")
        logger.info(f"Models ready (TTS {self.tts.voice_name} @ {self.tts_rate} Hz, people={len(self.people.all())})")


class CallState:
    """Per-call explicit harness state & latency bookkeeping."""

    def __init__(self) -> None:
        self.user_done_at: float | None = None
        self.first_audio_ms: int | None = None
        self.stt_ms: int | None = None
        self.rkp_line: dict[str, Any] | None = None  # RKP line currently streaming
        self.last_user_text: str = ""  # whole user turn; enroll_face checks names against it
        self.harness = HarnessStateMachine()


class VisionContextInjector(FrameProcessor):
    """Harness-level always-on vision + dynamic PeopleStore world-model injection."""

    def __init__(self, vision, people: PeopleStore, state: CallState, config: HarnessConfig, **kwargs):
        super().__init__(**kwargs)
        self._vision = vision
        self._people = people
        self._state = state
        self._config = config

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            t0 = time.perf_counter()
            in_view_summary = ""
            if self._vision is not None:
                raw = self._vision.perception_snapshot()
                in_view_summary = str(raw.get("in_view_summary") or "")
                snap = PerceptionSnapshot(
                    frame_b64=raw.get("frame_b64"),
                    frame_age_ms=raw.get("frame_age_ms"),
                    frame_bytes=int(raw.get("frame_bytes") or 0),
                    recognised_names=tuple(raw.get("recognised_names") or ()),
                    unknown_count=int(raw.get("unknown_count") or 0),
                    camera_source=str(raw.get("camera_source") or "laptop"),
                    camera_open=bool(raw.get("camera_open")),
                    fps=float(raw.get("fps") or 0.0),
                )
            else:
                snap = PerceptionSnapshot()
            msgs = frame.context.get_messages()
            merge_split_tool_call_messages(msgs)  # one assistant turn per "preamble + tool call"
            world_ctx = self._people.format_world_context(
                in_view_names=snap.recognised_names,
                camera_live=snap.camera_open,
                unknown_in_view=snap.unknown_count,
            )
            if in_view_summary:  # 2+ faces: tell RKP who is left/center/right for targeted enroll_user
                world_ctx = f"{world_ctx}. {in_view_summary}" if world_ctx else in_view_summary
            inject_perception_into_messages(
                msgs,
                snap,
                vision_mode=self._config.vision_mode,
                inject_identity=self._config.inject_identity and not bool(world_ctx),
            )
            # Dynamic world-model injection: one live system-level state block (never duplicated onto past turns)
            has_world_sys = bool(msgs and msgs[0].get("role") == "system")
            if world_ctx:
                if has_world_sys:
                    msgs[0]["content"] = world_ctx
                else:
                    msgs.insert(0, {"role": "system", "content": world_ctx})
            elif has_world_sys:
                msgs.pop(0)
            inject_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self._state.harness.on_perception_injected(snap, inject_ms)
        await self.push_frame(frame, direction)


class LiveTranscriptTap(FrameProcessor):
    """Streams LLM tokens into the live RKP line (stock aggregator events close it)."""

    def __init__(self, state: CallState, **kwargs):
        super().__init__(**kwargs)
        self._state = state

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        st = self._state
        if isinstance(frame, LLMTextFrame) and frame.text:
            st.harness.on_llm_first_token()
            if st.rkp_line is None:
                st.rkp_line = FEED.add("RKP", frame.text, streaming=True)
            else:
                FEED.append(st.rkp_line, frame.text)
        elif isinstance(frame, InterruptionFrame):
            if st.harness.phase.value in ("thinking", "speaking"):
                st.harness.on_interrupt()
        await self.push_frame(frame, direction)


# ---------------------------------------------------------------- services
class ParakeetSTTService(SegmentedSTTService):
    """Segment-at-a-time Parakeet transcription (VAD-delimited segments)."""

    def __init__(self, models: SharedModels, state: CallState, **kwargs):
        super().__init__(trailing_silence_secs=0.5, ttfs_p99_latency=STT_TTFS_P99, **kwargs)
        self._models = models
        self._state = state

    @property
    def wants_wav_segments(self) -> bool:
        return False  # raw PCM16 mono

    @property
    def segment_sample_rate(self) -> int:
        return STT_RATE

    def _transcribe(self, audio: bytes) -> str:
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        with self._models.stt_lock:
            stream = self._models.recognizer.create_stream()
            stream.accept_waveform(STT_RATE, samples)
            self._models.recognizer.decode_stream(stream)
            return stream.result.text.strip()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        t0 = time.perf_counter()
        try:
            text = await asyncio.to_thread(self._transcribe, audio)
        except Exception as e:  # noqa: BLE001
            logger.exception("Parakeet failed")
            yield ErrorFrame(error=f"STT error: {e}")
            return
        if text:
            st = self._state
            st.stt_ms = round((time.perf_counter() - t0) * 1000)
            st.user_done_at = time.perf_counter()
            st.first_audio_ms = None
            st.harness.on_stt_complete(st.stt_ms)
            # finalized=True short-circuits the stop strategy's STT safety net.
            yield TranscriptionFrame(text, self._user_id, time_now_iso8601(), finalized=True)


class LocalTTSService(TTSService):
    """In-process TTS (LocalTTSEngine or Piper), one PCM16 blob per sentence."""

    def __init__(self, models: SharedModels, state: CallState, **kwargs):
        super().__init__(push_start_frame=True, push_stop_frames=True, **kwargs)
        self._models = models
        self._state = state

    def can_generate_metrics(self) -> bool:
        return True

    def _synthesize(self, text: str) -> bytes:
        vision = self._models.vision
        if vision is not None:
            try:
                text = vision.apply_pronunciation(text)
            except Exception:  # noqa: BLE001
                logger.exception("apply_pronunciation failed")
        with self._models.tts_lock:
            return self._models.tts.synth_pcm16(text)

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        async def chunks():
            pcm = await asyncio.to_thread(self._synthesize, text)
            st = self._state
            if st.user_done_at is not None and st.first_audio_ms is None:
                st.first_audio_ms = round((time.perf_counter() - st.user_done_at) * 1000)
            if pcm:
                st.harness.on_tts_first_audio()
            for i in range(0, len(pcm), 8192):
                yield pcm[i : i + 8192]

        try:
            await self.start_tts_usage_metrics(text)
            async for frame in self._stream_audio_frames_from_iterator(
                chunks(), in_sample_rate=self._models.tts_rate, context_id=context_id
            ):
                await self.stop_ttfb_metrics()
                yield frame
        except Exception as e:  # noqa: BLE001
            logger.exception("TTS failed")
            yield ErrorFrame(error=f"TTS error: {e}")
        finally:
            await self.stop_ttfb_metrics()


# ---------------------------------------------------------------- tools (coarse intent-level skills)
TOOL_SCHEMAS = [
    FunctionSchema(
        name="enroll_user",
        description=(
            "Enroll the person in front of the camera under the name they told you (and optional favorite drink), "
            "or update/correct their enrolled name or spelling. Only call this after the person has said their name "
            "in the conversation; if they have not, ask for it instead of calling."
        ),
        properties={
            "name": {"type": "string", "description": "The name exactly as the person said or spelled it (use spelled letters if spelled out). Never a placeholder, pronoun, or guess."},
            "favorite_drink": {"type": "string", "description": "Optional favorite drink if mentioned."},
            "target": {"type": "string", "description": "Which person to enroll when multiple people are visible: 'closest' (default), 'left', 'right', 'center', 'unknown', or slot number like '1' or '2'."},
        },
        required=["name"],
    ),
    FunctionSchema(
        name="remember_preference",
        description="Remember a guest's favourite drink and an optional note about them.",
        properties={
            "name": {"type": "string", "description": "Guest's name."},
            "drink": {"type": "string", "description": "Favourite drink."},
            "note": {"type": "string", "description": "Optional short note."},
        },
        required=["name", "drink"],
    ),
    FunctionSchema(
        name="set_pronunciation",
        description="Store how a word should be pronounced when the user corrects you.",
        properties={
            "word": {"type": "string", "description": "The word as written."},
            "phonetic": {"type": "string", "description": "How to say it, spelled phonetically."},
        },
        required=["word", "phonetic"],
    ),
    FunctionSchema(
        name=WEB_SEARCH_TOOL_SCHEMA["function"]["name"],
        description=WEB_SEARCH_TOOL_SCHEMA["function"]["description"],
        properties=WEB_SEARCH_TOOL_SCHEMA["function"]["parameters"]["properties"],
        required=WEB_SEARCH_TOOL_SCHEMA["function"]["parameters"]["required"],
    ),
]


def run_enroll_user(
    models: SharedModels,
    name: str,
    favorite_drink: str | None = None,
    *,
    transcript: str = "",
    target: str = "closest",
) -> dict[str, Any]:
    """Standalone coarse `enroll_user` skill shared by both Agentic (LLM) and Direct (/skills/enroll_user) callers."""
    if models.vision is None:
        return {"status": "FAILED", "reason": "vision_unavailable"}
    spelled = SC.decode_spelled_name(transcript) if transcript else None
    clean_name = " ".join(str(name or "").strip().split())
    # Only override clean_name with decoded spelling if clean_name wasn't explicitly spoken
    if spelled and (not clean_name or clean_name.lower() not in transcript.lower()):
        clean_name = spelled
    if not clean_name or clean_name.lower() in ("rkp", "robin", "user", "guest", "me", "unknown"):
        return {
            "status": "NEED_NAME",
            "instruction": "Ask the user for their name first, then call enroll_user(name=...) on their next message.",
        }
    if transcript:
        hay = (transcript + " " + (spelled or "")).lower()
        tokens = [t for t in clean_name.lower().split() if len(t) >= 2]
        if tokens and not any(t in hay for t in tokens):
            return {
                "status": "NEED_NAME",
                "instruction": "The user has not given their name yet. Ask for their name, then call enroll_user(name=...) once they tell you.",
            }

    target = str(target or "closest").strip() or "closest"
    existing = models.people.find_by_name(clean_name)
    # If the TARGETED person in view is already enrolled under a prior spelling, reuse their person_id
    if existing is None:
        sel = models.vision.select_person(target) if hasattr(models.vision, "select_person") else None
        known_in_view = (sel or {}).get("name")
        if known_in_view:
            existing = models.people.find_by_name(known_in_view)
    person_id = existing.person_id if existing else models.people.next_person_id()
    drink = (" ".join(str(favorite_drink).strip().split()) or None) if favorite_drink else (existing.favorite_drink if existing else None)

    out = models.vision.enroll_person_profile(
        person_id, clean_name, favorite_drink=drink, target=target, capture_appearance=True, allow_rename=True
    )
    if not out.get("ok"):
        fail = {"status": "FAILED", "reason": str(out.get("error") or "no_clear_face")}
        if out.get("in_view"):
            fail["in_view"] = out["in_view"]
        return fail
    person_id = str(out.get("person_id") or person_id)

    rec = PersonRecord(
        person_id=person_id,
        name=str(out.get("name") or clean_name),
        favorite_drink=drink,
        appearance=str(out.get("appearance") or (existing.appearance if existing else "")),
        face_embedding_ref=str(out.get("face_embedding_ref") or f"vec_{person_id}"),
        reid_embedding_ref=existing.reid_embedding_ref if existing else "",
        last_seen_room=existing.last_seen_room if existing else "current",
        is_seated=bool(out.get("is_seated")) if out.get("is_seated") is not None else False,
    )
    models.people.upsert(rec)
    return {
        "status": "SUCCESS",
        "person_id": rec.person_id,
        "name": rec.name,
        "favorite_drink": rec.favorite_drink,
        "appearance": rec.appearance,
        "is_seated": rec.is_seated,
        "target": target,
        "position": out.get("position"),
    }


def register_tools(llm: OpenAILLMService, models: SharedModels, state: CallState) -> None:
    vision = models.vision

    def make_handler(name: str):
        async def handler(params: FunctionCallParams):
            args = dict(params.arguments or {})
            t0 = time.perf_counter()
            try:
                if name == "web_search":
                    out = await asyncio.to_thread(models.search.search, str(args.get("query") or ""))
                elif name == "enroll_user":
                    out = await asyncio.to_thread(
                        run_enroll_user,
                        models,
                        args.get("name", ""),
                        args.get("favorite_drink"),
                        transcript=state.last_user_text,
                        target=str(args.get("target") or "closest"),
                    )
                elif name == "remember_preference":
                    out = await asyncio.to_thread(
                        vision.remember_preference,
                        args.get("name", ""),
                        args.get("drink", ""),
                        args.get("note", ""),
                    )
                    # Mirror favorite_drink into structured PeopleStore if person exists
                    rec = models.people.find_by_name(args.get("name", ""))
                    if rec is not None and args.get("drink"):
                        rec.favorite_drink = str(args["drink"]).strip()
                        models.people.upsert(rec)
                else:
                    fn = getattr(vision, name)
                    out = await asyncio.to_thread(fn, **args)
                result = out if isinstance(out, dict) else {"result": out}
            except Exception as e:  # noqa: BLE001
                logger.exception(f"tool {name} failed")
                result = {"status": "FAILED", "reason": str(e)}
            ms = round((time.perf_counter() - t0) * 1000)
            FEED.add("TOOL", f"{name}({', '.join(f'{k}={v}' for k, v in args.items())})", ms=ms, tool=name)
            await params.result_callback(result)

        return handler

    for schema in TOOL_SCHEMAS:
        llm.register_function(schema.name, make_handler(schema.name))


# ---------------------------------------------------------------- per-call pipeline
def build_task(connection: SmallWebRTCConnection, models: SharedModels, llm_url: str):
    state = CallState()
    transport = SmallWebRTCTransport(
        webrtc_connection=connection,
        params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    )
    stt = ParakeetSTTService(models, state)
    vision = models.vision
    system = SYSTEM_PROMPT
    if vision is not None:
        try:
            line = vision.state_prompt_line()
            if line:
                system += " " + line
        except Exception:  # noqa: BLE001
            logger.exception("state_prompt_line failed")
    cfg = models.config
    llm = OpenAILLMService(
        api_key="local",
        base_url=llm_url.rstrip("/") + "/v1",
        settings=OpenAILLMService.Settings(
            model="qwen3.5-9b",
            system_instruction=system,
            temperature=cfg.llm_temperature,
            max_tokens=cfg.llm_max_tokens,
            extra={
                "extra_body": {
                    "chat_template_kwargs": {"enable_thinking": cfg.enable_thinking},
                    "cache_prompt": True,  # keep llama-server KV prefix hot
                    "id_slot": 0,
                }
            },
        ),
    )
    if vision is not None and cfg.tools_enabled:
        register_tools(llm, models, state)
        context = LLMContext(tools=ToolsSchema(standard_tools=TOOL_SCHEMAS))
    else:
        context = LLMContext()
    tts = LocalTTSService(models, state)
    vad = SileroVADAnalyzer(params=vad_params(cfg))
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=vad,
            # Replaces the default Smart Turn v3 stop strategy (the 5 s hang).
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy(), TranscriptionUserTurnStartStrategy()],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=cfg.speech_timeout_secs)],
            ),
            user_turn_stop_timeout=1.5,
        ),
    )
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            aggregators.user(),
            VisionContextInjector(vision, models.people, state, cfg),
            llm,
            LiveTranscriptTap(state),
            tts,
            transport.output(),
            aggregators.assistant(),
        ]
    )
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=STT_RATE,
            audio_out_sample_rate=models.tts_rate,
            enable_metrics=True,
        ),
    )

    @aggregators.user().event_handler("on_user_turn_started")
    async def _on_user_started(_agg, _strategy):
        state.harness.on_user_speech_start()

    @aggregators.user().event_handler("on_user_turn_stopped")
    async def _on_user_stopped(_agg, strategy, message):
        logger.debug(f"user turn stopped by {type(strategy).__name__}")
        models.search.new_turn()
        if message.content:
            state.last_user_text = message.content
            FEED.add("USER", message.content, **({"stt_ms": state.stt_ms} if state.stt_ms is not None else {}))

    @aggregators.assistant().event_handler("on_assistant_turn_stopped")
    async def _on_assistant_stopped(_agg, message):
        line, state.rkp_line = state.rkp_line, None
        if line is not None:
            extra: dict[str, Any] = {}
            if state.first_audio_ms is not None:
                extra["first_audio_ms"] = state.first_audio_ms
            if message.interrupted:
                extra["interrupted"] = True
            FEED.finish(line, message.content, **extra)
        state.harness.on_turn_complete()

    @transport.event_handler("on_client_disconnected")
    async def _on_disconnected(_transport, _client):
        logger.info(f"Peer {connection.pc_id} disconnected; cancelling pipeline")
        await task.cancel()

    return task, context, state.harness, vad


# ---------------------------------------------------------------- web app
def create_app(models: SharedModels, llm_url: str) -> FastAPI:
    calls: dict[str, asyncio.Task] = {}
    contexts: dict[str, LLMContext] = {}
    harnesses: dict[str, HarnessStateMachine] = {}
    vads: dict[str, SileroVADAnalyzer] = {}
    idle_harness = HarnessStateMachine()
    vision = models.vision

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        for t in list(calls.values()):
            t.cancel()
        if vision is not None:
            try:
                vision.close()
            except Exception:  # noqa: BLE001
                logger.exception("vision.close failed")

    # FastAPI's native OTel hook crashes against the installed opentelemetry
    # (get_logger() arity mismatch) once pipecat registers a provider; we don't use it.
    app = FastAPI(
        title="RKP Pipecat",
        lifespan=lifespan,
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )

    def no_vision():
        return JSONResponse({"error": "vision runtime unavailable"}, status_code=503)

    async def run_call(pc_id: str, task: PipelineTask, connection: SmallWebRTCConnection):
        try:
            await PipelineRunner(handle_sigint=False).run(task)
        except Exception:  # noqa: BLE001
            logger.exception(f"Pipeline {pc_id} crashed")
        finally:
            calls.pop(pc_id, None)
            contexts.pop(pc_id, None)
            harnesses.pop(pc_id, None)
            vads.pop(pc_id, None)
            await connection.disconnect()
            logger.info(f"Call {pc_id} ended ({len(calls)} active)")

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "framework": "pipecat",
            "version": pipecat.__version__,
            "stt": "parakeet-tdt-0.6b-v2-int8",
            "tts": models.tts.voice_name,
            "vision": vision is not None,
            "turn_stop": f"SpeechTimeout(vad_stop={models.config.vad_stop_secs}s,+{models.config.speech_timeout_secs}s)",
            "llm": llm_url,
            "active_calls": len(calls),
        }

    @app.post("/api/offer")
    async def offer(request: Request):
        body = await request.json()
        if not body.get("sdp") or body.get("type") != "offer":
            return JSONResponse({"error": "expected {sdp, type:'offer'}"}, status_code=400)
        fwd = request.headers.get("x-forwarded-for", "")
        host = (request.headers.get("host") or "").split(":")[0]
        is_local = (not fwd) and host in ("127.0.0.1", "localhost", "::1")
        connection = SmallWebRTCConnection(ice_servers=[] if is_local else ICE_SERVERS)
        await connection.initialize(sdp=body["sdp"], type=body["type"])
        task, ctx, hsm, vad = build_task(connection, models, llm_url)
        pc_id = connection.pc_id
        contexts[pc_id] = ctx
        harnesses[pc_id] = hsm
        vads[pc_id] = vad
        calls[pc_id] = asyncio.create_task(run_call(pc_id, task, connection))
        logger.info(f"Call {pc_id} started ({len(calls)} active)")
        return connection.get_answer()

    @app.get("/video_feed")
    async def video_feed():
        if vision is None:
            return no_vision()
        return StreamingResponse(
            vision.mjpeg_stream(), media_type="multipart/x-mixed-replace; boundary=frame"
        )

    @app.post("/phone_frame")
    async def phone_frame(request: Request):
        if vision is None:
            return no_vision()
        raw = await request.body()
        try:
            seq = int(request.query_params.get("seq", "0"))
        except ValueError:
            seq = 0
        out = vision.ingest_phone_frame(raw, seq)
        return out if isinstance(out, dict) else {"ok": True}

    @app.post("/io_source")
    async def io_source(request: Request):
        if vision is None:
            return no_vision()
        body = await request.json()
        out = vision.set_camera_source(body.get("camera", "laptop"))
        return out if isinstance(out, dict) else {"camera": body.get("camera")}

    @app.post("/scan")
    async def scan():
        if vision is None:
            return no_vision()
        t0 = time.perf_counter()
        out = await asyncio.to_thread(vision.scan_scene)
        ms = round((time.perf_counter() - t0) * 1000)
        FEED.add("TOOL", "scan_scene() [button]", ms=ms, tool="scan_scene")
        return out if isinstance(out, dict) else {"result": out}

    @app.post("/skills/enroll_user")
    async def skill_enroll_user(request: Request):
        body = await request.json()
        t0 = time.perf_counter()
        out = await asyncio.to_thread(
            run_enroll_user,
            models,
            str(body.get("name") or ""),
            body.get("favorite_drink"),
            transcript=str(body.get("transcript") or ""),
            target=str(body.get("target") or "closest"),
        )
        ms = round((time.perf_counter() - t0) * 1000)
        FEED.add("TOOL", f"enroll_user(name={body.get('name', '')}, target={body.get('target') or 'closest'}) [skill]", ms=ms, tool="enroll_user")
        return JSONResponse(out, status_code=200 if out.get("status") == "SUCCESS" else 400)

    @app.get("/people")
    async def get_people():
        return {"people": [r.to_dict() for r in models.people.all()]}

    @app.post("/reset")
    async def reset():
        if vision is not None:
            vision.reset()
        models.people.reset()
        for ctx in list(contexts.values()):
            ctx.set_messages([])
        for hsm in list(harnesses.values()):
            hsm.reset()
        idle_harness.reset()
        FEED.clear()
        return {"ok": True}

    @app.get("/events")
    async def events(request: Request):
        q: asyncio.Queue = asyncio.Queue(maxsize=4)
        FEED.listeners.add(q)

        async def gen():
            try:
                yield f"data: {json.dumps(FEED.snapshot())}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"data: {json.dumps(FEED.snapshot())}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                FEED.listeners.discard(q)

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/config")
    async def get_config():
        voices = models.tts.available_voices() if hasattr(models.tts, "available_voices") else [models.tts.voice_name]
        return {"config": models.config.to_dict(), "available_voices": voices}

    @app.post("/config")
    async def update_config(request: Request):
        patch = await request.json()
        if not isinstance(patch, dict):
            return JSONResponse({"error": "expected JSON object"}, status_code=400)
        try:
            updated = models.config.update(patch)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        # Apply live TTS changes
        if hasattr(models.tts, "configure") and any(
            k in patch for k in ("tts_voice", "tts_length_scale", "tts_trim_silence")
        ):
            try:
                await asyncio.to_thread(
                    models.tts.configure,
                    voice=models.config.tts_voice if "tts_voice" in patch else None,
                    length_scale=models.config.tts_length_scale if "tts_length_scale" in patch else None,
                    trim_silence=models.config.tts_trim_silence if "tts_trim_silence" in patch else None,
                )
            except ValueError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
        # Apply live VAD changes to active calls
        if any(k in patch for k in ("vad_stop_secs", "vad_start_secs", "vad_min_volume")):
            new_vad = vad_params(models.config)
            for vad in list(vads.values()):
                vad.set_params(new_vad)
        return {"ok": True, "config": updated}

    @app.get("/state")
    async def get_state():
        base: dict[str, Any] = {}
        if vision is not None:
            try:
                base = dict(vision.state())
            except Exception as e:  # noqa: BLE001
                base = {"vision_error": str(e)}
        active_hsm = next(reversed(harnesses.values()), idle_harness)
        return {
            **base,
            "vision": vision is not None,
            "transcript": FEED.snapshot(),
            "active_calls": len(calls),
            "voice": models.tts.voice_name,
            "config": models.config.to_dict(),
            "harness": active_hsm.snapshot_dict(),
            "people_profiles": [r.to_dict() for r in models.people.all()],
        }

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return INDEX_HTML

    return app


INDEX_HTML = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0f1115">
<title>RKP Voice</title>
<style>
:root{--bg:#0f1115;--card:#181b22;--line:#262a33;--fg:#e8eaf0;--mut:#8a90a0;--acc:#3b82f6;
  --bad:#ef4444;--ok:#22c55e;--warn:#f59e0b;--tool:#a78bfa}
*{box-sizing:border-box}
html,body{margin:0;height:100dvh;background:var(--bg);color:var(--fg);
  font:15px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;overflow:hidden}
.app{height:100dvh;display:flex;flex-direction:column;
  padding:calc(8px + env(safe-area-inset-top)) 12px calc(8px + env(safe-area-inset-bottom))}
header{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding-bottom:8px}
header h1{margin:0;font-size:17px;font-weight:650;margin-right:auto}
.badge{padding:4px 10px;border-radius:999px;background:var(--card);color:var(--mut);font-size:12px;white-space:nowrap}
.badge.connecting{color:var(--warn)}.badge.connected{color:var(--ok)}.badge.failed{color:var(--bad)}
.body{flex:1;min-height:0;display:flex;flex-direction:column;gap:10px}
@media (min-width:900px){.body{flex-direction:row}.cam{width:44%}.chat{flex:1}}
.cam{display:flex;flex-direction:column;gap:8px;min-height:0}
.frame{background:#000;border-radius:12px;overflow:hidden;aspect-ratio:4/3;max-height:34dvh;
  display:flex;align-items:center;justify-content:center;color:var(--mut);font-size:13px}
@media (min-width:900px){.frame{max-height:none}}
.frame img{width:100%;height:100%;object-fit:contain;display:block}
.row{display:flex;gap:6px;flex-wrap:wrap}
button{min-height:48px;min-width:48px;border:0;border-radius:12px;font:inherit;font-weight:600;
  color:var(--fg);background:var(--card);cursor:pointer;padding:0 12px;-webkit-tap-highlight-color:transparent}
button:disabled{opacity:.4}
.row button{flex:1}
.ctrlbar{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.ctrlbar button,.ctrlbar select{min-height:36px;min-width:0;padding:0 10px;border-radius:10px;font-size:12px;
  font-weight:600;color:var(--fg);background:var(--card);border:1px solid var(--line);cursor:pointer}
.ctrlbar button.on{border-color:var(--ok);color:var(--ok)}
.chips{display:flex;gap:6px;flex-wrap:wrap;min-height:20px}
.chip{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-size:12px}
.chat{flex:1;min-height:0;display:flex;flex-direction:column;gap:8px}
#log{flex:1;min-height:0;overflow-y:auto;display:flex;flex-direction:column;gap:6px;
  background:var(--card);border-radius:12px;padding:10px}
.msg{max-width:85%;padding:7px 11px;border-radius:14px;word-wrap:break-word}
.msg small{display:block;color:var(--mut);font-size:11px;margin-bottom:2px}
.msg.USER{align-self:flex-end;background:var(--acc);color:#fff}
.msg.USER small{color:#dbe7ff}
.msg.RKP{align-self:flex-start;background:#232733}
.msg.RKP.streaming::after{content:"\\258c";margin-left:2px;color:var(--acc);animation:blink 1s steps(1) infinite}
@keyframes blink{50%{opacity:0}}
.msg.TOOL{align-self:center;background:transparent;border:1px solid var(--tool);color:var(--tool);font-size:12px}
.empty{color:var(--mut);text-align:center;margin:auto;font-size:13px}
.ctl{display:flex;gap:8px}
#go{flex:1;min-height:60px;font-size:18px;background:var(--acc);color:#fff}
#go.on{background:var(--bad)}
#mute.on{background:var(--warn);color:#111}
#err{color:var(--bad);font-size:13px;min-height:16px}
</style></head>
<body><div class="app">
<header>
  <h1>RKP &middot; Pipecat WebRTC</h1>
  <span id="phase" class="badge">phase: idle</span>
  <span id="state" class="badge">disconnected</span>
  <span id="voice" class="badge">voice: &hellip;</span>
</header>
<div class="body">
  <section class="cam">
    <div class="frame" id="frame"><img id="cam" alt="camera"></div>
    <div class="row">
      <button id="src">Cam: Laptop</button>
      <button id="flip" disabled>Flip</button>
      <button id="enroll">Enroll</button>
      <button id="scan">Scan Scene</button>
      <button id="reset">Reset</button>
    </div>
    <div class="ctrlbar">
      <button id="c-vis" class="on">Vision: always</button>
      <button id="c-id" class="on">ID: on</button>
      <select id="c-voice" title="TTS Voice">
        <option value="alan">alan</option>
        <option value="northern">northern</option>
        <option value="cori">cori</option>
      </select>
      <select id="c-speed" title="TTS Speed">
        <option value="0.78">0.78 fast</option>
        <option value="0.84">0.84 snappy</option>
        <option value="0.94">0.94 normal</option>
        <option value="1.05">1.05 calm</option>
      </select>
      <select id="c-vad" title="VAD Stop">
        <option value="0.35">VAD 0.35s</option>
        <option value="0.45">VAD 0.45s</option>
        <option value="0.6">VAD 0.60s</option>
        <option value="0.8">VAD 0.80s</option>
      </select>
    </div>
    <div class="chips" id="guests"></div>
  </section>
  <section class="chat">
    <div id="log"><div class="empty">Tap Start Voice and say hello.</div></div>
    <div id="err"></div>
    <div class="ctl">
      <button id="go">Start Voice</button>
      <button id="mute" disabled>Mute</button>
    </div>
  </section>
</div>
<audio id="out" autoplay playsinline></audio>
<video id="pv" autoplay playsinline muted style="display:none"></video>
<canvas id="pc" style="display:none"></canvas>
</div>
<script>
const $ = (id) => document.getElementById(id);
const H = { "ngrok-skip-browser-warning": "1" };
let pc = null, mic = null, muted = false, connecting = false;
let camSrc = "laptop", facing = "environment", phoneStream = null, phoneTimer = null, seq = 0;
let lastKey = "";

function setState(s) { const b = $("state"); b.textContent = s; b.className = "badge " + s; }
function showErr(e) { $("err").textContent = e ? (e.message || String(e)) : ""; }
async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: { ...H, ...(opts.headers || {}) } });
  if (!r.ok) throw new Error(path + " HTTP " + r.status);
  return r.json();
}
function post(path, body) {
  return api(path, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}) });
}

// ---------------- camera
function startFeed() {
  $("cam").onerror = () => { $("frame").textContent = "camera unavailable"; };
  $("cam").src = "/video_feed?t=" + Date.now();
}
async function startPhoneCam() {
  stopPhoneCam();
  phoneStream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: facing, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
  const v = $("pv"); v.srcObject = phoneStream; await v.play();
  const c = $("pc"), ctx = c.getContext("2d");
  let busy = false;
  phoneTimer = setInterval(() => {
    if (busy || !v.videoWidth) return;
    c.width = v.videoWidth; c.height = v.videoHeight; ctx.drawImage(v, 0, 0);
    busy = true;
    c.toBlob((blob) => {
      if (!blob) { busy = false; return; }
      fetch("/phone_frame?seq=" + (seq++), { method: "POST",
        headers: { ...H, "Content-Type": "image/jpeg" }, body: blob })
        .catch(() => {}).finally(() => { busy = false; });
    }, "image/jpeg", 0.7);
  }, 1000 / 12);
}
function stopPhoneCam() {
  if (phoneTimer) { clearInterval(phoneTimer); phoneTimer = null; }
  if (phoneStream) { phoneStream.getTracks().forEach((t) => t.stop()); phoneStream = null; }
}
$("src").onclick = async () => {
  const next = camSrc === "laptop" ? "phone" : "laptop";
  try {
    if (next === "phone") await startPhoneCam(); else stopPhoneCam();
    await post("/io_source", { camera: next });
    camSrc = next;
    $("src").textContent = "Cam: " + (next === "phone" ? "Phone" : "Laptop");
    $("flip").disabled = next !== "phone";
    showErr("");
  } catch (e) { stopPhoneCam(); showErr(e); }
};
$("flip").onclick = async () => {
  facing = facing === "environment" ? "user" : "environment";
  try { await startPhoneCam(); } catch (e) { showErr(e); }
};
$("enroll").onclick = async () => {
  const name = (window.prompt("Guest name to enroll:") || "").trim();
  if (!name) return;
  const drink = (window.prompt("Favorite drink (optional):") || "").trim() || null;
  let target = "closest";
  if (lastTracked.length > 1) {
    target = (window.prompt(`${lastInView}\nWho is ${name}? closest, left, center, right, unknown, or slot 1-${lastTracked.length}:`, "closest") || "closest").trim() || "closest";
  }
  $("enroll").disabled = true;
  try {
    const res = await post("/skills/enroll_user", { name, favorite_drink: drink, target });
    if (res.status !== "SUCCESS") showErr(res.reason || res.instruction || "enroll failed");
    else showErr("");
    poll();
  } catch (e) { showErr(e); }
  finally { $("enroll").disabled = false; }
};
$("scan").onclick = async () => {
  $("scan").disabled = true;
  try { await post("/scan"); poll(); } catch (e) { showErr(e); }
  finally { $("scan").disabled = false; }
};
$("reset").onclick = async () => {
  try { await post("/reset"); lastKey = ""; poll(); } catch (e) { showErr(e); }
};

// ---------------- state + transcript
function guestNames(s) {
  const p = s.people_profiles || [];
  if (Array.isArray(p) && p.length) {
    return p.map((x) => {
      const bits = [x.name || x.person_id];
      if (x.favorite_drink) bits.push(x.favorite_drink);
      if (x.appearance) bits.push(x.appearance);
      return bits.join(" \u00b7 ");
    });
  }
  const g = s.guests || s.faces || s.enrolled || s.known_faces || [];
  const list = Array.isArray(g) ? g : Object.keys(g);
  return list.map((x) => (typeof x === "string" ? x : (x.name || JSON.stringify(x))));
}
function renderTranscript(t) {
  const key = t.map((m) => (m.id || m.t) + ":" + (m.text || "").length + ":" + (m.streaming ? 1 : 0) + ":" + (m.first_audio_ms ?? "")).join("|");
  if (key === lastKey) return;
  lastKey = key;
  const log = $("log");
  const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 48;
  log.innerHTML = "";
  if (!t.length) { log.innerHTML = '<div class="empty">Tap Start Voice and say hello.</div>'; return; }
  for (const m of t) {
    const el = document.createElement("div");
    el.className = "msg " + m.role + (m.streaming ? " streaming" : "");
    const meta = document.createElement("small");
    const bits = [m.role === "TOOL" ? "tool" : m.role];
    if (m.stt_ms != null) bits.push("stt " + m.stt_ms + " ms");
    if (m.first_audio_ms != null) bits.push("reply " + m.first_audio_ms + " ms");
    if (m.ms != null) bits.push(m.ms + " ms");
    meta.textContent = bits.join(" \u00b7 ");
    el.appendChild(meta);
    el.appendChild(document.createTextNode(m.text || ""));
    log.appendChild(el);
  }
  if (atBottom || t.length <= 3) log.scrollTop = log.scrollHeight;
}
let cfg = {};
async function patchConfig(p) {
  try {
    const res = await post("/config", p);
    if (res.config) syncConfigUI(res.config);
    showErr("");
  } catch (e) { showErr(e); }
}
function syncConfigUI(c) {
  if (!c) return;
  cfg = c;
  const visOn = c.vision_mode === "always";
  $("c-vis").textContent = "Vision: " + (c.vision_mode || "always");
  $("c-vis").classList.toggle("on", visOn);
  $("c-id").textContent = "ID: " + (c.inject_identity ? "on" : "off");
  $("c-id").classList.toggle("on", !!c.inject_identity);
  if (c.tts_voice) $("c-voice").value = c.tts_voice;
  if (c.tts_length_scale != null) $("c-speed").value = String(c.tts_length_scale);
  if (c.vad_stop_secs != null) $("c-vad").value = String(c.vad_stop_secs);
}
$("c-vis").onclick = () => patchConfig({ vision_mode: cfg.vision_mode === "always" ? "off" : "always" });
$("c-id").onclick = () => patchConfig({ inject_identity: !cfg.inject_identity });
$("c-voice").onchange = (e) => patchConfig({ tts_voice: e.target.value });
$("c-speed").onchange = (e) => patchConfig({ tts_length_scale: parseFloat(e.target.value) });
$("c-vad").onchange = (e) => patchConfig({ vad_stop_secs: parseFloat(e.target.value) });

function render(s) {
  if (s.voice) $("voice").textContent = "voice: " + s.voice;
  if (s.harness && s.harness.phase) $("phase").textContent = "phase: " + s.harness.phase;
  if (s.config) syncConfigUI(s.config);
  const chips = $("guests"); chips.innerHTML = "";
  for (const n of guestNames(s)) {
    const el = document.createElement("span"); el.className = "chip"; el.textContent = n; chips.appendChild(el);
  }
  renderTranscript(s.transcript || []);
}
function startEvents() {
  try {
    const es = new EventSource("/events");
    es.onmessage = (ev) => {
      try { renderTranscript(JSON.parse(ev.data)); } catch (e) {}
    };
  } catch (e) {}
}
let lastTracked = [], lastInView = "";
async function poll() {
  try {
    const s = await api("/state");
    lastTracked = Array.isArray(s.tracked_people) ? s.tracked_people : [];
    lastInView = s.in_view_summary || "";
    render(s);
  } catch (e) { /* server busy or restarting */ }
}
setInterval(poll, 1000);

// ---------------- WebRTC voice
function waitIce(conn, timeoutMs = 1500) {
  if (conn.iceGatheringState === "complete") return Promise.resolve();
  return new Promise((res) => {
    const t = setTimeout(res, timeoutMs);
    conn.addEventListener("icegatheringstatechange", () => {
      if (conn.iceGatheringState === "complete") { clearTimeout(t); res(); }
    });
  });
}
async function start() {
  if (connecting) return;
  connecting = true;
  showErr("");
  setState("connecting");
  $("go").disabled = true;
  $("go").textContent = "Connecting…";
  try {
    mic = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const isLocal = ["127.0.0.1", "localhost", "::1"].includes(location.hostname);
    const conn = new RTCPeerConnection(
      isLocal ? { iceServers: [] } : { iceServers: [{ urls: "stun:stun.l.google.com:19302" }] }
    );
    pc = conn;
    conn.addTransceiver(mic.getAudioTracks()[0], { direction: "sendrecv" });
    conn.ontrack = (e) => { $("out").srcObject = e.streams[0] || new MediaStream([e.track]); };
    conn.onconnectionstatechange = () => {
      if (pc !== conn) return;
      const s = conn.connectionState;
      if (s === "connected" || s === "connecting") setState(s);
      else if (s === "failed" || s === "closed" || (s === "disconnected" && !connecting)) {
        stop(s === "failed" ? "failed" : "disconnected");
      }
    };
    await conn.setLocalDescription(await conn.createOffer());
    await waitIce(conn, isLocal ? 400 : 1500);
    if (pc !== conn) return;
    const answer = await post("/api/offer", { sdp: conn.localDescription.sdp, type: conn.localDescription.type });
    if (pc !== conn) return;
    await conn.setRemoteDescription(answer);
    if (pc !== conn) return;
    $("go").textContent = "Disconnect";
    $("go").classList.add("on");
    $("mute").disabled = false;
  } finally {
    connecting = false;
    $("go").disabled = false;
  }
}
function stop(state = "disconnected") {
  connecting = false;
  if (pc) { pc.onconnectionstatechange = null; pc.close(); pc = null; }
  if (mic) { mic.getTracks().forEach((t) => t.stop()); mic = null; }
  muted = false; $("mute").textContent = "Mute"; $("mute").classList.remove("on");
  $("mute").disabled = true; $("go").disabled = false;
  $("go").textContent = "Start Voice"; $("go").classList.remove("on");
  setState(state);
}
$("go").onclick = async () => {
  if (connecting) return;
  if (pc) return stop();
  try { await start(); } catch (e) { stop("failed"); showErr(e); }
};
$("mute").onclick = () => {
  if (!mic) return;
  muted = !muted;
  mic.getAudioTracks().forEach((t) => (t.enabled = !muted));
  $("mute").textContent = muted ? "Unmute" : "Mute";
  $("mute").classList.toggle("on", muted);
};

startFeed();
startEvents();
poll();
</script>
</body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Robin Pipecat voice server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--llm-url", default="http://127.0.0.1:8082")
    args = ap.parse_args()
    llm_url = args.llm_url.rstrip("/").removesuffix("/v1")
    app = create_app(SharedModels(llm_url), llm_url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
