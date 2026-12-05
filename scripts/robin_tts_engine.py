"""Robin local TTS engine: stock Piper (British voices) on a tuned ONNX Runtime session.

Env:
    ROBIN_VOICE             alan (default) | northern | cori
    ROBIN_TTS_LENGTH_SCALE  default 0.94 (<1 = faster speech)

API:
    eng = LocalTTSEngine()
    eng.synth_pcm16(text) -> bytes                                # raw PCM16 mono
    eng.synth_chunks(text, chunk_bytes=4096) -> Iterator[bytes]   # streams per sentence
    eng.configure(voice="cori", length_scale=1.0) -> dict          # live, no restart
    eng.available_voices(), eng.voice_key, eng.voice_name, eng.sample_rate, eng.length_scale
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Iterator

import onnxruntime as ort
from piper_tts import PiperVoice, SynthesisConfig

PIPER_DIR = Path(__file__).resolve().parents[1] / "models" / "piper"
VOICES = {
    "alan": "en_GB-alan-medium",
    "northern": "en_GB-northern_english_male-medium",
    "cori": "en_GB-cori-medium",
}
DEFAULT_VOICE, FALLBACK_VOICE = "alan", "northern"


def _onnx(key: str) -> Path | None:
    stem = VOICES.get(key)
    path = PIPER_DIR / f"{stem}.onnx" if stem else None
    return path if path and path.exists() else None


class LocalTTSEngine:
    """Thread-safe in-process Piper TTS returning PCM16 (Piper's own peak normalisation)."""

    trim_silence = False  # kept for API compatibility; stock Piper output is used as-is

    def __init__(self, voice: str | None = None, length_scale: float | None = None) -> None:
        self._lock = threading.Lock()
        self._cache: dict[str, PiperVoice] = {}
        key = (voice or os.environ.get("ROBIN_VOICE", DEFAULT_VOICE)).strip().lower()
        if _onnx(key) is None:
            key = FALLBACK_VOICE
            if _onnx(key) is None:
                raise FileNotFoundError(f"No Piper voice for {voice!r} (or fallback) under {PIPER_DIR}")
        if length_scale is None:
            length_scale = float(os.environ.get("ROBIN_TTS_LENGTH_SCALE", "0.94"))
        self._cfg = SynthesisConfig(length_scale=float(length_scale), normalize_audio=True)
        self._activate(key)
        self.synth_pcm16("Hello, I'm Robin.")  # warm-up (ORT arena + espeak)

    def _activate(self, key: str) -> None:
        v = self._cache.get(key)
        if v is None:
            path = _onnx(key)
            v = PiperVoice.load(path)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            v.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
            self._cache[key] = v
        self._voice, self.voice_key, self.voice_name = v, key, VOICES[key]
        self.sample_rate = int(v.config.sample_rate)

    @property
    def voice(self) -> PiperVoice:
        return self._voice

    @property
    def length_scale(self) -> float:
        return float(self._cfg.length_scale)

    @staticmethod
    def available_voices() -> list[str]:
        return [k for k in VOICES if _onnx(k)]

    def configure(
        self, *, voice: str | None = None, length_scale: float | None = None, trim_silence: bool | None = None
    ) -> dict:
        """Live-switch voice / speed from the next sentence. `trim_silence` is accepted and ignored."""
        key = voice.strip().lower() if voice is not None else None
        if key is not None and _onnx(key) is None:
            raise ValueError(f"Voice {voice!r} unavailable; have {self.available_voices()}")
        if length_scale is not None and not float(length_scale) > 0:
            raise ValueError("length_scale must be > 0")
        with self._lock:
            if key is not None and key != self.voice_key:
                self._activate(key)
            if length_scale is not None:
                self._cfg = SynthesisConfig(length_scale=float(length_scale), normalize_audio=True)
            return {
                "voice": self.voice_key,
                "voice_name": self.voice_name,
                "length_scale": self.length_scale,
                "trim_silence": self.trim_silence,
                "sample_rate": self.sample_rate,
            }

    def _sentences(self, text: str) -> Iterator[bytes]:
        with self._lock:  # snapshot so a live configure() never splits an utterance
            voice, cfg = self._voice, self._cfg
        for chunk in voice.synthesize(text, syn_config=cfg):
            yield chunk.audio_int16_bytes

    def synth_pcm16(self, text: str) -> bytes:
        text = (text or "").strip()
        return b"".join(self._sentences(text)) if text else b""

    def synth_chunks(self, text: str, chunk_bytes: int = 4096) -> Iterator[bytes]:
        """Yield PCM16 chunks as each sentence finishes (low time-to-first-audio)."""
        text = (text or "").strip()
        if not text:
            return
        chunk_bytes = max(2, chunk_bytes - (chunk_bytes % 2))
        for pcm in self._sentences(text):
            for i in range(0, len(pcm), chunk_bytes):
                yield pcm[i : i + chunk_bytes]
