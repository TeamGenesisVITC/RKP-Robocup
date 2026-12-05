"""Robin local TTS engine: Piper (British voices) on a tuned ONNX Runtime session.

Env:
    ROBIN_VOICE             alan (default) | northern | cori
    ROBIN_TTS_LENGTH_SCALE  default 0.94 (<1 = faster speech)

API:
    eng = LocalTTSEngine()
    eng.voice_name, eng.sample_rate
    eng.synth_pcm16(text) -> bytes                     # raw PCM16 mono
    eng.synth_chunks(text, chunk_bytes=4096) -> Iterator[bytes]   # streams per sentence
    eng.configure(voice="cori", length_scale=1.0, trim_silence=False) -> dict  # live, no restart
    eng.available_voices(), eng.voice_key, eng.length_scale, eng.trim_silence

Run directly to benchmark:  python scripts/robin_tts_engine.py [--runs 5]
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Iterator

import numpy as np
import onnxruntime as ort
from piper_tts import PiperVoice, SynthesisConfig

ROOT = Path(__file__).resolve().parents[1]
PIPER_DIR = ROOT / "models" / "piper"

VOICES = {
    "alan": "en_GB-alan-medium",
    "northern": "en_GB-northern_english_male-medium",
    "cori": "en_GB-cori-medium",
}
DEFAULT_VOICE = "alan"
FALLBACK_VOICE = "northern"

PEAK_DBFS = -1.5
PEAK = 10 ** (PEAK_DBFS / 20)  # ~0.841
MAX_GAIN = 4.0  # never boost a quiet sentence by more than +12 dB
PRESENCE = 0.2  # first-difference high-frequency tilt (~+2.9 dB at Nyquist, ~0 dB at 300 Hz)
FADE_MS = 4  # tiny fade in/out to avoid clicks at sentence boundaries
TRIM_THRESH = 0.008  # ~-42 dBFS: below this at the edges is vocoder silence
TRIM_PRE_MS, TRIM_TAIL_MS = 8, 20


def _resolve_model(name: str) -> tuple[str, Path]:
    key = (name or DEFAULT_VOICE).strip().lower()
    for k in (key, FALLBACK_VOICE):
        stem = VOICES.get(k)
        if stem and (PIPER_DIR / f"{stem}.onnx").exists():
            return k, PIPER_DIR / f"{stem}.onnx"
    raise FileNotFoundError(f"No Piper voice found for {name!r} (or fallback) under {PIPER_DIR}")


class LocalTTSEngine:
    """Thread-safe in-process Piper TTS returning crisp, peak-normalised PCM16."""

    def __init__(self, voice: str | None = None, length_scale: float | None = None) -> None:
        key, onnx_path = _resolve_model(voice or os.environ.get("ROBIN_VOICE", DEFAULT_VOICE))
        if length_scale is None:
            length_scale = float(os.environ.get("ROBIN_TTS_LENGTH_SCALE", "0.94"))

        self._lock = threading.Lock()
        self._voice_cache: dict[str, PiperVoice] = {}
        self._trim = True
        # We do our own normalisation, so turn Piper's full-scale normaliser off.
        self._cfg = SynthesisConfig(length_scale=float(length_scale), normalize_audio=False)
        self._activate(key, self._load(key, onnx_path))
        self.synth_pcm16("Hello, I'm Robin.")  # warm-up (ORT arena + espeak)

    # ------------------------------------------------------------- voice mgmt
    def _load(self, key: str, onnx_path: Path) -> PiperVoice:
        if key in self._voice_cache:
            return self._voice_cache[key]
        v = PiperVoice.load(onnx_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        v.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._voice_cache[key] = v
        return v

    def _activate(self, key: str, v: PiperVoice) -> None:
        """Swap the active voice; caller holds the lock (or is __init__)."""
        sr = int(v.config.sample_rate)
        self._voice, self.voice_key, self.voice_name, self.sample_rate = v, key, VOICES[key], sr
        self._fade = max(1, int(sr * FADE_MS / 1000))
        self._pre_pad = int(sr * TRIM_PRE_MS / 1000)
        self._tail_pad = int(sr * TRIM_TAIL_MS / 1000)

    @property
    def voice(self) -> PiperVoice:
        return self._voice

    @property
    def length_scale(self) -> float:
        return float(self._cfg.length_scale)

    @property
    def trim_silence(self) -> bool:
        return self._trim

    @staticmethod
    def available_voices() -> list[str]:
        return [k for k, stem in VOICES.items() if (PIPER_DIR / f"{stem}.onnx").exists()]

    def configure(
        self,
        *,
        voice: str | None = None,
        length_scale: float | None = None,
        trim_silence: bool | None = None,
    ) -> dict:
        """Live-switch voice / speed / silence trim. Takes effect from the next sentence."""
        if voice is not None:
            key = voice.strip().lower()
            stem = VOICES.get(key)
            onnx_path = PIPER_DIR / f"{stem}.onnx" if stem else None
            if onnx_path is None or not onnx_path.exists():
                raise ValueError(f"Voice {voice!r} unavailable; have {self.available_voices()}")
        if length_scale is not None and not float(length_scale) > 0:
            raise ValueError("length_scale must be > 0")
        with self._lock:
            if voice is not None and key != self.voice_key:
                self._activate(key, self._load(key, onnx_path))
            if length_scale is not None:
                self._cfg = SynthesisConfig(length_scale=float(length_scale), normalize_audio=False)
            if trim_silence is not None:
                self._trim = bool(trim_silence)
            return {
                "voice": self.voice_key,
                "voice_name": self.voice_name,
                "length_scale": self.length_scale,
                "trim_silence": self._trim,
                "sample_rate": self.sample_rate,
            }

    # ------------------------------------------------------------- internals
    def _polish(self, audio: np.ndarray, trim: bool, fade: int, pre: int, tail: int) -> bytes:
        x = audio.astype(np.float32)
        if x.size == 0:
            return b""
        x = x - float(x.mean())  # DC removal
        # Trim Piper's ~150-220 ms leading / trailing vocoder silence (keep 8 ms pre-pad, 20 ms tail).
        loud = np.flatnonzero(np.abs(x) > TRIM_THRESH) if trim else np.empty(0)
        if loud.size:
            x = x[max(0, loud[0] - pre) : loud[-1] + 1 + tail]
        # Gentle presence lift: y[n] = x[n] + a*(x[n] - x[n-1])
        y = x.copy()
        y[1:] += PRESENCE * (x[1:] - x[:-1])
        f = min(fade, y.size // 2)
        if f:
            ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
            y[:f] *= ramp
            y[-f:] *= ramp[::-1]
        peak = float(np.max(np.abs(y)))
        if peak > 1e-6:
            y *= min(PEAK / peak, MAX_GAIN)
        return (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    def _sentence_phonemes(self, text: str) -> list[list[str]]:
        with self._lock:
            return [p for p in self._voice.phonemize(text) if p]

    def _render(self, phonemes: list[str]) -> bytes:
        with self._lock:
            ids = self._voice.phonemes_to_ids(phonemes)
            audio = self._voice.phoneme_ids_to_audio(ids, self._cfg)
            params = (self._trim, self._fade, self._pre_pad, self._tail_pad)
        if isinstance(audio, tuple):
            audio = audio[0]
        return self._polish(audio, *params)

    # ------------------------------------------------------------- public API
    def synth_pcm16(self, text: str) -> bytes:
        text = (text or "").strip()
        if not text:
            return b""
        return b"".join(self._render(p) for p in self._sentence_phonemes(text))

    def synth_chunks(self, text: str, chunk_bytes: int = 4096) -> Iterator[bytes]:
        """Yield PCM16 chunks as each sentence finishes (low time-to-first-audio)."""
        text = (text or "").strip()
        if not text:
            return
        chunk_bytes = max(2, chunk_bytes - (chunk_bytes % 2))
        for phonemes in self._sentence_phonemes(text):
            pcm = self._render(phonemes)
            for i in range(0, len(pcm), chunk_bytes):
                yield pcm[i : i + chunk_bytes]


# ----------------------------------------------------------------- benchmark
def _bench(runs: int, voices: list[str], out_dir: Path | None) -> None:
    import statistics
    import time
    import wave

    sentences = {
        "short(~1.5s)": "Right, I'll sort that out for you now.",
        "long(~5s)": "Honestly, mate, the quickest way there is the Northern line, "
        "then a short walk past the station. Shall I text you the route?",
    }
    for v in voices:
        t0 = time.perf_counter()
        eng = LocalTTSEngine(voice=v)
        load_ms = (time.perf_counter() - t0) * 1000
        print(f"\n{eng.voice_name}  sr={eng.sample_rate}  load+warmup={load_ms:.0f} ms")
        for label, s in sentences.items():
            times, pcm = [], b""
            for _ in range(runs):
                t = time.perf_counter()
                pcm = eng.synth_pcm16(s)
                times.append((time.perf_counter() - t) * 1000)
            ttfa = []
            for _ in range(runs):
                t = time.perf_counter()
                next(eng.synth_chunks(s))
                ttfa.append((time.perf_counter() - t) * 1000)
            dur = len(pcm) / 2 / eng.sample_rate
            med = statistics.median(times)
            peak = np.max(np.abs(np.frombuffer(pcm, "<i2"))) / 32768
            print(
                f"  {label:13s} median={med:6.1f} ms  min={min(times):6.1f}  "
                f"first-chunk={statistics.median(ttfa):6.1f} ms  audio={dur:.2f} s  "
                f"RTF={med / 1000 / dur:.3f}  peak={20 * np.log10(peak):.2f} dBFS"
            )
            if out_dir:
                out_dir.mkdir(parents=True, exist_ok=True)
                with wave.open(str(out_dir / f"{eng.voice_key}_{label[:5]}.wav"), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(eng.sample_rate)
                    w.writeframes(pcm)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--voices", default="alan,northern,cori")
    ap.add_argument("--wav-dir", type=Path, default=None)
    a = ap.parse_args()
    _bench(a.runs, a.voices.split(","), a.wav_dir)
