# RKP (`robin-demo`) — Real-Time Local Voice + Vision HRI Stack

Sub-second, 100% local voice + vision assistant built on **Pipecat `1.17.0` SmallWebRTC**, **NVIDIA Parakeet TDT 0.6B v2**, **Qwen3.5-9B-MTP (VLM)** via `llama-server`, **Piper `en_GB-alan-medium`** TTS, and **YuNet + SFace** live Face ID.

Designed on an RTX 4060 Laptop (8 GB VRAM, i7-13650HX) as a portable prototype targeting Jetson Orin NX 16 GB.

## Architecture

```
Browser (Laptop or Phone over HTTPS/ngrok)
  ├── WebRTC Audio (Opus, AEC/NS/AGC) ──► Pipecat SmallWebRTCTransport
  │       ├── Silero VAD (stop_secs=0.55, start_secs=0.15, min_volume=0.35)
  │       ├── SpeechTimeoutUserTurnStopStrategy (+0.10s; replaces 5s Smart Turn v3 hang)
  │       ├── Parakeet TDT 0.6B v2 int8 (sherpa-onnx, trailing_silence_secs=0.5)
  │       ├── Qwen3.5-9B-MTP via llama-server (enable_thinking=False, cache_prompt=True, id_slot=0)
  │       │     └── Function tools: enroll_face, scan_scene(question?), remember_preference, set_pronunciation
  │       ├── LiveTranscriptTap ──► SSE /events (token-by-token UI streaming)
  │       └── LocalTTSEngine (Piper en_GB-alan-medium, ORT intra=4/inter=1, +3 dB clarity lift)
  └── Video (24 FPS MJPEG /video_feed + /phone_frame)
          └── VisionToolsRuntime (on-demand camera w/ 1.5s idle release, 6 Hz YuNet + SFace Face ID)
```

## Measured Latency (RTX 4060 Laptop 8 GB + i7-13650HX)

| Stage | Measured |
|---|---|
| Parakeet TDT 0.6B v2 int8 STT | **170–340 ms** |
| Turn-stop after speech ends (`SpeechTimeoutUserTurnStopStrategy`) | **~600–800 ms** (down from ~5,000 ms Smart Turn v3) |
| Qwen3.5-9B-MTP TTFB (KV cache warm, `id_slot=0`) | **150–550 ms** |
| Piper `en_GB-alan-medium` TTS first chunk (`length_scale=0.84`) | **50–120 ms** (RTF 0.030, 33× faster than RT) |
| End-to-end first-audio reply | **615–811 ms** |
| Live `enroll_face` tool + bounding-box update | **22 ms** |

## Recipe: Reproduce from Scratch

### 1. Install Python dependencies (Python 3.11+)
```bash
pip install -r requirements.txt
```

### 2. Download local models into `models/`

1. **LLM + VLM (`models/qwen35-9b/`):**
   - `Qwen3.5-9B-MTP-Q4_K_M.gguf`
   - `mmproj-Qwen3.5-9B-F16.gguf`
2. **STT (`models/stt/parakeet-tdt-0.6b-v2-int8/`):**
   - [sherpa-onnx `parakeet-tdt-0.6b-v2-int8`](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) (`encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt`)
3. **TTS (`models/piper/`):**
   - `en_GB-alan-medium.onnx` + `en_GB-alan-medium.onnx.json` (from `rhasspy/piper-voices`)
   - Optional alternates: `en_GB-northern_english_male-medium`, `en_GB-cori-medium`
4. **Face ID (`models/face/`):**
   - `face_detection_yunet_2023mar.onnx`
   - `face_recognition_sface_2021dec.onnx`

### 3. Start `llama-server` (port 8082)
```bash
# Pin -t 6 to P-cores on hybrid CPUs (avoids E-core straggler spikes)
LLAMA_MTP_CHAIN=1 llama-server   -m models/qwen35-9b/Qwen3.5-9B-MTP-Q4_K_M.gguf   --mmproj models/qwen35-9b/mmproj-Qwen3.5-9B-F16.gguf   --host 127.0.0.1 --port 8082   -ngl 99 -t 6 -c 4096 -np 1 -fa on   --cache-type-k q8_0 --cache-type-v q8_0   --jinja --spec-type draft-mtp --spec-draft-n-max 5
```

### 4. Start RKP Pipecat Server (port 8095)
```bash
ROBIN_VOICE=alan ROBIN_TTS_LENGTH_SCALE=0.84   python scripts/robin_pipecat.py --host 127.0.0.1 --port 8095 --llm-url http://127.0.0.1:8082
```

Open `http://127.0.0.1:8095` on your laptop, or expose over HTTPS for your phone (camera + mic require a secure context):
```bash
ngrok http 8095
```

## Key Engineering Notes

- **Killing the 5s Pipecat turn-stop hang:** Pipecat 1.17's default `LLMUserAggregatorParams` runs Smart Turn v3, which frequently stalls 3–5 s on short utterances. Replacing it with `SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.10)` + `finalized=True` + `ttfs_p99_latency=0.35` drops turn-stop latency ~6–8×.
- **Preventing clipped final words in Parakeet TDT:** Keep `SegmentedSTTService(trailing_silence_secs=0.5)`. It appends synthetic zero-silence to the decoded PCM segment (0 ms extra wall-clock wait) so the transducer flushes final phonemes cleanly.
- **Fast local WebRTC handshake:** Skip STUN (`ice_servers=[]`) on `127.0.0.1`/`localhost` to avoid a 5 s `aiortc` STUN timeout; keep Google STUN for remote/ngrok clients.
- **On-demand laptop camera:** `VisionToolsRuntime` only opens the webcam while `/video_feed` has a viewer or a tool requests a frame, releasing it after 1.5 s idle.
- **FastAPI 0.165 + Pipecat OTel crash:** Pass `telemetry={"tracing": False, "metrics": False, "logs": False}` to `FastAPI(...)`.

## Repo Layout

- `scripts/robin_pipecat.py` — Pipecat 1.17.0 SmallWebRTC server, Parakeet STT, Qwen3.5 LLM + tools, live SSE `/events` token streaming, mobile-first Web UI
- `scripts/robin_pipecat_vision.py` — On-demand 24 FPS camera, 6 Hz smoothed YuNet/SFace Face ID, phone-camera ingestion, `enroll_face` & `scan_scene(question=...)` VLM tools
- `scripts/robin_tts_engine.py` — Low-latency Piper ONNX TTS engine (`alan` / `northern` / `cori`) with clarity EQ and peak norm
- `scripts/stream_core.py`, `scripts/robin_world.py`, `scripts/robin_machines.py` — Pure-Python streaming primitives, face smoother, pronunciation store, state machines
- `rkp_io/` — Self-contained `FaceDB` (`perception.py`), `SceneMemory` (`scene_memory.py`), and guards
- `tests/` & `scripts/verify_demo_invariants.py` — Unit and invariant verification suites
