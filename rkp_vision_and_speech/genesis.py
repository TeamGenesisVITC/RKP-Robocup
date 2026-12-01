"""Hands-free laptop demo. Run python genesis.py --help for modes."""
import argparse
from contextlib import closing
from collections import deque
import getpass
import io
import json
import os
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Condition, Thread, local
import time
import wave

from dialogue import Dialogue, Notebook

DATABASE = Path(__file__).with_name("genesis.sqlite3")
RATE = 16000
FRAME = 320  # WebRTC uses 20 ms of mono PCM at 16 kHz.


OUTPUT_RATE = 24000
DELIVERIES = {
    # pace, pitch shift, expressiveness
    "warm": (0.98, 0.02, 0.72),
    "upbeat": (1.05, 0.07, 0.80),
    "calm": (0.93, -0.03, 0.62),
    "focused": (1.00, 0.00, 0.60),
}
FLASH_VOICES = ("sunny_enhi_customer", "ishita_enhi_customer", "dev_en_conversational",
                "roopa_hi_companion", "ritu_hi_customer_warm", "gokul_ta_narration")


class Sarvam:
    def __init__(self, speaker=FLASH_VOICES[0]):
        self.connections = local()
        self.speaker = speaker
        key = os.getenv("SARVAM_API_KEY") or getpass.getpass("Sarvam API key (hidden): ").strip()
        if not key:
            raise SystemExit("An API key is required.")
        self.headers = {"api-subscription-key": key}

    def request(self, path, **kwargs):
        import requests
        if not hasattr(self.connections, "session"):
            self.connections.session = requests.Session()
        return self.connections.session.post("https://api.sarvam.ai" + path,
                                             headers=self.headers, timeout=(8, 45), **kwargs)

    def __call__(self, path, **kwargs):
        with self.request(path, **kwargs) as response:
            response.raise_for_status()
            return response.json()

    def hear(self, pcm):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setparams((1, 2, RATE, 0, "NONE", ""))
            w.writeframes(pcm)
        result = self("/speech-to-text", data={"model": "saaras:v4", "mode": "codemix"},
                      files={"file": ("turn.wav", buf.getvalue(), "audio/wav")})
        return result["transcript"].strip(), result.get("language_code", "")

    def speak(self, text, language, delivery, sample_rate=OUTPUT_RATE):
        pace, pitch, temperature = DELIVERIES[delivery]
        payload = {"model": "bulbul:v4-flash" if self.speaker in FLASH_VOICES else "bulbul:v3",
                   "speaker": self.speaker, "language_code": language, "text": text,
                   "pace": pace, "pitch": pitch, "temperature": temperature,
                   "speech_sample_rate": sample_rate, "output_audio_codec": "linear16"}
        with self.request("/text-to-speech/stream", stream=True, json=payload) as response:
            response.raise_for_status()
            if "json" in response.headers.get("Content-Type", "").lower():
                raise ValueError("Expected an audio stream, received JSON")
            yield from response.iter_content(chunk_size=960)


class Playback:
    """The audio callback consumes PCM; a new turn discards queued audio immediately."""
    def __init__(self, sample_rate=OUTPUT_RATE):
        self.condition = Condition()
        self.generation = 0
        self.finished_turn = 0
        self.buffer = bytearray()
        self.capacity = sample_rate * 2 // 4  # At most 250 ms of audio held locally.

    def interrupt(self):
        with self.condition:
            self.generation += 1
            self.buffer.clear()
            self.condition.notify_all()
            return self.generation


    def finished(self, turn):
        with self.condition:
            if turn == self.generation:
                self.finished_turn = turn

    def idle_turn(self):
        with self.condition:
            if self.finished_turn == self.generation and not self.buffer:
                return self.generation
            return None

    def current(self, turn):
        with self.condition:
            return turn == self.generation

    def render(self, outdata, frames, timing, status):
        with self.condition:
            count = min(len(outdata), len(self.buffer)) & ~1
            outdata[:count] = bytes(self.buffer[:count])
            outdata[count:] = bytes(len(outdata) - count)
            del self.buffer[:count]
            self.condition.notify_all()

    def enqueue(self, turn, chunk):
        with self.condition:
            self.condition.wait_for(lambda: turn != self.generation
                                    or len(self.buffer) + len(chunk) <= self.capacity)
            if turn != self.generation:
                return False
            self.buffer.extend(chunk)
            return True


def microphone_frames(args, player):
    import sounddevice as sd

    if args.no_aec:
        with (sd.RawInputStream(samplerate=RATE, blocksize=FRAME, channels=1,
                                dtype="int16", device=args.input) as mic,
              sd.RawOutputStream(samplerate=OUTPUT_RATE, blocksize=480, channels=1,
                                 dtype="int16", device=args.output, callback=player.render)):
            while True:
                data, overflow = mic.read(FRAME)
                yield bytes(data), overflow

    import numpy as np
    from pywebrtc_audio import EchoCanceller

    canceller = EchoCanceller(sample_rate=RATE)
    captured = Queue(maxsize=8)
    dropped = False

    def duplex(indata, outdata, frames, timing, status):
        nonlocal dropped
        player.render(outdata, frames, timing, status)
        delay = timing.outputBufferDacTime - timing.inputBufferAdcTime
        discontinuity = dropped or status.input_overflow or status.input_underflow
        discontinuity = discontinuity or status.output_overflow or status.output_underflow
        try:
            captured.put_nowait((bytes(indata), bytes(outdata), delay, discontinuity))
            dropped = False
        except Full:
            dropped = True

    try:
        with sd.RawStream(samplerate=RATE, blocksize=FRAME, channels=1, dtype="int16",
                          device=(args.input, args.output), latency="low", callback=duplex) as stream:
            fallback_delay = sum(stream.latency)
            while stream.active:
                try:
                    mic, speaker, delay, discontinuity = captured.get(timeout=0.5)
                except Empty:
                    continue
                if discontinuity:
                    canceller.reset()
                # Some host APIs don't provide usable ADC/DAC timestamps.
                if not 0 < delay <= 0.5:
                    delay = fallback_delay
                canceller.stream_delay_ms = round(delay * 1000) if 0 < delay <= 0.5 else 0
                clean = canceller.process(np.frombuffer(mic, dtype="<i2"),
                                          np.frombuffer(speaker, dtype="<i2"))
                yield clean.tobytes(), discontinuity
    except sd.PortAudioError as exc:
        raise SystemExit(f"Could not open the microphone and speaker together at 16 kHz: {exc}\n"
                         "Use --devices to select a pair under the same audio host API, "
                         "or use --no-aec with headphones.") from exc
    raise SystemExit("The microphone and speaker stream stopped.")


def listen(args, api):
    import numpy as np
    import webrtcvad
    tone_model = None
    if args.tone:
        from transformers import pipeline
        print("Loading optional English acoustic model...")
        tone_model = pipeline("audio-classification", model="superb/wav2vec2-base-superb-er", device=-1)
    from rkp_room import Room
    room = Room()
    output_rate = OUTPUT_RATE if args.no_aec else RATE
    player = Playback(output_rate)
    turns, replies = Queue(), Queue()

    def process():
        dialogue = Dialogue(api, Notebook(DATABASE))
        while True:
            turn, pcm, ended, submitted = turns.get()
            started = time.monotonic()
            sent_for_speech = False
            try:
                scene = room.scene(ended, pcm)
                words, lang = api.hear(pcm)
                recognized = time.monotonic()
                if not words:
                    continue
                print(f"\nYou: {words}", flush=True)
                cue = None
                if tone_model is not None and lang in {"en-IN", "en-US", "en-GB", "en"}:
                    samples = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0
                    try:
                        guess = tone_model(samples[:RATE * 8], top_k=1)[0]
                        if guess["score"] >= 0.8:
                            cue = {"neu": "neutral", "hap": "happy", "ang": "angry",
                                   "sad": "sad"}.get(guess["label"])
                        print("Experimental acoustic cue:", cue or "uncertain")
                    except Exception as exc:
                        print("Acoustic cue unavailable:", exc)
                planned = time.monotonic()
                social = room.enrollment(words, scene)
                if social:
                    reply, language, delivery = social, "en-IN", "warm"
                else:
                    reply, language, delivery = dialogue.turn(words, cue, detected_language=lang, scene=scene)
                print("Camera:", scene["visible"], "| likely speaker:", scene["speaker"] or "unconfirmed", flush=True)
                finished = time.monotonic()
                stages = (f"pause {submitted-ended:.2f}s | input queue {started-submitted:.2f}s | "
                          f"STT {recognized-started:.2f}s | tone {planned-recognized:.2f}s | "
                          f"chat {finished-planned:.2f}s")
                print(f"RKP: {reply}", flush=True)
                if player.current(turn):
                    sent_for_speech = True
                    replies.put((turn, reply, language, delivery, ended, finished, stages))
            except Exception as exc:
                print("Turn failed:", exc, flush=True)
            finally:
                if not sent_for_speech:
                    player.finished(turn)

    def synthesize():
        while True:
            turn, reply, language, delivery, ended, finished, stages = replies.get()
            if not player.current(turn):
                continue
            try:
                first = True
                with closing(api.speak(reply, language, delivery, sample_rate=output_rate)) as chunks:
                    for chunk in chunks:
                        if not chunk:
                            continue
                        if not player.enqueue(turn, chunk):
                            break
                        if first:
                            now = time.monotonic()
                            print(f"First audio queued {now-ended:.2f}s | {stages} | "
                                  f"TTS + output queue {now-finished:.2f}s | {delivery}", flush=True)
                            first = False
            except Exception as exc:
                if player.current(turn):
                    print("Speech playback failed:", exc, flush=True)
            finally:
                player.finished(turn)

    Thread(target=process, daemon=True).start()
    # An interrupted HTTP request may still be waiting for its first bytes.
    for _ in range(2):
        Thread(target=synthesize, daemon=True).start()
    vad = webrtcvad.Vad(2)
    next_guest_check = 0.0
    preroll = deque(maxlen=15)
    onset = deque(maxlen=5)
    frames = None
    silence = 0
    mode = "Use headphones." if args.no_aec else "Echo cancellation enabled."
    print(f"RKP | Team Genesis. Listening. {mode} Press Ctrl+C to exit.", flush=True)
    try:
        with closing(microphone_frames(args, player)) as mic:
            for frame, discontinuity in mic:
                if discontinuity:
                    print("Audio stream dropped a frame.", flush=True)
                    if frames is None:
                        preroll.clear()
                        onset.clear()
                voiced = vad.is_speech(frame, RATE)
                if voiced and not args.no_aec:
                    # AEC adds low-level comfort noise that can trip the voice detector.
                    samples = np.frombuffer(frame, dtype="<i2")
                    voiced = np.mean(np.square(samples, dtype=np.float32)) >= 64**2
                if frames is None:
                    preroll.append(frame)
                    onset.append(voiced)
                    now = time.monotonic()
                    if now >= next_guest_check:
                        next_guest_check = now + 0.25
                        idle_turn = player.idle_turn()
                        greeting = room.newcomer_greeting(now, idle_turn is not None and not any(onset))
                        if greeting:
                            print("RKP:", greeting, flush=True)
                            replies.put((idle_turn, greeting, "en-IN", "warm", now, now, "new guest"))
                    if sum(onset) >= 4:
                        turn = player.interrupt()
                        frames = list(preroll)
                        silence = 0
                        print("Listening to you...", flush=True)
                    continue
                frames.append(frame)
                silence = 0 if voiced else silence + 1
                if silence * 20 >= args.pause_ms or len(frames) >= 1200:
                    if silence:
                        frames = frames[:len(frames) - silence + min(5, silence)]
                    submitted = time.monotonic()
                    turns.put((turn, b"".join(frames), submitted - silence * 0.02, submitted))
                    frames = None
                    onset.clear()
                    preroll.clear()
    finally:
        player.interrupt()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", action="store_true", help="type turns, bypass speech I/O")
    p.add_argument("--show", action="store_true", help="display saved notebook, then exit")
    p.add_argument("--devices", action="store_true", help="display audio device IDs")
    p.add_argument("--input", type=int, help="PortAudio microphone device ID")
    p.add_argument("--output", type=int, help="PortAudio speaker device ID")
    p.add_argument("--no-aec", action="store_true", help="disable echo cancellation (use headphones)")
    p.add_argument("--pause-ms", type=int, default=900, help="silence to end a turn (200-2500)")
    p.add_argument("--tone", action="store_true", help="use optional acoustic classifier on English turns")
    speakers = ("shubh aditya rahul rohan amit dev ratan varun manan sumit kabir aayan ashutosh "
                "advait anand tarun sunny mani gokul vijay mohit rehan soham ritu priya neha pooja "
                "simran kavya ishita shreya roopa tanya shruti suhani kavitha rupali").split()
    p.add_argument("--voice", choices=[*speakers, *FLASH_VOICES], type=str.lower, default=FLASH_VOICES[0],
                   help="Sarvam speaker for this session (default: sunny_enhi_customer)")
    args = p.parse_args()
    if args.show:
        print(json.dumps(Notebook(DATABASE).current(), indent=2, ensure_ascii=False))
        return
    if args.devices:
        import sounddevice as sd
        print(sd.query_devices())
        return
    if not 200 <= args.pause_ms <= 2500:
        p.error("--pause-ms must be between 200 and 2500")
    api = Sarvam(args.voice)
    if args.text:
        chat = Dialogue(api, Notebook(DATABASE))
        while True:
            words = input("You: ").strip()
            if words:
                print("RKP:", chat.turn(words)[0])
    else:
        listen(args, api)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nSession ended.")
