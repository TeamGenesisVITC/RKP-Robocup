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
from rkp_call import CallDetector, REPLY as CALL_REPLY, reply_audio

DATABASE = Path(__file__).with_name("genesis.sqlite3")
RATE = 16000
FRAME = 320  # WebRTC uses 20 ms of mono PCM at 16 kHz.
SPEAKER_MOTION_GRACE = 0.25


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
        response = self.connections.session.post("https://api.sarvam.ai" + path,
                                                 headers=self.headers, timeout=(8, 45), **kwargs)
        if response.status_code == 403:
            response.close()
            raise PermissionError(f"Sarvam returned 403 for {path}. Check the API key and its access. "
                                  "SARVAM_API_KEY takes precedence over the launch prompt.")
        return response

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

    def interrupt(self, expected_turn=None):
        with self.condition:
            if expected_turn is not None and expected_turn != self.generation:
                return None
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
    try:
        call_detector = CallDetector(RATE)
    except Exception as exc:
        print("Offline voice call unavailable:", exc, flush=True)
        call_detector = None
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
    calls = Queue()

    def check_calls():
        while True:
            expected_turn, pcm, ended, approved_turn = calls.get()
            if not player.current(expected_turn):
                continue
            try:
                matched = call_detector.matches(pcm)
            except Exception as exc:
                print("Offline voice call check failed:", exc, flush=True)
                matched = False
            if not matched:
                if approved_turn is not None and player.current(expected_turn):
                    turns.put(approved_turn)
                continue
            turn = player.interrupt(expected_turn)
            if turn is not None:
                print(f"RKP: {CALL_REPLY}", flush=True)
                replies.put((turn, CALL_REPLY, None, None, ended, time.monotonic(),
                             "offline voice call"))

    def process():
        dialogue = Dialogue(api, Notebook(DATABASE)) if api is not None else None
        while True:
            turn, pcm, ended, submitted, speaker_track = turns.get()
            started = time.monotonic()
            sent_for_speech = False
            try:
                if api is None:
                    print("Speech accepted. General replies are unavailable in offline mode.", flush=True)
                    continue
                scene = room.scene(ended, pcm, speaker_track)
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
                audio = (reply_audio(output_rate) if language is None
                         else api.speak(reply, language, delivery, sample_rate=output_rate))
                with closing(audio) as chunks:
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
    if call_detector is not None:
        Thread(target=check_calls, daemon=True).start()
    vad = webrtcvad.Vad(2)
    call_vad = webrtcvad.Vad(1)
    next_guest_check = 0.0
    preroll = deque(maxlen=15)
    call_preroll = deque(maxlen=30)
    call_onset = deque(maxlen=5)
    quiet_frame = bytes(2 * FRAME)
    frames = None
    silence = 0
    speaker_track = None
    last_speaker_motion = 0.0
    call_frames = None
    call_silence = 0
    # Leave time for a pause between the name and the question.
    call_pause_frames = max(60, (args.pause_ms + 19) // 20)
    max_call_frames = 350  # Seven seconds of 20 ms frames.
    mode = "Use headphones." if args.no_aec else "Echo cancellation enabled."
    print(f"RKP | Team Genesis. Speak toward the robot. {mode} Press Ctrl+C to exit.",
          flush=True)
    if call_detector is not None:
        print('Voice call ready, even off camera. Say "R K P, can you hear me?"', flush=True)
    try:
        with closing(microphone_frames(args, player)) as mic:
            for frame, discontinuity in mic:
                if discontinuity:
                    print("Audio stream dropped a frame.", flush=True)
                    call_frames = None
                    call_preroll.clear()
                    call_onset.clear()
                    if frames is None:
                        preroll.clear()
                voiced = vad.is_speech(frame, RATE)
                call_voiced = call_detector is not None and call_vad.is_speech(frame, RATE)
                if (voiced or call_voiced) and not args.no_aec:
                    # AEC adds low-level comfort noise that can trip the voice detector.
                    samples = np.frombuffer(frame, dtype="<i2")
                    power = np.mean(np.square(samples, dtype=np.float32))
                    voiced = voiced and power >= 64**2
                    call_voiced = call_voiced and power >= 48**2
                now = time.monotonic()
                facing, moving = room.addressing(now)
                speaker = next(iter(moving)) if len(moving) == 1 else None
                if speaker not in facing:
                    speaker = None
                if frames is None:
                    preroll.append((frame, voiced, facing, moving))
                    if now >= next_guest_check:
                        next_guest_check = now + 0.25
                        idle_turn = player.idle_turn()
                        greeting = room.newcomer_greeting(now, api is not None and idle_turn is not None
                                                          and not any(row[1] for row in preroll))
                        if greeting:
                            print("RKP:", greeting, flush=True)
                            replies.put((idle_turn, greeting, "en-IN", "warm", now, now, "new guest"))
                    if voiced and speaker is not None:
                        recent = []
                        for sample, was_voiced, was_facing, was_moving in reversed(preroll):
                            if speaker not in was_facing or (was_moving and was_moving != moving):
                                break
                            recent.append((sample, was_voiced))
                        if sum(was_voiced for _, was_voiced in recent[:5]) >= 4:
                            turn = player.interrupt()
                            frames = [sample for sample, _ in reversed(recent)]
                            speaker_track = speaker
                            last_speaker_motion = now
                            silence = 0
                            if call_detector is not None:
                                if call_frames is None:
                                    call_frames = list(call_preroll)
                                    call_silence = 0
                                call_frames.append(frame)
                                call_silence = 0 if call_voiced else call_silence + 1
                            call_preroll.clear()
                            call_onset.clear()
                            print("Listening to you...", flush=True)
                            continue
                    if call_detector is None:
                        continue
                    call_preroll.append(frame)
                    call_onset.append(call_voiced)
                    if call_frames is None:
                        if call_voiced and sum(call_onset) >= 2:
                            call_frames = list(call_preroll)
                            call_turn = player.generation
                            call_silence = 0
                        continue
                    if len(call_frames) <= max_call_frames + call_pause_frames:
                        call_frames.append(frame)
                    call_silence = 0 if call_voiced else call_silence + 1
                    if call_silence >= call_pause_frames:
                        if len(call_frames) - call_silence <= max_call_frames:
                            pcm = b"".join(call_frames[:len(call_frames) - call_silence + 15])
                            # Bound background candidates without dropping approved turns.
                            if calls.qsize() < 2:
                                calls.put((call_turn, pcm, now - call_silence * 0.02, None))
                        call_frames = None
                        preroll.clear()
                        call_preroll.clear()
                        call_onset.clear()
                    continue
                if not player.current(turn):
                    frames = None
                    call_frames = None
                    preroll.clear()
                    continue
                if call_frames is not None:
                    if len(call_frames) <= max_call_frames + call_pause_frames:
                        call_frames.append(frame)
                    call_silence = 0 if call_voiced else call_silence + 1
                if speaker == speaker_track:
                    last_speaker_motion = now
                same_speaker = (speaker == speaker_track or (
                    not moving and speaker_track in facing
                    and now - last_speaker_motion <= SPEAKER_MOTION_GRACE
                ))
                frames.append(frame if same_speaker else quiet_frame)
                silence = 0 if voiced and same_speaker else silence + 1
                if silence * 20 >= args.pause_ms or len(frames) >= 1200:
                    if silence:
                        frames = frames[:len(frames) - silence + min(5, silence)]
                    submitted = time.monotonic()
                    ended = submitted - silence * 0.02
                    approved_turn = (turn, b"".join(frames), ended, submitted, speaker_track)
                    if call_frames is not None and len(call_frames) - call_silence <= max_call_frames:
                        pcm = b"".join(call_frames[:len(call_frames) - call_silence + 15])
                        calls.put((turn, pcm, ended, approved_turn))
                    else:
                        turns.put(approved_turn)
                    frames = None
                    call_frames = None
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
    p.add_argument("--offline", action="store_true", help="test the camera and call phrase without Sarvam")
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
    if args.offline and args.text:
        p.error("--offline is for voice mode")
    api = None if args.offline else Sarvam(args.voice)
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
