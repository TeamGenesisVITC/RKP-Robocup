import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import wave
from zipfile import ZipFile

MODEL = "vosk-model-small-en-us-0.15"
MODEL_URL = f"https://alphacephei.com/vosk/models/{MODEL}.zip"
MODEL_SHA256 = "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498"
MODEL_CACHE = Path(__file__).resolve().with_name(".rkp-models")
REPLY = "Yes, I can hear you."
QUESTION = "can you hear me"
ROBOT_NAMES = ("r k p", "are kay pee", "a r r k p")
SIMILAR_NAMES = ("r k", "k p", "r p", "a k p", "r k b", "r k t", "r k v", "r k d", "okay")
SIMILAR_QUESTIONS = ("can you help me", "can you see me", "can you hear the music")


def phrases(names, questions):
    return {phrase for name in names for question in questions
            for phrase in (f"{name} {question}", f"{question} {name}")}


CALLS = phrases(ROBOT_NAMES, (QUESTION,))
# Give the decoder explicit alternatives so it can reject similar words,
# a partial name, or the question on its own.
GRAMMAR = sorted({"[unk]", QUESTION, *SIMILAR_QUESTIONS, *ROBOT_NAMES, *SIMILAR_NAMES}
                 | phrases(ROBOT_NAMES + SIMILAR_NAMES, (QUESTION,) + SIMILAR_QUESTIONS))


def reply_audio(rate):
    path = Path(__file__).resolve().with_name("voice_replies") / "hear-you.wav"
    with wave.open(str(path), "rb") as clip:
        source_rate = clip.getframerate()
        pcm = clip.readframes(clip.getnframes())
    if rate != source_rate:
        import numpy as np

        samples = np.frombuffer(pcm, dtype="<i2")
        source_positions = np.arange(round(len(samples) * rate / source_rate)) * source_rate / rate
        pcm = np.interp(source_positions, np.arange(len(samples)), samples).astype("<i2").tobytes()
    for start in range(0, len(pcm), 960):
        yield pcm[start:start + 960]


def model_path(cache=MODEL_CACHE):
    target = cache / MODEL
    if target.is_dir():
        return target

    import requests

    print("Downloading the offline RKP call model (about 40 MB)...", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as temporary:
        directory = Path(temporary)
        archive = directory / "model.zip"
        digest = hashlib.sha256()
        with requests.get(MODEL_URL, stream=True, timeout=(5, 15)) as response:
            response.raise_for_status()
            with archive.open("wb") as output:
                for chunk in response.iter_content(65536):
                    output.write(chunk)
                    digest.update(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError("Offline call model download failed its checksum.")
        with ZipFile(archive) as model_zip:
            model_zip.extractall(directory)
        try:
            (directory / MODEL).rename(target)
        except OSError:
            if not target.is_dir():
                raise
    return target


class CallDetector:
    def __init__(self, rate):
        from vosk import KaldiRecognizer, Model, SetLogLevel

        SetLogLevel(-1)
        self.model = Model(str(model_path()))
        self.recognizer = KaldiRecognizer(self.model, rate, json.dumps(GRAMMAR))

    def matches(self, pcm):
        self.recognizer.Reset()
        self.recognizer.AcceptWaveform(pcm)
        return json.loads(self.recognizer.FinalResult()).get("text", "") in CALLS
