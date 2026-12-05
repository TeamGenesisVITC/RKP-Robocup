import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import robin_world as rw  # noqa: E402

MODEL = rw.DEFAULT_SPEAKER_MODEL


def sapi_wav(text: str, path: str, voice_hint: str = "") -> np.ndarray:
    """Synthesize 16 kHz mono 16-bit WAV with Windows SAPI; return float32 audio."""
    sel = (f'foreach($v in $s.GetInstalledVoices()){{if($v.VoiceInfo.Name -like "*{voice_hint}*")'
           f'{{$s.SelectVoice($v.VoiceInfo.Name);break}}}}; ') if voice_hint else ""
    ps = ('Add-Type -AssemblyName System.Speech; '
          '$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; ' + sel +
          '$f=New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,'
          '[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,'
          '[System.Speech.AudioFormat.AudioChannel]::Mono); '
          f'$s.SetOutputToWaveFile("{path}",$f); $s.Speak("{text}"); $s.Dispose()')
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, timeout=60)
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


class TestSpeakerVoiceDB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="robin_world_")

    def test_missing_model_never_crashes(self):
        db = rw.SpeakerVoiceDB(os.path.join(self.tmp, "m.db"), model_path=os.path.join(self.tmp, "nope.onnx"))
        self.assertFalse(db.available)
        self.assertIsNone(db.extract(np.zeros(16000, np.float32)))
        self.assertFalse(db.enroll("x", np.zeros(16000, np.float32))["ok"])
        self.assertEqual(db.identify(np.zeros(16000, np.float32)), (None, 0.0))
        db.close()

    @unittest.skipUnless(os.path.isfile(MODEL) and sys.platform == "win32", "needs model + SAPI")
    def test_live_speakernet_enroll_identify(self):
        db = rw.SpeakerVoiceDB(os.path.join(self.tmp, "spk.db"))
        self.assertTrue(db.available, db.load_error)
        self.assertGreater(db.dim, 0)

        a1 = sapi_wav("Hello Robin, my name is David and I live in London.",
                      os.path.join(self.tmp, "d1.wav"), "David")
        a2 = sapi_wav("Could you please fetch my keys from the console table in the hall?",
                      os.path.join(self.tmp, "d2.wav"), "David")
        z1 = sapi_wav("Hello Robin, my name is Zira and I work in the office upstairs.",
                      os.path.join(self.tmp, "z1.wav"), "Zira")

        # too short / silence rejected
        self.assertIsNone(db.extract(np.zeros(16000, np.float32)))
        self.assertIsNone(db.extract(a1[:4000]))

        db.extract(a1)  # warm-up
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            e1 = db.extract(a1)
            times.append((time.perf_counter() - t0) * 1000)
        self.assertIsNotNone(e1)
        self.assertAlmostEqual(float(np.linalg.norm(e1)), 1.0, places=4)
        med = float(np.median(times))
        print(f"\n[SpeakerNet] dim={db.dim} audio={len(a1)/16000:.2f}s "
              f"extract median={med:.1f} ms min={min(times):.1f} ms max={max(times):.1f} ms")

        r = db.enroll("David", a1)
        self.assertEqual(r, {"ok": True, "name": "David", "samples": 1})
        self.assertEqual(db.enroll("David", a2)["samples"], 2)
        self.assertEqual(db.enroll("Zira", z1)["samples"], 1)
        self.assertEqual(db.list_speakers(), ["David", "Zira"])

        name, score = db.identify(a1)
        self.assertEqual(name, "David")
        self.assertGreater(score, 0.7)  # self-match cosine

        e2, ez = db.extract(a2), db.extract(z1)
        print(f"[SpeakerNet] cos(David1,David2)={float(e1 @ e2):.3f} "
              f"cos(David1,Zira1)={float(e1 @ ez):.3f} self={score:.3f}")

        # impossible threshold -> unknown but score still reported
        n2, s2 = db.identify(a1, threshold=1.01)
        self.assertIsNone(n2)
        self.assertGreater(s2, 0.7)

        # persistence across instances
        db.close()
        db2 = rw.SpeakerVoiceDB(os.path.join(self.tmp, "spk.db"))
        self.assertEqual(db2.list_speakers(), ["David", "Zira"])
        db2.clear()
        self.assertEqual(db2.list_speakers(), [])
        self.assertEqual(db2.identify(a1), (None, 0.0))
        db2.close()


class TestFaceTemporalSmoother(unittest.TestCase):
    def test_flicker_suppressed(self):
        s = rw.FaceTemporalSmoother(confirm_frames=2)
        self.assertEqual(s.update("t1", "alice", 0.8, None), (None, 0.0))   # 1st frame: not yet
        self.assertEqual(s.update("t1", "alice", 0.82, None), ("alice", 0.82))
        self.assertEqual(s.update("t1", "bob", 0.6, None), ("alice", 0.82))  # single-frame flicker
        self.assertEqual(s.update("t1", "alice", 0.85, None), ("alice", 0.85))
        self.assertEqual(s.update("t1", None, 0.1, None)[0], "alice")
        self.assertEqual(s.update("t1", None, 0.1, None), (None, 0.1))       # confirmed unknown
        self.assertEqual(s.update("t2", "bob", 0.7, None)[0], None)          # tracks independent

    def test_interrupted_candidate_resets(self):
        s = rw.FaceTemporalSmoother(confirm_frames=3)
        for n in ("a", "a", "a"):
            out = s.update("t", n, 0.9, None)
        self.assertEqual(out[0], "a")
        s.update("t", "b", 0.9, None)
        s.update("t", "b", 0.9, None)
        s.update("t", "a", 0.9, None)   # resets b candidate
        s.update("t", "b", 0.9, None)
        self.assertEqual(s.update("t", "b", 0.9, None)[0], "a")
        self.assertEqual(s.update("t", "b", 0.9, None)[0], "b")

    def test_averaged_embedding(self):
        s = rw.FaceTemporalSmoother(emb_window=3)
        self.assertIsNone(s.averaged_embedding("x"))
        rng = np.random.default_rng(0)
        base = rng.normal(size=128).astype(np.float32)
        base /= np.linalg.norm(base)
        noisy = []
        for i in range(5):
            e = base + 0.5 * rng.normal(size=128).astype(np.float32) / np.sqrt(128)
            noisy.append(e / np.linalg.norm(e))
            s.update("x", "a", 0.9, e * 7.0)  # unnormalised input ok
        avg = s.averaged_embedding("x")
        self.assertAlmostEqual(float(np.linalg.norm(avg)), 1.0, places=5)
        exp = np.mean(noisy[-3:], axis=0)
        np.testing.assert_allclose(avg, exp / np.linalg.norm(exp), atol=1e-5)
        self.assertGreater(float(avg @ base), float(np.mean([n @ base for n in noisy[-3:]])))
        s.clear()
        self.assertIsNone(s.averaged_embedding("x"))

    def test_thread_safe(self):
        s = rw.FaceTemporalSmoother()
        def run(k):
            for i in range(500):
                s.update(f"t{k % 3}", "a" if i % 2 else "b", 0.5, np.ones(8))
        ts = [threading.Thread(target=run, args=(k,)) for k in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertIsNotNone(s.averaged_embedding("t0"))


class TestWorldModel(unittest.TestCase):
    def setUp(self):
        self.w = rw.WorldModel()

    def test_rooms(self):
        self.assertEqual(set(self.w.rooms()), {"living_room", "kitchen", "office", "entryway"})

    def test_where_is(self):
        self.assertEqual(self.w.where_is("keys"), "console table in the entryway")
        self.assertEqual(self.w.where_is("my Keys?"), "console table in the entryway")
        self.assertEqual(self.w.where_is("the laptop"), "desk in the office")
        self.assertEqual(self.w.where_is("mugs"), "cupboard in the kitchen")
        self.assertEqual(self.w.where_is("fruit bowl"), "dining table in the kitchen")
        self.assertIsNone(self.w.where_is("spaceship"))
        self.assertIsNone(self.w.where_is(""))

    def test_summary(self):
        t = self.w.summary_text()
        self.assertNotIn("\n", t)
        self.assertLess(len(t), 900)
        for r in ("living_room", "kitchen", "office", "entryway", "keys@console table"):
            self.assertIn(r, t)


class TestEpisodicMemory(unittest.TestCase):
    def test_record_recent_clear(self):
        p = os.path.join(tempfile.mkdtemp(), "ep.db")
        m = rw.EpisodicMemory(p)
        m.record("alice", "where are my keys", "On the console table.", "where_is")
        m.record("bob", "hi", "Alright?")
        m.record("alice", "thanks", "No worries.")
        r = m.recent()
        self.assertEqual([e["heard"] for e in r], ["where are my keys", "hi", "thanks"])
        self.assertEqual(r[0]["tool"], "where_is")
        self.assertEqual(r[1]["tool"], "none")
        self.assertEqual(len(m.recent(limit=2)), 2)
        self.assertEqual(m.recent(limit=2)[-1]["heard"], "thanks")
        self.assertEqual([e["say"] for e in m.recent(speaker="bob")], ["Alright?"])
        threads = [threading.Thread(target=lambda: [m.record(None, "x", "y") for _ in range(50)])
                   for _ in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(len(m.recent(limit=1000)), 203)
        m.close()
        m2 = rw.EpisodicMemory(p)
        self.assertEqual(len(m2.recent(limit=1000)), 203)
        m2.clear()
        self.assertEqual(m2.recent(), [])
        m2.close()


class TestEndpointer(unittest.TestCase):
    def test_rules(self):
        f = rw.recommended_hold_ms
        self.assertEqual(f(""), 800)
        self.assertEqual(f("   "), 800)
        self.assertEqual(f("um"), 800)
        self.assertEqual(f("uh", base_ms=900), 1100)
        self.assertEqual(f("can you get me the"), 900)
        self.assertEqual(f("I went to the shop and"), 900)
        self.assertEqual(f("pick up the cup,"), 900)
        self.assertEqual(f("my keys are on the", base_ms=1000), 1200)
        self.assertEqual(f("where are my keys?"), 420)
        self.assertEqual(f("stop."), 420)
        self.assertEqual(f("turn the lights off"), 420)
        self.assertEqual(f("stop!", base_ms=200), 320)
        self.assertEqual(f("put it on the table because"), 900)


if __name__ == "__main__":
    unittest.main()
