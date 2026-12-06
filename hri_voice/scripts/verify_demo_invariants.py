"""Invariant verifier & fuzzer for the streaming HRI runtime primitives in stream_core.

Run: python C:\\robin\\scripts\\verify_demo_invariants.py
"""
from __future__ import annotations

import io
import os
import random
import re
import struct
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream_core as SC  # noqa: E402
from local_stt_server import wav_bytes_to_f32_16k  # noqa: E402

PHRASE = "Abdur Raheem"
PHRASE_RE = re.compile(r"\babdur\s+raheem\b", re.IGNORECASE)


def _chunk(text: str, pieces: list[str], **kw) -> list[str]:
    ck = SC.SentenceChunker(**kw)
    out: list[str] = []
    for p in pieces:
        out.extend(ck.feed(p))
    out.extend(ck.flush())
    return out


def _tokens(text: str) -> list[str]:
    """LLM-like tokens: each word with its leading space."""
    return re.findall(r"\s*\S+", text)


def _ends_with_abbreviation(chunk: str) -> bool:
    last = chunk.split()[-1].lower()
    return last.endswith(".") and last[:-1].lstrip("\"'([") in SC.SentenceChunker.ABBREVIATIONS


def verify_d1_removed_symbols() -> tuple[bool, int, list]:
    """D1: the reflex router, JSON extractor and ClauseChunker are gone; the new API is present."""
    removed = ["fast_reflex_route", "_GREET_RE", "_ENROLL_RE", "_PRON_RE", "ReflexResult",
               "IncrementalJsonFieldExtractor", "ClauseChunker"]
    present = ["SentenceChunker", "PronunciationStore", "parse_wake", "decode_spelled_name", "check_safety_reflex",
               "is_filler_only"]
    cexs = [{"why": "still_present", "name": n} for n in removed if hasattr(SC, n)]
    cexs += [{"why": "missing", "name": n} for n in present if not hasattr(SC, n)]
    return len(cexs) == 0, len(removed) + len(present), cexs


def verify_d2_sentence_chunker_cases() -> tuple[bool, int, list]:
    """D2: SentenceChunker named counterexamples (abbreviations, decimals, protected spans, word cap)."""
    cexs = []
    n = 0

    def expect(name, got, exp):
        nonlocal n
        n += 1
        if got != exp:
            cexs.append({"case": name, "got": got, "exp": exp})

    # Abbreviation: never split after "Dr."
    s = "I am Dr. Smith, pleased to meet you."
    for label, pieces in (("tokens", _tokens(s)), ("chars", list(s)), ("whole", [s])):
        expect(f"dr_{label}", _chunk(s, pieces), ["I am Dr. Smith,", "pleased to meet you."])

    for abbr in ["Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "St.", "Jr.", "Sr.", "vs.", "e.g.", "i.e."]:
        s = f"We talked about {abbr} Jones today. Then we left."
        expect(f"abbr_{abbr}", _chunk(s, list(s)), [f"We talked about {abbr} Jones today.", "Then we left."])
        # ...and the word cap must not cut after it either
        s2 = f"one two {abbr} four five six"
        got = _chunk(s2, _tokens(s2), max_words=3)
        n += 1
        if any(_ends_with_abbreviation(c) for c in got):
            cexs.append({"case": f"cap_abbr_{abbr}", "got": got})

    # Decimals, including a token boundary right after the dot
    s = "It weighs 3.5 kg. Quite heavy."
    expect("decimal_chars", _chunk(s, list(s)), ["It weighs 3.5 kg.", "Quite heavy."])
    expect("decimal_split_token", _chunk(s, ["It weighs 3.", "5 kg. Quite", " heavy."]), ["It weighs 3.5 kg.", "Quite heavy."])

    # Sentence end splits regardless of min_chars; clause punctuation waits for min_chars
    expect("short_sentence", _chunk("", ["Hi. ", "How are you today?"]), ["Hi.", "How are you today?"])
    expect("clause_min_chars", _chunk("", ["Right then, let us have a look, shall we?"]),
           ["Right then, let us have a look,", "shall we?"])
    expect("closing_quote", _chunk("", ['He said "stop." Then he left.']), ['He said "stop."', "Then he left."])

    # Protected phrase, fed token-by-token: stays in one chunk so PronunciationStore.apply matches
    s = "Lovely to meet Abdur Raheem, welcome in."
    ps = SC.PronunciationStore(":memory:")
    ps.set(PHRASE, "Ub-door Rah-heem")
    for label, pieces in (("tokens", _tokens(s)), ("chars", list(s))):
        got = _chunk(s, pieces, protected_phrases=ps.all().keys())
        expect(f"protected_{label}", got, ["Lovely to meet Abdur Raheem,", "welcome in."])
        expect(f"protected_{label}_spoken", " ".join(ps.apply(c) for c in got),
               "Lovely to meet Ub-door Rah-heem, welcome in.")

    # Word cap landing exactly between "Abdur" and "Raheem": must move, with and without protection off
    s = "Lovely to meet Abdur Raheem welcome in"
    expect("cap_protected", _chunk(s, _tokens(s), max_words=4, protected_phrases=[PHRASE]),
           ["Lovely to meet", "Abdur Raheem welcome in"])
    expect("cap_unprotected_baseline", _chunk(s, _tokens(s), max_words=4), ["Lovely to meet Abdur", "Raheem welcome in"])
    expect("cap_protected_cap1", _chunk("", _tokens("abdur  raheem is here"), max_words=1, protected_phrases=[PHRASE]),
           ["abdur  raheem", "is", "here"])
    # A phrase that only looks like it is starting must not stall or be glued
    expect("protected_diverges", _chunk("", _tokens("we met Abdur Rahman today ok"), max_words=3, protected_phrases=[PHRASE]),
           ["we met Abdur", "Rahman today ok"])

    # Run-on with no punctuation: default cap of 18 words, nothing earlier
    words = [f"w{i}" for i in range(40)]
    got = _chunk("", _tokens(" ".join(words)))
    expect("runon_default_cap", [len(c.split()) for c in got], [18, 18, 4])
    # A punctuated reply under the cap is split at punctuation only
    s = "Right, I can see a cup and a bottle on the table in front of you."
    got = _chunk(s, _tokens(s))
    expect("no_early_cap", got, [s])
    return len(cexs) == 0, n, cexs


def verify_d3_sentence_chunker_fuzz(n_trials: int = 4000) -> tuple[bool, int, list]:
    """D3: SentenceChunker fuzz - lossless, non-empty, abbreviation-safe, protected-span-safe, chunking-invariant."""
    rng = random.Random(101)
    pool = ["Hello", "Abdur", "Raheem,", "Raheem", "Raheem.", "I", "see", "a", "cup,", "bottle.", "Right", "then!",
            "What", "next?", "tea", "3.5", "kg", "Dr.", "Mr.", "Prof.", "e.g.", "vs.", "Smith;", "so:"]
    ps = SC.PronunciationStore(":memory:")
    ps.set(PHRASE, "Ub-door Rah-heem")
    cexs = []
    for i in range(n_trials):
        sent = " ".join(rng.choice(pool) for _ in range(rng.randint(1, 30)))
        kw = dict(min_chars=rng.choice([1, 8, 14, 30]), max_words=rng.choice([1, 2, 3, 5, 18]),
                  protected_phrases=[PHRASE])
        pieces = []
        pos = 0
        while pos < len(sent):
            step = rng.randint(1, 4)
            pieces.append(sent[pos:pos + step])
            pos += step
        emitted = _chunk(sent, pieces, **kw)
        why = None
        if any(not c.strip() for c in emitted):
            why = "empty_chunk"
        elif " ".join(emitted).split() != sent.split():
            why = "lossy"
        elif any(_ends_with_abbreviation(c) for c in emitted[:-1]):
            why = "split_after_abbreviation"
        elif sum(len(PHRASE_RE.findall(c)) for c in emitted) != len(PHRASE_RE.findall(sent)):
            why = "protected_phrase_split"
        elif " ".join(ps.apply(c) for c in emitted) != ps.apply(sent):
            why = "pronunciation_mismatch"
        elif emitted != _chunk(sent, [sent], **kw):
            why = "depends_on_token_boundaries"
        if why:
            cexs.append({"trial": i, "why": why, "sent": sent, "kw": {k: v for k, v in kw.items() if k != "protected_phrases"}, "emitted": emitted})
            if len(cexs) >= 3:
                break
    # Punctuation-free run-ons without protection are strictly bounded by max_words
    for i in range(500):
        mw = rng.choice([1, 3, 7, 18])
        sent = " ".join(rng.choice(["tea", "cup", "see", "kg", "Hello"]) for _ in range(rng.randint(1, 60)))
        emitted = _chunk(sent, list(sent), max_words=mw)
        if any(len(c.split()) > mw for c in emitted) or " ".join(emitted) != sent:
            cexs.append({"trial": i, "why": "runon_unbounded", "max_words": mw, "emitted": emitted})
            break
    return len(cexs) == 0, n_trials + 500, cexs


def verify_d4_pronunciation_store(n_trials: int = 2000) -> tuple[bool, int, list]:
    """D4: PronunciationStore is cycle-free (single-pass), word-boundary safe, and longest-match-first."""
    cexs = []
    ps = SC.PronunciationStore(":memory:")
    # Cyclic mapping: A -> B, B -> A must NOT loop or chain
    ps.set("Alpha", "Beta")
    ps.set("Beta", "Alpha")
    out = ps.apply("Alpha meets Beta")
    if out != "Beta meets Alpha":
        cexs.append({"why": "cycle_or_chain", "got": out})
    # Chain: A -> B, B -> C must not turn A into C
    ps.clear()
    ps.set("Alpha", "Beta")
    ps.set("Beta", "Gamma")
    if ps.apply("Alpha Beta") != "Beta Gamma":
        cexs.append({"why": "chained", "got": ps.apply("Alpha Beta")})

    # Word boundary safety: "Sam" must NOT corrupt "Sample"
    ps.clear()
    ps.set("Sam", "Sahm")
    if ps.apply("Sam saw a Sample") != "Sahm saw a Sample":
        cexs.append({"why": "substring_corrupt", "got": ps.apply("Sam saw a Sample")})

    # Longest-match-first: "Abdur Raheem" beats "Abdur"
    ps.clear()
    ps.set("Abdur", "Ub-door")
    ps.set("Abdur Raheem", "Ub-door Rah-heem")
    if ps.apply("Hello Abdur Raheem and Abdur.") != "Hello Ub-door Rah-heem and Ub-door.":
        cexs.append({"why": "longest_match_fail", "got": ps.apply("Hello Abdur Raheem and Abdur.")})
    if ps.apply("hello abdur raheem") != "hello Ub-door Rah-heem":
        cexs.append({"why": "case_insensitive_fail", "got": ps.apply("hello abdur raheem")})

    rng = random.Random(7)
    for i in range(n_trials):
        ps.clear()
        ps.set("Xyz", "Zyx")
        txt = " ".join(rng.choice(["Xyz", "Xyzzy", "hello", "XYZ", "myXyz"]) for _ in range(6))
        r = ps.apply(txt)
        if "Zyxzy" in r or "myZyx" in r:
            cexs.append({"trial": i, "txt": txt, "got": r})
            break
    return len(cexs) == 0, n_trials + 5, cexs


def verify_d5_wake_word() -> tuple[bool, int, list]:
    """D5: parse_wake matches hey/ok robin|rkp, strips cleanly, rejects non-wake speech and mishearings."""
    positives = [
        ("Hey RKP", ""),
        ("Hey RKP, what do you see?", "what do you see?"),
        ("hey r k p enrol my face", "enrol my face"),
        ("OK R.K.P. hello", "hello"),
        ("ok rkp scan the room", "scan the room"),
        ("Hey Robin", ""),
        ("Okay Robin, scan the room", "scan the room"),
        ("  hey, robin! what's my drink?", "what's my drink?"),
    ]
    negatives = [
        "The weather is nice today.",
        "Can you enrol me?",
        "Hello there",
        "I like green tea",
        "Robin Hood is a movie",
        "RKP is our robot name",
        "Hey Robinson, over here",
        "I said hey Robin yesterday",
        "Hey our kp, what's my drink?",   # tiny.en mishearings are no longer enumerated
        "hey r cape",
        "ok ark p",
        "hey are k p",
        "",
    ]
    cexs = []
    for txt, exp_rem in positives:
        w, rem = SC.parse_wake(txt)
        if not w or rem != exp_rem:
            cexs.append({"kind": "fn", "txt": txt, "got": (w, rem), "exp": (True, exp_rem)})
    for txt in negatives:
        w, rem = SC.parse_wake(txt)
        if w or rem != txt.strip():
            cexs.append({"kind": "fp", "txt": txt, "got": (w, rem)})
    return len(cexs) == 0, len(positives) + len(negatives), cexs


def verify_d6_safety_reflex() -> tuple[bool, int, list]:
    """D6: check_safety_reflex fires only on bare stop commands and never on open-ended speech."""
    must_stop = ["Stop.", "stop", "STOP!", "  Halt  ", "Quiet.", "Shut up!", "shut  up", "Cancel", "cancel."]
    must_none = [
        "Can you say that again like you mean it?",
        "Say hello like a pirate.",
        "Please remember me as the guy who fixed your arm.",
        "Don't stop believing.",
        "Stop by the kitchen and get my tea.",
        "Can you cancel my order?",
        "It is quiet in here.",
        "stopwatch",
        "quietly",
        "Hello Robin!",
        "Please enrol my face as Abdur Raheem.",
        "Pronounce Abdur Raheem like Ub-door Rah-heem.",
        "What do you see in front of me?",
        "",
    ]
    cexs = []
    for txt in must_stop:
        if SC.check_safety_reflex(txt) != "STOP":
            cexs.append({"kind": "miss", "txt": txt, "got": SC.check_safety_reflex(txt)})
    for txt in must_none:
        if SC.check_safety_reflex(txt) is not None:
            cexs.append({"kind": "false_hit", "txt": txt, "got": SC.check_safety_reflex(txt)})
    if SC.check_safety_reflex(None) is not None:  # type: ignore[arg-type]
        cexs.append({"kind": "none_input"})
    return len(cexs) == 0, len(must_stop) + len(must_none) + 1, cexs


def verify_d7_spelled_name(n_trials: int = 1000) -> tuple[bool, int, list]:
    """D7: decode_spelled_name decodes A-B-D-U-R cleanly, ignores normal English, never raises."""
    cexs = []
    if SC.decode_spelled_name("My name is A-B-D-U-R space R-A-H-E-E-M") != "Abdur Raheem":
        cexs.append({"why": "abdur_fail", "got": SC.decode_spelled_name("My name is A-B-D-U-R space R-A-H-E-E-M")})
    for normal in ["Hello there, how are you?", "I like a cup of tea", "Can I have a glass?", ""]:
        if SC.decode_spelled_name(normal) is not None:
            cexs.append({"why": "false_spelled", "txt": normal, "got": SC.decode_spelled_name(normal)})
    rng = random.Random(19)
    for _ in range(n_trials):
        s = "".join(rng.choice("abcABC -123!@#\n\t") for _ in range(rng.randint(0, 40)))
        try:
            SC.decode_spelled_name(s)
        except Exception as e:
            cexs.append({"why": "raised", "s": s, "err": str(e)})
            break
    return len(cexs) == 0, n_trials + 5, cexs


def verify_d8_wav_decoder(n_trials: int = 500) -> tuple[bool, int, list]:
    """D8: wav_bytes_to_f32_16k handles mono/stereo, 8/16/32-bit, 8-48kHz, and outputs finite float32 in [-1, 1]."""
    rng = random.Random(99)
    cexs = []
    for i in range(n_trials):
        ch = rng.choice([1, 2])
        sw = rng.choice([1, 2, 4])
        sr = rng.choice([8000, 16000, 22050, 44100, 48000])
        n_frames = rng.randint(0, 2000)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(ch)
            wf.setsampwidth(sw)
            wf.setframerate(sr)
            if sw == 2:
                wf.writeframes(struct.pack(f"<{n_frames * ch}h", *[rng.randint(-32768, 32767) for _ in range(n_frames * ch)]))
            elif sw == 1:
                wf.writeframes(bytes(rng.randint(0, 255) for _ in range(n_frames * ch)))
            else:
                wf.writeframes(struct.pack(f"<{n_frames * ch}i", *[rng.randint(-2**31, 2**31 - 1) for _ in range(n_frames * ch)]))
        arr = wav_bytes_to_f32_16k(buf.getvalue())
        if arr.dtype != np.float32 or not np.all(np.isfinite(arr)):
            cexs.append({"trial": i, "why": "non_finite_or_dtype"})
            break
        if arr.size and (float(arr.min()) < -1.0001 or float(arr.max()) > 1.0001):
            cexs.append({"trial": i, "why": "out_of_range", "min": float(arr.min()), "max": float(arr.max())})
            break
    # Empty/short bytes must return empty float32 without raising
    for bad in [b"", b"RIFF", b"\x00" * 43]:
        arr = wav_bytes_to_f32_16k(bad)
        if arr.size != 0:
            cexs.append({"why": "bad_bytes_nonempty"})
    return len(cexs) == 0, n_trials + 3, cexs


def verify_d9_filler_only(n_trials: int = 2000) -> tuple[bool, int, list]:
    """D9: is_filler_only fires only on 1-2 bare hesitation fillers, never on real words; total on any input."""
    fillers = ["um", "uh", "umm", "uhh", "hmm", "hm", "er", "erm", "ah", "mm", "mhm"]
    must_true = fillers + [
        "Um.", "UH", "  hmm...  ", "Uh, um.", "um um", "Er... erm?", "Mm-hmm", "mhm!", "Ah,", "uh\thm", "¿Um?", "um_uh",
    ]
    must_false = [
        "yes", "no", "ok", "okay", "stop", "hi", "why?", "Yes.", "No!", "OK.", "Stop!", "Hi there",
        "a", "I", "me", "am", "he", "her", "era", "ahh", "aha", "mom", "hum", "ummm", "uhm", "oh", "eh",
        "um yes", "uh no", "hmm ok", "um, stop", "er hi", "uh why?", "yes um", "um uh hmm",
        "um um um", "umuh", "um1", "summer", "The um.", "", "   ", "...", "?!", "-",
    ]
    cexs = []
    for txt in must_true:
        if SC.is_filler_only(txt) is not True:
            cexs.append({"kind": "miss", "txt": txt, "got": SC.is_filler_only(txt)})
    for txt in must_false:
        if SC.is_filler_only(txt) is not False:
            cexs.append({"kind": "false_hit", "txt": txt, "got": SC.is_filler_only(txt)})
    if SC.is_filler_only(None) is not False:  # type: ignore[arg-type]
        cexs.append({"kind": "none_input"})

    # Fuzz against an independent oracle: letter-runs only, all in the closed set, 1-2 of them.
    rng = random.Random(23)
    vocab = fillers + ["yes", "no", "ok", "stop", "hi", "why", "a", "hmmm", "uhhh", "errr", "the", "arm"]
    seps = [" ", "  ", ", ", "... ", "-", "? ", "\n", "!"]
    for i in range(n_trials):
        ws = [rng.choice(vocab) for _ in range(rng.randint(0, 4))]
        ws = [w.upper() if rng.random() < 0.3 else w for w in ws]
        txt = rng.choice(["", " ", "..."]) + "".join(w + rng.choice(seps) for w in ws)
        exp = 1 <= len(ws) <= 2 and all(w.lower() in fillers for w in ws)
        try:
            got = SC.is_filler_only(txt)
        except Exception as e:
            cexs.append({"trial": i, "why": "raised", "txt": txt, "err": str(e)})
            break
        if got is not exp:
            cexs.append({"trial": i, "why": "oracle_mismatch", "txt": txt, "got": got, "exp": exp})
            if len(cexs) >= 3:
                break
    return len(cexs) == 0, len(must_true) + len(must_false) + 1 + n_trials, cexs


def main():
    checks = [
        ("D1", "Removed reflex/JSON/clause hacks; new API present", verify_d1_removed_symbols),
        ("D2", "SentenceChunker named counterexamples", verify_d2_sentence_chunker_cases),
        ("D3", "SentenceChunker fuzz: lossless, abbreviation- & span-safe", verify_d3_sentence_chunker_fuzz),
        ("D4", "PronunciationStore cycle-free, boundary-safe, longest-match", verify_d4_pronunciation_store),
        ("D5", "Wake phrase soundness & zero false triggers", verify_d5_wake_word),
        ("D6", "Safety reflex: bare stop commands only", verify_d6_safety_reflex),
        ("D7", "Spelled-name decoder totality & precision", verify_d7_spelled_name),
        ("D8", "WAV decoder totality & finite [-1, 1] float32 bounds", verify_d8_wav_decoder),
        ("D9", "Filler-only matcher: bare hesitations, never real words", verify_d9_filler_only),
    ]
    passed = 0
    total_cases = 0
    for cid, desc, fn in checks:
        ok, n, cexs = fn()
        total_cases += n
        if ok:
            passed += 1
        print(f"{cid}  {'PASS' if ok else 'COUNTEREXAMPLE':14s}  {n:6d} cases  {desc}")
        for c in cexs:
            print("    CEX:", ascii(c))
    print(f"\nSUMMARY: {passed}/{len(checks)} PASS across {total_cases} cases")
    sys.exit(0 if passed == len(checks) else 1)


if __name__ == "__main__":
    main()
