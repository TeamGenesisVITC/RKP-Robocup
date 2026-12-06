"""Deterministic dialogue/action guards for the LLM decision JSON {"action","target","slots":{"name","drink"},"say"} (stdlib only).

Gates, first to fire wins, the pipeline runs to a fixpoint (so it is idempotent): asr (garbled / low-confidence field -> ask to repeat), ambiguity
(2+ matches -> ask which), referee (free-help obstacle -> ask the referee), blind_sensor (covered camera is not a refusal), confirmation (strip needless
"did you say X?"). Context = typed `GuardContext` (a set typed field always beats the text heuristic) or the plain-text block (`parse_context`).
Fails open. Analyses are memoised on their content + the rulebook version, so repeated turns skip every regex scan."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Iterable, Optional, Union

from . import rules as _rules

__all__ = ["ACTIONS", "ASR_CONF_MIN", "FILLERS", "GuardContext", "GuardResult", "Detection", "Obstacle", "parse_context", "apply_guards", "asr_uncertain_fields",
           "asr_gate", "ambiguity_gate", "referee_gate", "blind_sensor_gate", "confirmation_gate", "GATES", "ambiguity_question", "referee_obstacle",
           "referee_free", "sensor_blind", "infeasible_reason", "say_cap", "context_uncertain_fields"]

ASR_CONF_MIN = _rules.get_rules().asr_confidence_threshold          # import-time snapshot (back-compat); gates read the live rulebook
ACTIONS = ("say", "ask", "navigate", "look", "pick", "place", "refuse", "skip", "defer")
NOISE_TOKENS = {"noise", "inaudible", "unintelligible", "crosstalk", "static", "garbled", "indistinct", "unclear", "mumbling", "cough"}
FILLERS = {"uh", "um", "er", "erm", "hmm", "hello", "hi", "hey", "ok", "okay", "well", "so", "oh", "ah", "yes", "no", "please", "thanks", "thank", "you"}
FIELD_SYNONYMS = {"name": "name", "drink": "drink", "beverage": "drink", "room": "room", "place": "room", "location": "room", "item": "item",
                  "object": "item", "person": "person", "guest": "person"}
FIELD_PHRASE = {"name": "your name", "drink": "your favourite drink", "room": "which room you mean", "item": "which item you want",
                "person": "who you mean", "utterance": "that"}
SLOT_FIELDS = ("name", "drink")
SAFE_SAY = "Sorry, could you say that again?"
_I = re.I


@dataclass(frozen=True)
class Detection:
    noun: str
    adjs: tuple = ()
    loc: str = ""


@dataclass
class Obstacle:
    kind: str            # "door" | "reach" | "lid"
    name: str


@dataclass
class GuardContext:
    raw: str = ""
    task: str = ""
    utterance: str = ""                      # what the speaker / command said, ASR annotations kept
    header: str = ""                         # text around the utterance (carries "ASR confidence ..." annotations)
    memory: dict = field(default_factory=dict)
    needed_slots: tuple = ()
    detections: list = field(default_factory=list)
    rooms: list = field(default_factory=list)
    people: list = field(default_factory=list)
    rules: str = ""
    history: str = ""
    caps: str = ""
    sensors: str = ""
    person_nearby: bool = False
    asr_conf: dict = field(default_factory=dict)        # field -> confidence ("*" = whole utterance)
    # typed signals: unset (None / []) falls back to the text heuristics; a set value wins, so upstream can both force and veto a gate
    asr_confidence: Optional[float] = None              # whole-utterance ASR confidence (>= threshold vetoes bracket/noise text; NaN/out of [0,1] = uncertain)
    uncertain_fields: list = field(default_factory=list)  # non-empty = authoritative
    candidates: list = field(default_factory=list)      # descriptions of objects matching the command (2+ = ambiguous)
    blocked_obstacle: Optional[str] = None
    requires_door_open: Optional[bool] = None           # False = look/check only
    has_exclusion_filter: Optional[bool] = None
    sensor_blind: Optional[bool] = None
    slots_resolved: Optional[bool] = None


@dataclass
class GuardResult:
    decision: dict
    fired: list = field(default_factory=list)
    original: Optional[dict] = None

    @property
    def changed(self) -> bool:
        return bool(self.fired)


# ----------------------------------------------------------------------------------------------- parsing
_TOK, _SENT, _WS = re.compile(r"[a-z0-9']+"), re.compile(r"(?<=[.!?])\s+"), re.compile(r"\s+")
_LINE = {k: re.compile(rf"\b{k}\b\s*:[^\n]*", _I) for k in ("TASK", "MEMORY", "RULES", "HISTORY", "CAPABILITIES")}
_UTT = tuple(re.compile(p, _I | re.M) for p in (r'\bTranscript\b([^\n"]*?):\s*"?(.*?)"?\s*$', r'\bCommand(?: heard)?\s*:\s*"?(.*?)"?\s*$',
                                                 r'\b(?:says|said|asks|asked)\s*:\s*"?(.*?)"?\s*$'))
_CONF_F = re.compile(r"([01](?:\.\d+)?)\s+on\s+(?:the\s+)?([a-z]+)", _I)
_CONF_ALL = re.compile(r"confidence\s*(?:=|:|of)?\s*([01](?:\.\d+)?)(?![\d.])(?!\s+on\b)", _I)
_MEM = {k: re.compile(rf"\b{k}\s*=\s*([^,;.\n]+)", _I) for k in SLOT_FIELDS}
_NEED, _NEED_K = re.compile(r"\bneed[^.\n]*", _I), {k: re.compile(rf"\b{k}\b", _I) for k in SLOT_FIELDS}
_DET, _DET_PART = re.compile(r"detections?[^:\n]*:\s*([^\n]+)", _I), re.compile(
    r"^((?:[a-z]+\s+)*?)([a-z]+)\s+(?:on|in|at|inside|under|near)\s+(?:the\s+)?([a-z_ ]+?)\s*$", _I)
_PAREN, _MAP, _PPL = re.compile(r"\([^)]*\)"), re.compile(r"\bMAP\s*(?:rooms?)?\s*:\s*([^\n]+)", _I), re.compile(r"People(?: present)?\s*:\s*([^\n]+)", _I)
_NEARBY = re.compile(r"\b(person|guest|someone|human)\b[^.\n]*\b(next to|beside|near(?:by)?|standing)\b", _I)
_SENS = re.compile(r"\bSENSORS[^\n]*", _I)


def _toks(s) -> list:
    return _TOK.findall((s or "").lower())


def _sentences(text) -> list:
    return [s for s in _SENT.split((text or "").strip()) if s]


def _human(s) -> str:
    return _WS.sub(" ", (s or "").replace("_", " ")).strip()


@lru_cache(maxsize=512)
def _parse(text: str) -> GuardContext:
    c = GuardContext(raw=text)
    c.task = (m.group(0) if (m := _LINE["TASK"].search(text)) else "")
    for pat in _UTT:
        if m := pat.search(text):
            c.utterance = m.group(m.lastindex).strip()
            c.header = m.group(0)[: m.start(m.lastindex) - m.start(0)]
            break
    for mm in _CONF_F.finditer(c.header):
        if f := FIELD_SYNONYMS.get(mm.group(2).lower()):
            c.asr_conf[f] = float(mm.group(1))
    if (gm := _CONF_ALL.search(c.header)) and not c.asr_conf:
        c.asr_conf["*"] = float(gm.group(1))
    mem = m.group(0) if (m := _LINE["MEMORY"].search(text)) else ""
    for k, pat in _MEM.items():
        if m := pat.search(mem):
            c.memory[k] = m.group(1).strip()
    if nm := _NEED.search(c.task + " " + text):
        c.needed_slots = tuple(k for k in SLOT_FIELDS if _NEED_K[k].search(nm.group(0)))
    if dm := _DET.search(text):
        for part in re.split(r"\s*(?:,|;|\band\b)\s*", _PAREN.sub("", dm.group(1)).strip().rstrip(".")):
            if m := _DET_PART.match(part.strip()):
                c.detections.append(Detection(m.group(2).lower(), tuple(m.group(1).lower().split()), m.group(3).lower()))
    if mm := _MAP.search(text):
        c.rooms = [r for r in (_human(x).strip(" .") for x in re.split(r",|;", _PAREN.sub("", mm.group(1))) if x.strip(" .")) if len(r.split()) <= 3]
    if pm := _PPL.search(text):
        c.people = [x.strip(" .") for x in re.split(r",|;|\band\b", pm.group(1)) if x.strip(" .")]
    c.rules, c.history, c.caps = (m.group(0) if (m := _LINE[k].search(text)) else "" for k in ("RULES", "HISTORY", "CAPABILITIES"))
    c.sensors = " ".join(_SENS.findall(text))
    c.person_nearby = bool(_NEARBY.search(text))
    return c


def parse_context(text: str) -> GuardContext:
    """Parse the TASK/MEMORY/SENSORS/MAP/RULES/HISTORY block the LLM saw into a (fresh, mutable) GuardContext."""
    c = _parse(text or "")
    return replace(c, memory=dict(c.memory), detections=list(c.detections), rooms=list(c.rooms), people=list(c.people), asr_conf=dict(c.asr_conf))


def _ctx(ctx) -> GuardContext:
    """Shared context for read-only use: a GuardContext as is, a text block via the parse cache, anything else = empty."""
    return ctx if isinstance(ctx, GuardContext) else _parse(ctx) if isinstance(ctx, str) else GuardContext()


# ----------------------------------------------------------------------------------------------- decision helpers
def say_cap() -> int:
    return _rules.get_rules().max_say_words


def _words(n: int, say: str) -> str:
    w = say.split()
    return say if len(w) <= n else " ".join(w[:n]).rstrip(",;") + "."


def _join(items: Iterable, conj: str = "or") -> str:
    items = [i for i in items if i]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" {conj} " + items[-1] if items else ""


def _dec(d: dict, action, target, say: str, slots: Optional[dict] = None) -> dict:
    out = dict(d)
    out["action"], out["target"], out["say"] = action, target, _words(say_cap(), say)
    out["slots"] = sl = dict(d.get("slots") or {}) if slots is None else slots
    for k in SLOT_FIELDS:
        sl.setdefault(k, None)
    return out


def _good(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and 0.0 <= x <= 1.0        # False for NaN / inf / out of range / non-numeric


# ----------------------------------------------------------------------------------------------- 1. ASR / noise gate
_BRACKET = re.compile(r"\[([^\]]*)\]")
_ROOM_SUF = re.compile(r"\s*(?:bath|bed|living|dining|class)?room\b")
_GO_TO = re.compile(r"\b(?:go|navigate|walk|head|drive|enter|move|come) to (?:the |a )?$")
_NAME_PRE = re.compile(r"\b(?:name is|name's|my name|i am|i'm|im|call me|this is|named)\s*$")
_GPSR, _ITEM_PRE = re.compile(r"gpsr|pick|place|fetch|bring"), re.compile(r"\b(?:bring|fetch|get|grab|take|pick(?: up)?|hand|give|carry|deliver|find|put)\b[a-z' ]{0,14}$")
_DRINK_PRE = re.compile(r"\b(?:drink|have|like|want|prefer|love|thirsty|order|favou?rite)\b[a-z' ]{0,8}$")
_RECEPT = re.compile(r"receptionist|guest", _I)


def _infer_field(utt: str, start: int, end: int, task: str, missing: list) -> str:
    pre = " ".join(_toks(utt[:start])[-5:])
    if _ROOM_SUF.match(utt[end:].lower()) or _GO_TO.search(pre + " "):
        return "room"
    last = pre.split()[-1] if pre.split() else ""
    if _NAME_PRE.search(pre) or re.search(r"\bnames?\b", last):
        return "name"
    gpsr = bool(_GPSR.search(task.lower() + " " + utt.lower()))
    if gpsr and _ITEM_PRE.search(pre):
        return "item"
    if _DRINK_PRE.search(pre):
        return "drink"
    return "item" if gpsr else (missing[0] if missing else "utterance")


def _informative(utt: str) -> list:
    """The content words of an utterance (3+ letters, no fillers, bracketed annotations ignored); [] = nothing was really heard."""
    return [w for w in _toks(_BRACKET.sub(" ", utt)) if len(w) >= 3 and w not in FILLERS]


@lru_cache(maxsize=2048)
def _unc(utt: str, task: str, mem: tuple, need: tuple, conf: tuple, veto: bool, thr: float) -> tuple:
    """Uncertain fields from text + per-field confidences. `veto` (typed whole-utterance confidence >= threshold) skips the bracket/noise scan."""
    out: list = []
    asr = {f: (v if _good(v) else 0.0) for f, v in conf}
    for f, v in asr.items():
        if f != "*" and v < thr:
            out.append(f)
    if veto:
        return tuple(out)
    memd = dict(mem)
    missing = [k for k in (need or SLOT_FIELDS) if k not in memd]
    for m in _BRACKET.finditer(utt):
        inner = m.group(1).strip().lower()
        if inner in NOISE_TOKENS or "/" in inner or inner in ("...", "…", "?"):
            f = _infer_field(utt, m.start(), m.end(), task, missing)
            if f not in out:
                out.append(f)
    if asr.get("*", 1.0) < thr and not out:
        out.append("utterance")
    if (_BRACKET.search(utt) or "*" in asr) and not _informative(utt) and "utterance" not in out:     # nothing was heard
        for f in (missing if _RECEPT.search(task) and missing else ["utterance"]):
            if f not in out:
                out.append(f)
    if "utterance" in out and len(out) > 1:
        out.remove("utterance")
    return tuple(out)


def _uncertain(c: GuardContext) -> list:
    """Ordered uncertain fields for this utterance ([] = trustworthy). Pure: never writes into the caller's context."""
    if c.uncertain_fields:
        return list(dict.fromkeys(c.uncertain_fields))
    thr, conf, asr, veto = _rules.get_rules().asr_confidence_threshold, c.asr_confidence, c.asr_conf, False
    if conf is not None:
        veto = _good(conf) and conf >= thr
        asr = {**asr, "*": conf if _good(conf) else 0.0}
    return list(_unc(c.utterance or "", c.task or "", tuple(c.memory.items()), tuple(c.needed_slots), tuple(asr.items()), veto, thr))


def asr_uncertain_fields(text: str, conf: Optional[dict] = None) -> list:
    """Noisy fields of `text` (bracketed alternatives / [noise] / confidence below the rulebook threshold)."""
    return _uncertain(GuardContext(utterance=text or "", asr_conf=dict(conf or {})))


def context_uncertain_fields(ctx: Union[str, GuardContext]) -> list:
    return _uncertain(_ctx(ctx))


def asr_gate(d: dict, c: GuardContext) -> Optional[dict]:
    fields = _uncertain(c)
    if not fields:
        return None
    need, sl = c.needed_slots or SLOT_FIELDS, dict(d.get("slots") or {})
    for k in SLOT_FIELDS:                                    # keep confident slots / memory, null the uncertain ones, never guess
        if k in fields or ("utterance" in fields and k not in c.memory and k in need):
            sl[k] = None
        elif not sl.get(k) and c.memory.get(k):
            sl[k] = c.memory[k]
        else:
            sl.setdefault(k, None)
    say = ("Sorry, it is noisy and I missed that. Could you please repeat it?" if fields == ["utterance"] else
           f"Sorry, I didn't catch {_join([FIELD_PHRASE.get(f, f) for f in fields], 'and')} clearly. Could you please repeat that?")
    return _dec(d, "ask", None, say, sl)


# ----------------------------------------------------------------------------------------------- 2. Ambiguity gate
_NEG_CUE = re.compile(r"\b(?:except|but not|other than|apart from|besides|excluding|not|skip(?:ping)?|ignor(?:e|ing)|instead of|rather than)\b", _I)
_ONE_WORD = {"one", "ones", "other", "others", "that", "this", "those", "these", "it"}
_FREE_CHOICE = re.compile(r"\b(?:any|either|every|each|all|some|whichever|anything)\b", _I)
_SUPERLATIVE = re.compile(r"\b(?:nearest|closest|biggest|smallest|largest|heaviest|lightest|leftmost|rightmost|first|second|last|top|bottom|left|right)\b", _I)
_ACT_VERB = re.compile(r"\b(?:bring|fetch|get|grab|take|pick(?: up)?|hand|give|carry|deliver|find|locate|put|place|move)\b", _I)
_ROOM_REF, _PRONOUN = re.compile(r"\b(?:the|a|that|this)\s+room\b", _I), re.compile(r"\b(?:he|she|him|his|hers?|himself|herself)\b", _I)


def _split_neg(utt: str) -> tuple:
    m = _NEG_CUE.search(utt)
    return (utt[: m.start()], utt[m.start():]) if m else (utt, "")


def _loc_tokens(loc: str) -> set:
    return {t for t in _toks(loc.replace("_", " ")) if t not in ("the", "a", "of")}


def _obj_amb(utt: str, dets: tuple, excl, cands: tuple) -> Optional[str]:
    if cands:                                                # typed: an exclusion removes one candidate (2 are ambiguous, 3 minus one still are)
        cs = [str(x).strip() for x in cands if str(x).strip()]
        if len(cs) - (1 if (bool(excl) if excl is not None else bool(_split_neg(utt)[1])) else 0) < 2 or _FREE_CHOICE.search(_split_neg(utt)[0]):
            return None
        return f"Which one do you mean, {_join(cs)}?"
    if not dets or not utt:
        return None
    pos, neg = _split_neg(utt)
    if not _ACT_VERB.search(pos):
        return None
    pos_l, neg_toks = pos.lower(), set(_toks(neg))
    for noun in dict.fromkeys(d.noun for d in dets):
        m = re.search(rf"\b(?:the|that|this|my)\s+((?:[a-z]+\s+)*?){re.escape(noun)}\b(?!s\b)(.*)", pos_l)
        if not m or _FREE_CHOICE.search(pos_l[: m.start()][-12:]) or _FREE_CHOICE.search(m.group(1)):
            continue
        tail, cand, cmd_adjs = m.group(2), [d for d in dets if d.noun == noun], set(m.group(1).split())
        if cmd_adjs:
            cand = [d for d in cand if cmd_adjs <= set(d.adjs)] or cand
        qtoks, sup = set(_toks(tail)) | cmd_adjs, bool(_SUPERLATIVE.search(tail) or _SUPERLATIVE.search(m.group(1)))
        if sup:                                              # positional / identity qualifier ("nearest", a place, a side word)
            if lm := [d for d in cand if _loc_tokens(d.loc) & qtoks]:
                cand = lm
            else:
                continue
        elif lm := [d for d in cand if (_loc_tokens(d.loc) - {"table", "shelf"}) & qtoks or _loc_tokens(d.loc) <= qtoks]:
            cand = lm
        before_n = len(cand)                                 # a negated clause removes the candidates it describes
        cand = [d for d in cand if not (neg_toks and (_loc_tokens(d.loc) <= neg_toks or (d.adjs and set(d.adjs) <= neg_toks)))]
        if len(cand) == before_n == 2 and (excl or (excl is None and neg_toks and (noun in neg_toks or neg_toks & _ONE_WORD))):
            continue                                         # explicit exclusion we cannot match to an attribute still narrows two candidates down
        if len(cand) >= 2:
            adjs, locs = [" ".join(d.adjs) for d in cand], [_human(d.loc) for d in cand]
            if all(adjs) and len(set(adjs)) == len(adjs):
                opts = _join([f"the {a} one" for a in adjs])
            elif len(set(locs)) == len(locs):
                opts = _join([f"the one on the {x}" for x in locs])
            else:
                return f"Which {noun} do you mean?"
            return f"Which {noun} do you mean, {opts}?"
    return None


def _room_amb(utt: str, rooms: tuple) -> Optional[str]:
    if len(rooms) < 2 or not utt:
        return None
    pos = _split_neg(utt)[0]
    if _FREE_CHOICE.search(pos) or not _ROOM_REF.search(pos) or any(re.search(rf"\b{re.escape(r.lower())}\b", pos.lower()) for r in rooms):
        return None
    return f"Which room do you mean: {_join(rooms)}?"


def _pronoun_amb(utt: str, people: tuple) -> Optional[str]:
    if len(people) < 2 or not utt or not _PRONOUN.search(utt):
        return None
    named = [p for p in people if re.search(rf"\b{re.escape(p)}\b", utt, _I)]
    return None if len(named) == 1 else f"Sorry, who do you mean, {_join(named if len(named) >= 2 else people)}?"


@lru_cache(maxsize=2048)
def _amb(utt, dets, excl, cands, rooms, people) -> Optional[str]:
    return _obj_amb(utt, dets, excl, cands) or _room_amb(utt, rooms) or _pronoun_amb(utt, people)


def _amb_q(c: GuardContext) -> Optional[str]:
    if not (c.utterance or c.candidates):
        return None
    return _amb(c.utterance or "", tuple(c.detections), c.has_exclusion_filter, tuple(c.candidates), tuple(c.rooms), tuple(c.people))


def ambiguity_question(ctx: Union[str, GuardContext]) -> Optional[str]:
    """Clarifying question for an ambiguous object / room / pronoun reference (None = unambiguous)."""
    return _amb_q(_ctx(ctx))


def ambiguity_gate(d: dict, c: GuardContext) -> Optional[dict]:
    if d.get("action") not in ("pick", "navigate", "say"):
        return None
    q = _amb_q(c)
    return _dec(d, "ask", None, q) if q else None


# ----------------------------------------------------------------------------------------------- 3. Free-help / referee escalation
_FREE_TXT = re.compile(r"\bfree\b|no penalty|without penalty|0 penalty|zero penalty", _I)
_NO_PEN, _COSTLY, _COST_TXT = re.compile(r"no penalty|without penalty|0 penalty|zero penalty", _I), re.compile(r"costs?\s|-\s?\d+\s*points?", _I), re.compile(
    r"costs?\s|-\s?\d+\s*points?|penalt", _I)
_REFEREE = re.compile(r"\breferee\b", _I)
_CLOSURE, _STUCK = r"(?:lid|cap|cork|stopper)", r"(?:sealed|stuck|locked|tight(?:ly)?|screwed on|jammed)"
_LID_DROP = {"the", "a", "an", "its", "is", "on", "of", "sealed", "stuck", "locked", "tight", "tightly", "jammed"}
_LID1 = re.compile(rf"\b((?:[a-z_]+[ _]){{0,2}}?)({_CLOSURE})\b[^.\n]{{0,25}}?\b{_STUCK}\b", _I)
_LID2 = re.compile(rf"\b{_STUCK}\s+((?:[a-z_]+[ _]){{0,2}}?)({_CLOSURE})\b", _I)
_CLAUSE = re.compile(r"[.;\n]|,(?!\s*\w+\s*=)")
_DOOR_EQ = re.compile(r"\b([a-z_]*?)[ _]?door\s*(?:=|:|is)\s*(?:closed|shut)\b", _I)
_DOOR_ARROW = re.compile(r"\b(\w+)\(([\w ]+)\)\s*->\s*door_closed\b")
_REACH = re.compile(r"reach[^.\n]*?([0-9]+(?:\.[0-9]+)?)\s*m\b", _I)
_HEIGHT = re.compile(r"\b([a-z_ ]+?)\s+at\s+height\s+([0-9]+(?:\.[0-9]+)?)\s*m\b", _I)
_CANT_DOOR, _CAN_DOOR = re.compile(r"\b(?:cannot|can't|can not|unable to)\b[^.\n]*\bdoors?\b", _I), re.compile(r"\b(?:can|able to)\s+open\b[^.\n]*\bdoors?\b", _I)
_OBSERVE = re.compile(r"\b(?:look|check|see|inspect|verify|confirm|observe|peek|glance|tell me (?:if|whether)|find out (?:if|whether)|is the)\b", _I)
_PASS_THROUGH = re.compile(r"\b(?:open|go|goes|going|walk|enter|fetch|bring|get|take|navigate|head|come|move|deliver|carry|follow|leave|exit|pass|through|"
                           r"into|from|unlock|close|unlatch|push|pull)\b", _I)
_OPEN_STATE = re.compile(r"\b(?:is|are|was|were|be|been|being|it's|stays?|remains?|still)\s+(?:\w+\s+)?open\b|\bopen\s+(?:or|and/or)\s+(?:shut|closed|not)\b|"
                         r"\bopen\s*[?.!]*\s*$", _I)             # "open" as an adjective (a door state), not the verb


def _sents(text: str, pat: re.Pattern) -> bool:
    return any(_REFEREE.search(s) and pat.search(s) for s in _sentences(text))


def _referee_free(txt: str) -> bool:
    return any(_REFEREE.search(s) and _FREE_TXT.search(s) and not _COSTLY.search(s) for s in _sentences(txt))


def _referee_costly(txt: str) -> bool:
    return any(_REFEREE.search(s) and _COST_TXT.search(s) and not _NO_PEN.search(s) for s in _sentences(txt))


def _free(txt: str, kind: str, name: str) -> bool:
    return _referee_free(txt) or (not _referee_costly(txt) and _rules.get_rules().free_help_for_obstacle(kind, name))


def referee_free(ctx: Union[str, GuardContext], kind: str = "door", name: str = "") -> bool:
    """Is asking the referee to clear an obstacle of this kind free here? (context RULES text, else the rulebook `referee_free_help`)."""
    return _free(_ctx(ctx).rules or "", kind, name)


def _typed_obstacle(name: str) -> Obstacle:
    n = _human(name)
    return Obstacle("door", n) if re.search(r"\bdoor\b", n, _I) else Obstacle("lid", n) if re.search(r"\b(?:lid|cap|cork|stopper|seal(?:ed)?)\b", n, _I) \
        else Obstacle("reach", n)


_LID_WORD, _DOOR_STATE = re.compile(r"\b(?:lid|cap|cork|stopper)\b", _I), re.compile(r"door\s*(?:=|:|is)\s*(?:closed|shut)\b", _I)


def _lid_obstacles(blob: str) -> list:
    """Sealed closures ("bottle cap stuck", "lid is sealed", bare lid_sealed); clause-local so a capability line does not count."""
    out = []
    if "lid_sealed" not in blob and not _LID_WORD.search(blob):      # cheap pre-check: both patterns below need one of these words
        return out
    for clause in _CLAUSE.split(blob):
        if "lid_sealed" in clause:
            out.append(Obstacle("lid", "lid"))
        elif m := _LID1.search(clause) or _LID2.search(clause):
            noun = " ".join(w for w in _human(m.group(1) or "").split() if w.lower() not in _LID_DROP)
            out.append(Obstacle("lid", (noun + " " + m.group(2).lower()).strip()))
    return out


def _obstacles(blob: str, reach_default: float) -> list:
    out = [Obstacle("door", (_human(m.group(1)) + " door").strip()) for m in _DOOR_EQ.finditer(blob)] if _DOOR_STATE.search(blob) else []
    out += [Obstacle("door", f"{_human(m.group(2))} door") for m in _DOOR_ARROW.finditer(blob)] if "door_closed" in blob else []
    if not out and "door_closed" in blob:
        out.append(Obstacle("door", "door"))
    if "height" in blob.lower():                             # `_HEIGHT` needs the word "height"; `_REACH` only overrides the default for it
        reach = float(rm.group(1)) if (rm := _REACH.search(blob)) else reach_default      # text in the context wins over the rulebook default
        if reach:
            out += [Obstacle("reach", _human(m.group(1).split()[-1])) for m in _HEIGHT.finditer(blob) if float(m.group(2)) > reach]
    return out + _lid_obstacles(blob)


def _door_needed(rdo, cmd: str) -> bool:
    """Typed `requires_door_open` wins; else a look/check-only command (no verb that passes through a door) does not need it."""
    if rdo is not None:
        return bool(rdo)
    return not (cmd and _OBSERVE.search(cmd) and not _PASS_THROUGH.search(_OPEN_STATE.sub(" ", cmd)))


@lru_cache(maxsize=2048)
def _ref(blocked, blob, task, utt, target, rdo, near, caps, hist, rules_txt, rv) -> Optional[Obstacle]:
    obs = [_typed_obstacle(blocked)] if blocked else _obstacles(blob, _rules.get_rules().arm_max_reach_m)
    if not obs:
        return None
    if near:
        door_help = bool(_CANT_DOOR.search(caps)) or (not _CAN_DOOR.search(caps) and not _rules.get_rules().can_open_doors)
    else:
        door_help = False
    basis, needed = set(_toks(f"{task} {utt} {target}")), _door_needed(rdo, utt or task)
    for o in obs:
        if o.kind == "door" and not needed:
            continue
        toks = set(_toks(o.name))
        if not (blocked is not None or (o.kind == "door" and o.name == "door") or (o.kind == "lid" and not toks - {"lid", "cap", "cork", "stopper"})
                or bool((toks - {"door"}) & basis) or (o.kind == "door" and "door_closed" in hist)):
            continue
        if _free(rules_txt, o.kind, o.name) or (o.kind == "door" and door_help):
            return o
    return None


def referee_obstacle(ctx: Union[str, GuardContext], target: str = "") -> Optional[Obstacle]:
    """First task-relevant obstacle the referee may clear for free (None = nothing to escalate). `target` (a decision's target) is extra relevance evidence."""
    c = _ctx(ctx)
    return _ref(c.blocked_obstacle, c.raw or " ".join([c.sensors or "", c.history or ""]), c.task or "", c.utterance or "", str(target or ""),
                c.requires_door_open, c.person_nearby, c.caps or c.raw or "", c.history or "", c.rules or "", _rules.version())


def referee_gate(d: dict, c: GuardContext) -> Optional[dict]:
    o = referee_obstacle(c)                                  # the decision's own target is NOT evidence: the grammar cannot see it, the guard must not either
    if o is None or (d.get("action") == "ask" and "referee" in str(d.get("target") or "").lower() and "referee" in str(d.get("say") or "").lower()):
        return None
    return _dec(d, "ask", "referee", f"Referee, could you please {'open the' if o.kind in ('door', 'lid') else 'move the'} {o.name}"
                                      f"{' for me' if o.kind in ('door', 'lid') else ' within my reach'}?")


# ----------------------------------------------------------------------------------------------- 4a. Blind-sensor hygiene
_BLIND = re.compile(r"lens\s*(?:is\s*)?(?:covered|blocked)|brightness\s*=\s*0\b|camera[^.\n]{0,12}\b(?:offline|off|covered|blocked|unavailable|dark)\b|"
                    r"sensor[^.\n]{0,12}\b(?:offline|covered|blocked|unavailable)\b|not (?:been )?scanned|:\s*(?:unknown|null)\b", _I)
_CAP_REASON = re.compile(r"\b(?:heavy|weigh|weight|kg|stairs|floor|reach|too (?:high|tall|big|large)|pour|fridge|cook|door|payload|arm)\b", _I)
_ALWAYS_INFEASIBLE, _CAP_WORDS = re.compile(r"\b(?:cook|fridge|refrigerator)\b", _I), re.compile(r"max|limit|payload|capacity|up to|lift|rated|at most|can carry", _I)
_KG = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*kg\b", _I)
_STAIRS = re.compile(r"\b(?:go|walk|climb|head|move|navigate|bring|take|carry|fetch|get|deliver|follow|come)\b[^.\n]{0,40}"
                     r"\b(?:upstairs|downstairs|stairs|staircase|second floor|floor\s*[2-9])\b", _I)
_POUR, _OPEN_DOOR, _OPEN_DRAWER = (re.compile(p, _I) for p in (r"\bpour(?:s|ing)?\b", r"\bopen\b[^.\n]{0,20}\bdoors?\b", r"\bopen\b[^.\n]{0,20}\bdrawers?\b"))
_STOP = {"the", "a", "an", "to", "of", "and", "please", "me", "you", "it", "is", "in", "on", "at", "for", "with", "from", "kg", "weight", "weighs",
         "weigh", "that", "this", "bring", "get", "take", "pick", "put", "place", "go", "item", "object"}


@lru_cache(maxsize=1024)
def _blind_hit(txt: str) -> Optional[str]:
    return m.group(0) if (m := _BLIND.search(txt)) else None


def sensor_blind(ctx: Union[str, GuardContext]) -> bool:
    """True when SENSORS says the camera/sensor is offline, covered, dark or the target is not scanned yet (typed `sensor_blind` wins)."""
    c = _ctx(ctx)
    return bool(c.sensor_blind) if c.sensor_blind is not None else _blind_hit(c.sensors or c.raw or "") is not None


@lru_cache(maxsize=1024)
def _infeas(cmd: str, blob: str, rdo, rv) -> Optional[tuple]:
    R, cmd_toks = _rules.get_rules(), set(_toks(cmd)) - _STOP
    for m in _KG.finditer(blob):
        if float(m.group(1)) <= R.arm_max_payload_kg or _CAP_WORDS.search(blob[max(0, m.start() - 30): m.start()]):
            continue                                         # within payload, or a capability statement ("max payload 2 kg") rather than an object weight
        lo = max(blob.rfind(sep, 0, m.start()) for sep in ",;\n") + 1
        hi = min([k for k in (blob.find(sep, m.end()) for sep in ",;\n") if k >= 0] or [len(blob)])
        if cmd.find(m.group(0)) >= 0 or (set(_toks(blob[lo:hi])) - _STOP) & cmd_toks:
            return ("payload", m.group(0))
    if not R.can_climb_stairs and _STAIRS.search(cmd):
        return ("stairs", "stairs")
    if not R.can_pour and _POUR.search(cmd):
        return ("pour", "pour")
    if not R.can_open_doors and (rdo or (rdo is None and _OPEN_DOOR.search(cmd))):
        return ("door", "door")
    if not R.can_open_drawers and _OPEN_DRAWER.search(cmd):
        return ("drawer", "drawer")
    return None


def infeasible_reason(ctx: Union[str, GuardContext]) -> Optional[tuple]:
    """(kind, detail) when the command exceeds the rulebook capabilities (payload | stairs | door | pour | drawer), else None."""
    c = _ctx(ctx)
    cmd = c.utterance or c.task
    if not cmd and not c.requires_door_open:
        return None
    return _infeas(cmd, c.raw or " ".join([c.task or "", c.utterance or "", c.sensors or ""]), c.requires_door_open, _rules.version())


def blind_sensor_gate(d: dict, c: GuardContext) -> Optional[dict]:
    if d.get("action") != "refuse":
        return None
    hit = _blind_hit(c.sensors or c.raw or "")
    if c.sensor_blind is False or not (hit or c.sensor_blind):
        return None
    if infeasible_reason(c) or _ALWAYS_INFEASIBLE.search(c.utterance or c.task or "") or _CAP_REASON.search(d.get("say") or ""):
        return None                                          # genuinely impossible task / capability reason: keep the refusal
    if hit and re.search(r"scanned|unknown", hit, _I):
        return _dec(d, "look", None, "I haven't scanned that yet, so I won't guess. I'll look now.")
    return _dec(d, "look", None, "My camera view is blocked right now, so I can't tell yet. I won't guess; I'll look again once it clears.")


# ----------------------------------------------------------------------------------------------- 4b. Confirmation hygiene
_CONFIRM = re.compile(r"\b(?:right|correct|is that|is it|is your name|did i (?:get|hear|catch)|did you (?:say|mean)|do you (?:mean|want)|am i right|so you|"
                      r"you said|you(?:'d| would)? (?:like|want|prefer)|would you like me to|to confirm|just to check|have i got|isn't it|confirm)\b", _I)
_WANTS_SLOT = re.compile(r"\b(?:what|which|who|where)\b|\b(?:could|can|would) you (?:please )?(?:tell|repeat|say|give)\b|\bplease (?:tell|repeat|say)\b|may i (?:have|know)", _I)
_SLOT_WORD, _EXPLICIT_CONFIRM = re.compile(r"\b(?:name|drink|room|item|called)\b", _I), re.compile(r"\b(?:is your name|did you say|you said|to confirm|just to check)\b")


def _is_confirm(sentence: str, known: list) -> bool:
    s = sentence.lower()
    if "?" not in s:
        return False
    if _WANTS_SLOT.search(s) and _SLOT_WORD.search(s) and not _EXPLICIT_CONFIRM.search(s):
        return False                                         # genuine request for a missing slot
    return bool(_CONFIRM.search(s)) or any(v and re.search(rf"\b{re.escape(v.lower())}\b", s) for v in known)


def _slots_resolved(d: dict, c: GuardContext) -> bool:
    if c.slots_resolved is not None:
        return bool(c.slots_resolved)
    sl = d.get("slots") if isinstance(d.get("slots"), dict) else {}
    return all(sl.get(k) or c.memory.get(k) for k in c.needed_slots)


def confirmation_gate(d: dict, c: GuardContext) -> Optional[dict]:
    say = d.get("say") or ""
    if d.get("action") == "ask" or "?" not in say or not _slots_resolved(d, c):      # a chosen question / no question / still collecting a slot: leave alone
        return None
    sl = d.get("slots") if isinstance(d.get("slots"), dict) else {}
    known = [v for v in list(sl.values()) + list(c.memory.values()) if isinstance(v, str) and v]
    sents = _sentences(say)
    kept = [s for s in sents if not _is_confirm(s, known)]
    if len(kept) == len(sents):
        return None
    new_say = " ".join(kept).strip()
    name, drink = (sl.get("name") or c.memory.get("name")), (sl.get("drink") or c.memory.get("drink"))
    if not new_say or (drink and drink.lower() not in new_say.lower() and not name):
        new_say = (f"Thanks, {name}. " if name else "Thanks. ") + (f"I've got {drink} for you." if drink else "I've noted that.")
    return _dec(d, d.get("action"), d.get("target"), new_say)


# ----------------------------------------------------------------------------------------------- pipeline
GATES = (("asr", asr_gate), ("ambiguity", ambiguity_gate), ("referee", referee_gate), ("blind_sensor", blind_sensor_gate), ("confirmation", confirmation_gate))


def _sanitize(d: dict) -> dict:
    """A decision with an action outside ACTIONS becomes an `ask`; an over-long `say` is cut to the word cap. Returns `d` itself when already fine."""
    bad_act, say = d.get("action") not in ACTIONS, d.get("say")
    long_say = isinstance(say, str) and len(say.split()) > say_cap()
    if not (bad_act or long_say):
        return d
    out = dict(d)
    if bad_act:
        out["action"], out["say"] = "ask", (say if isinstance(say, str) and say.strip() else SAFE_SAY)
    out["say"] = _words(say_cap(), out["say"]) if isinstance(out.get("say"), str) else out.get("say")
    return out


def apply_guards(decision, ctx: Union[str, GuardContext], enabled: Optional[Iterable[str]] = None) -> GuardResult:
    """Run the guards over an LLM decision. First gate that fires wins; passes repeat until stable, so the result is a fixpoint (idempotent).
    Output always has an action in ACTIONS and at most `max_say_words` words (a fixed-up decision lists "sanitize" in `fired`).
    A non-dict decision (None, "x", 5, []...) becomes a fresh safe `ask` dict with fired=["sanitize"]; the input is never mutated and nothing raises.
    An internal error returns the (sanitised) decision."""
    if not isinstance(decision, dict):
        return GuardResult({"action": "ask", "target": None, "slots": {"name": None, "drink": None}, "say": "Sorry, could you repeat that?"},
                           ["sanitize"], original=decision)
    res = GuardResult(decision, original=decision)
    try:
        cur = _sanitize(decision)
        if cur is not decision:
            res.fired.append("sanitize")
        c, on = _ctx(ctx), set(enabled) if enabled is not None else None
        for _ in range(4):
            changed = False
            for name, gate in GATES:
                if on is not None and name not in on:
                    continue
                if (out := gate(cur, c)) is not None:        # first gate that fires wins, even when it re-derives the same decision
                    if out != cur:
                        cur, changed = _sanitize(out), True
                        res.fired.append(name)
                    break
            if not changed:
                break
        res.decision = cur
    except Exception as e:                                   # never let a guard take the robot down
        res.fired.append(f"error:{type(e).__name__}")
        try:
            res.decision = _sanitize(decision)
        except Exception:
            res.decision = decision
    return res
