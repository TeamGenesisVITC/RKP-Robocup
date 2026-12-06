"""Explicit, checkable runtime machines for the Robin live demo.

Four machines, pure stdlib, thread-safe:

  RuntimeConfig          bounded, atomically patchable tunables
  ContractVerifier       fail-loud duck-type check of memory / turn controller / pronunciation
  HealthAndFaultMachine  per-subsystem health states, typed fault ring buffer, latency SLA watchdog
  TurnAuditMachine       turn-phase FSM + structural audit of a finished turn

Nothing here imports the demo; the demo wires these in.
"""
from __future__ import annotations

import math
import re
import statistics
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Callable, Iterable, Mapping

__all__ = [
    "RuntimeConfig",
    "ContractVerifier",
    "FaultEvent",
    "HealthAndFaultMachine",
    "TurnAuditMachine",
    "SUBSYSTEMS",
    "CHANNELS",
    "LATENCY_STAGES",
    "PHASES",
]


# --------------------------------------------------------------------------- #
# 1. RuntimeConfig
# --------------------------------------------------------------------------- #

# field -> (kind, low, high); bounds are inclusive.
_BOUNDS: dict[str, tuple[type, float, float]] = {
    "chunk_min_chars": (int, 1, 120),
    "chunk_max_words": (int, 2, 80),
    "max_hotwords": (int, 0, 100),
    "stt_low_conf_threshold": (float, 0.0, 1.0),
    "browser_endpoint_ms": (int, 150, 2000),
    "echo_tail_ms": (float, 0.0, 1000.0),
    "sla_stt_ms": (float, 50.0, 5000.0),
    "sla_ttft_ms": (float, 50.0, 5000.0),
    "sla_tts_ms": (float, 20.0, 5000.0),
    "sla_ttfa_ms": (float, 100.0, 10000.0),
}
_TOOL_PREAMBLE_POLICIES = ("allow", "suppress")
# A chunk can never need more characters than its word cap can plausibly hold.
_MAX_CHARS_PER_WORD = 20


def _check_number(name: str, value: Any, kind: type, low: float, high: float) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{name}: expected {kind.__name__}, got bool {value!r}")
    if kind is int:
        if not isinstance(value, int):
            raise ValueError(f"{name}: expected int, got {type(value).__name__} {value!r}")
    else:
        if not isinstance(value, (int, float)):
            raise ValueError(f"{name}: expected number, got {type(value).__name__} {value!r}")
        if not math.isfinite(value):
            raise ValueError(f"{name}: must be finite, got {value!r}")
    if not (low <= value <= high):
        raise ValueError(f"{name}: {value!r} is outside the allowed range {low}..{high}")


@dataclass
class RuntimeConfig:
    chunk_min_chars: int = 14
    chunk_max_words: int = 18
    max_hotwords: int = 30
    stt_low_conf_threshold: float = 0.45
    browser_endpoint_ms: int = 950
    echo_tail_ms: float = 220.0
    sla_stt_ms: float = 350.0
    sla_ttft_ms: float = 300.0
    sla_tts_ms: float = 250.0
    sla_ttfa_ms: float = 600.0
    tool_preamble_policy: str = "allow"

    def __post_init__(self) -> None:
        # Not a dataclass field: stays out of to_dict(), replace() and equality.
        self._lock = threading.RLock()
        self.validate()

    def validate(self) -> None:
        """Raise ValueError naming the offending field and the reason."""
        with self._lock:
            for name, (kind, low, high) in _BOUNDS.items():
                _check_number(name, getattr(self, name), kind, low, high)
            policy = self.tool_preamble_policy
            if policy not in _TOOL_PREAMBLE_POLICIES:
                raise ValueError(
                    f"tool_preamble_policy: {policy!r} is not one of {list(_TOOL_PREAMBLE_POLICIES)}"
                )
            # Cross-field invariants.
            cap = self.chunk_max_words * _MAX_CHARS_PER_WORD
            if self.chunk_min_chars > cap:
                raise ValueError(
                    f"chunk_min_chars: {self.chunk_min_chars} exceeds chunk_max_words * "
                    f"{_MAX_CHARS_PER_WORD} = {cap}, so no chunk could ever satisfy both"
                )
            for part in ("sla_ttft_ms", "sla_tts_ms"):
                if self.sla_ttfa_ms < getattr(self, part):
                    raise ValueError(
                        f"sla_ttfa_ms: {self.sla_ttfa_ms} is below {part}={getattr(self, part)}; "
                        "time-to-first-audio includes that stage"
                    )

    def to_dict(self) -> dict:
        with self._lock:
            return asdict(self)

    def patch(self, updates: dict) -> dict:
        """Atomically apply `updates`. Nothing is mutated unless every key and value is valid."""
        if not isinstance(updates, Mapping):
            raise ValueError(f"patch: expected a dict of updates, got {type(updates).__name__}")
        known = {f.name for f in fields(self)}
        unknown = sorted(str(k) for k in updates if k not in known)
        if unknown:
            raise ValueError(f"patch: unknown config key(s) {unknown}; known keys are {sorted(known)}")
        with self._lock:
            coerced = {}
            for name, value in updates.items():
                # JSON has one number type: let 220 stand in for 220.0 on float fields.
                if (
                    name in _BOUNDS
                    and _BOUNDS[name][0] is float
                    and isinstance(value, int)
                    and not isinstance(value, bool)
                ):
                    value = float(value)
                coerced[name] = value
            replace(self, **coerced)  # validates the candidate; raises before any mutation
            for name, value in coerced.items():
                setattr(self, name, value)
            return asdict(self)


# --------------------------------------------------------------------------- #
# 2. ContractVerifier
# --------------------------------------------------------------------------- #


class ContractVerifier:
    """Verifies the duck-typed runtime collaborators once, loudly, at startup."""

    REQUIRED: dict[str, tuple[str, ...]] = {
        "memory": (
            "snapshot",
            "add_turn",
            "update_people",
            "update_objects",
            "upsert_guest",
            "enroll_active_person",
        ),
        "turn_controller": (
            "begin_listening",
            "end_listening",
            "begin_speaking",
            "end_speaking",
            "fail",
            "recover",
        ),
        "pronunciation": ("all", "apply", "set", "clear"),
    }

    @staticmethod
    def _missing(obj: Any, names: Iterable[str]) -> list[str]:
        missing = []
        for name in names:
            try:
                attr = getattr(obj, name)
            except Exception:
                attr = None
            if not callable(attr):
                missing.append(name)
        return missing

    @classmethod
    def verify_runtime(cls, memory: Any, tc: Any, pron: Any, has_tts: bool) -> dict:
        checks = []
        for component, obj in (("memory", memory), ("turn_controller", tc), ("pronunciation", pron)):
            required = cls.REQUIRED[component]
            check: dict[str, Any] = {"component": component}
            if component == "pronunciation" and obj is None and not has_tts:
                # Pronunciation only feeds TTS. Recorded as an explicit waiver, not skipped.
                check.update(ok=True, missing=[], waived="no TTS backend, pronunciation not required")
            elif obj is None:
                check.update(ok=False, missing=list(required), detail="component is None")
            else:
                missing = cls._missing(obj, required)
                check.update(ok=not missing, missing=missing)
            checks.append(check)
        return {"ok": all(c["ok"] for c in checks), "has_tts": bool(has_tts), "checks": checks}


# --------------------------------------------------------------------------- #
# 3. HealthAndFaultMachine
# --------------------------------------------------------------------------- #

SUBSYSTEMS = ("camera", "llm", "stt", "tts", "memory", "turn_controller")
# Cross-cutting fault channels. They can degrade the overall status but never take it "down".
CHANNELS = ("performance", "turn_audit")
LATENCY_STAGES = ("stt", "ttft", "tts", "ttfa")

HEALTHY, DEGRADED, DOWN, UNKNOWN = "HEALTHY", "DEGRADED", "DOWN", "UNKNOWN"

_FAULT_BUFFER = 100
_DOWN_AFTER = 3
_LATENCY_WINDOW = 20
_BREACH_LOOKBACK = 5
_BREACH_COUNT = 3


@dataclass(frozen=True)
class FaultEvent:
    seq: int
    ts: float
    subsystem: str
    code: str
    message: str
    severe: bool = False
    context: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class HealthAndFaultMachine:
    def __init__(self, *, sla_cooldown_s: float = 30.0, clock: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.RLock()
        self._clock = clock
        self._sla_cooldown_s = float(sla_cooldown_s)
        self._state = {
            name: {"state": UNKNOWN, "consecutive_failures": 0, "last_error": None, "detail": ""}
            for name in SUBSYSTEMS + CHANNELS
        }
        self._faults: deque[FaultEvent] = deque(maxlen=_FAULT_BUFFER)
        self._fault_seq = 0
        self._latency: dict[str, deque[tuple[float, bool]]] = {
            stage: deque(maxlen=_LATENCY_WINDOW) for stage in LATENCY_STAGES
        }
        self._budget: dict[str, float | None] = {stage: None for stage in LATENCY_STAGES}
        self._last_breach_fault: dict[str, float | None] = {stage: None for stage in LATENCY_STAGES}

    def _entry(self, subsystem: str) -> dict:
        try:
            return self._state[subsystem]
        except (KeyError, TypeError):
            raise ValueError(
                f"unknown subsystem {subsystem!r}; expected one of {list(SUBSYSTEMS + CHANNELS)}"
            ) from None

    def report_ok(self, subsystem: str, detail: str = "") -> None:
        with self._lock:
            entry = self._entry(subsystem)
            entry["state"] = HEALTHY
            entry["consecutive_failures"] = 0
            entry["detail"] = detail

    def report_fault(
        self,
        subsystem: str,
        code: str,
        message: str,
        *,
        severe: bool = False,
        context: dict | None = None,
    ) -> None:
        with self._lock:
            entry = self._entry(subsystem)
            entry["consecutive_failures"] += 1
            # DOWN is sticky until report_ok: a mild fault after a severe one is not an improvement.
            if severe or entry["consecutive_failures"] >= _DOWN_AFTER or entry["state"] == DOWN:
                entry["state"] = DOWN
            else:
                entry["state"] = DEGRADED
            entry["last_error"] = {"code": code, "message": message}
            self._fault_seq += 1
            self._faults.append(
                FaultEvent(
                    seq=self._fault_seq,
                    ts=time.time(),
                    subsystem=subsystem,
                    code=code,
                    message=message,
                    severe=bool(severe),
                    context=dict(context or {}),
                )
            )

    def state(self, subsystem: str) -> str:
        with self._lock:
            return self._entry(subsystem)["state"]

    def _breached_recent(self, stage: str) -> bool:
        recent = list(self._latency[stage])[-_BREACH_LOOKBACK:]
        return sum(1 for _, breached in recent if breached) >= _BREACH_COUNT

    def record_latency(self, stage: str, ms: float, budget_ms: float) -> bool:
        """Record one sample. Returns True if within budget, False if it breached."""
        if stage not in LATENCY_STAGES:
            raise ValueError(f"unknown latency stage {stage!r}; expected one of {list(LATENCY_STAGES)}")
        for label, value in (("ms", ms), ("budget_ms", budget_ms)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{label}: expected a finite number, got {value!r}")
        if ms < 0:
            raise ValueError(f"ms: latency cannot be negative, got {ms!r}")
        if budget_ms <= 0:
            raise ValueError(f"budget_ms: budget must be positive, got {budget_ms!r}")
        with self._lock:
            within = ms <= budget_ms
            self._latency[stage].append((float(ms), not within))
            self._budget[stage] = float(budget_ms)
            if self._breached_recent(stage):
                now = self._clock()
                last = self._last_breach_fault[stage]
                if last is None or now - last >= self._sla_cooldown_s:
                    self._last_breach_fault[stage] = now
                    recent = [round(s, 1) for s, _ in list(self._latency[stage])[-_BREACH_LOOKBACK:]]
                    self.report_fault(
                        "performance",
                        "SLA_BREACH",
                        f"{stage} latency over its {budget_ms:g} ms budget in at least "
                        f"{_BREACH_COUNT} of the last {_BREACH_LOOKBACK} samples (latest {ms:g} ms)",
                        context={"stage": stage, "budget_ms": float(budget_ms), "recent_ms": recent},
                    )
            elif self._state["performance"]["state"] in (DEGRADED, DOWN) and not any(
                self._breached_recent(s) for s in LATENCY_STAGES
            ):
                self.report_ok("performance", "latency back within budget")
            return within

    def faults(self) -> list[dict]:
        with self._lock:
            return [f.to_dict() for f in self._faults]

    def snapshot(self, max_faults: int = 20) -> dict:
        with self._lock:
            def view(name: str) -> dict:
                e = self._state[name]
                return {
                    "state": e["state"],
                    "consecutive_failures": e["consecutive_failures"],
                    "last_error": dict(e["last_error"]) if e["last_error"] else None,
                    "detail": e["detail"],
                }

            subsystems = {name: view(name) for name in SUBSYSTEMS}
            channels = {name: view(name) for name in CHANNELS}
            if any(s["state"] == DOWN for s in subsystems.values()):
                status = "down"
            elif any(s["state"] == DEGRADED for s in subsystems.values()) or any(
                c["state"] in (DEGRADED, DOWN) for c in channels.values()
            ):
                status = "degraded"
            else:
                status = "healthy"
            latency = {}
            for stage in LATENCY_STAGES:
                samples = [s for s, _ in self._latency[stage]]
                latency[stage] = {
                    "count": len(samples),
                    "p50_ms": statistics.median(samples) if samples else None,
                    "max_ms": max(samples) if samples else None,
                    "budget_ms": self._budget[stage],
                    "breached_recent": self._breached_recent(stage),
                }
            faults = [f.to_dict() for f in self._faults]
            return {
                "status": status,
                # UNKNOWN does not degrade the status, so name what has never reported in.
                "unverified": [n for n, s in subsystems.items() if s["state"] == UNKNOWN],
                "subsystems": subsystems,
                "channels": channels,
                "latency": latency,
                "fault_count": self._fault_seq,
                "faults": faults[-max_faults:] if max_faults > 0 else [],
            }


# --------------------------------------------------------------------------- #
# 4. TurnAuditMachine
# --------------------------------------------------------------------------- #

IDLE, LISTENING, DECIDING, TOOL_RUNNING, SPEAKING, ERROR = (
    "IDLE",
    "LISTENING",
    "DECIDING",
    "TOOL_RUNNING",
    "SPEAKING",
    "ERROR",
)
PHASES = (IDLE, LISTENING, DECIDING, TOOL_RUNNING, SPEAKING, ERROR)

# Any phase may also enter ERROR; ERROR may only return to IDLE.
DEFAULT_TRANSITIONS: dict[str, frozenset[str]] = {
    IDLE: frozenset({LISTENING}),
    LISTENING: frozenset({DECIDING, IDLE}),          # IDLE: nothing usable was heard
    DECIDING: frozenset({TOOL_RUNNING, SPEAKING, IDLE}),  # SPEAKING: no-tool turn; IDLE: silent turn
    TOOL_RUNNING: frozenset({SPEAKING, DECIDING, IDLE}),  # DECIDING: another tool round
    SPEAKING: frozenset({IDLE}),
    ERROR: frozenset({IDLE}),
}

_ADV = r"(?:(?:just|now|already|also|all|successfully)\s+)*"
# Verbs that assert a durable write when used in the first person.
_MUT = r"(?:saved|stored|enrolled|registered|recorded|memori[sz]ed|noted|logged)"
# Subset safe to read as a claim in the passive ("your concern is noted" is just an acknowledgement).
_MUT_PASSIVE = r"(?:saved|stored|enrolled|registered|recorded|memori[sz]ed)"
_SUBJ = r"\b(?:i|we)"

_CLAIM_PATTERNS = tuple(
    re.compile(p)
    for p in (
        # "I saved ...", "I've just stored ...", "we have now enrolled ..."
        rf"{_SUBJ}(?:'ve|\s+have)?\s+{_ADV}{_MUT}\b",
        # perfect only, simple past is ordinary recall ("I remembered you like tea")
        rf"{_SUBJ}(?:'ve|\s+have)\s+{_ADV}(?:remembered|added|updated)\b",
        rf"{_SUBJ}(?:'ve|\s+have)?\s+{_ADV}(?:made|taken)\s+a\s+note\b",
        rf"{_SUBJ}(?:'ve|\s+have)?\s+{_ADV}committed\s+\w+\s+to\s+memory\b",
        # promises of persistence
        rf"{_SUBJ}(?:'ll|\s+will|\s+shall)\s+{_ADV}(?:remember|make\s+a\s+note|keep\s+\w+\s+in\s+mind)\b",
        # "your face is now enrolled", "that's saved", "it has been stored"
        rf"(?:\b(?:is|are|was|were|been)|'s|'re)\s+{_ADV}{_MUT_PASSIVE}\b(?!\s+by\b)",
        # elliptical: "Saved.", "Done, saved.", "Face enrolled."
        rf"(?:^|,\s*|\b(?:face|name|pronunciation|preference|profile|setting|detail)s?\s+)"
        rf"{_ADV}{_MUT_PASSIVE}\b(?!\s+by\b)",
    )
)
_CLAUSE_NEGATION = re.compile(r"\b(?:not|never|nothing|cannot|unable|fail(?:ed|s|ure)?)\b|n't\b")
_HYPOTHETICAL_LEAD = re.compile(r"\b(?:if|once|when|after|before|until|unless|whether)\s*$")
_CLAUSE = re.compile(r"[^.!?;]+[.!?;]*")
_CONTRAST = re.compile(r",?\s+\b(?:but|however|although|though)\b")

_SUCCESS_CUE = re.compile(
    r"\b(?:done|all\s+set|sorted|successfully|success|(?:it|that)\s+worked|completed|finished|there\s+you\s+go)\b"
)
_FAILURE_CUE = re.compile(
    r"\b(?:not|never|nothing|cannot|unable|fail(?:ed|s|ure)?|errors?|problems?|issues?|sorry|"
    r"apolog\w+|unfortunately|wrong|trouble|oops|try\s+again|retry)\b|n't\b"
)


def _normalise(text: Any) -> str:
    return str(text or "").replace("’", "'").replace("‘", "'").lower().strip()


def _mutation_claim(say: str) -> str | None:
    """Return the matched phrase if `say` affirmatively claims a durable state change."""
    text = _CONTRAST.sub(";", _normalise(say))
    for m in _CLAUSE.finditer(text):
        clause = m.group(0).strip()
        if not clause or clause.endswith("?") or _CLAUSE_NEGATION.search(clause):
            continue
        for pattern in _CLAIM_PATTERNS:
            hit = pattern.search(clause)
            if hit and not _HYPOTHETICAL_LEAD.search(clause[: hit.start()]):
                return hit.group(0).strip(" ,")
    return None


def _tool_ok(tool: Any) -> Any:
    """`ok` flag of a tool record, top-level or nested under result/output. None if absent."""
    if not isinstance(tool, Mapping):
        return None
    if "ok" in tool:
        return tool["ok"]
    for key in ("result", "output"):
        inner = tool.get(key)
        if isinstance(inner, Mapping) and "ok" in inner:
            return inner["ok"]
    return None


class TurnAuditMachine:
    def __init__(
        self,
        health: HealthAndFaultMachine | None = None,
        *,
        transitions: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._health = health
        table = DEFAULT_TRANSITIONS if transitions is None else transitions
        self._transitions = {src: frozenset(dsts) for src, dsts in table.items()}
        bad = (set(self._transitions) | {d for ds in self._transitions.values() for d in ds}) - set(PHASES)
        if bad:
            raise ValueError(f"transitions: unknown phase(s) {sorted(bad)}; expected {list(PHASES)}")
        self._phase = IDLE
        self._history: deque[dict] = deque(maxlen=50)
        self._violations: deque[dict] = deque(maxlen=50)

    @property
    def phase(self) -> str:
        with self._lock:
            return self._phase

    def can_transition(self, to: str) -> bool:
        with self._lock:
            return to == self._phase or to == ERROR or to in self._transitions.get(self._phase, ())

    def transition(self, to: str, reason: str = "") -> bool:
        """Move to `to`. Returns True if legal.

        An illegal move is recorded (to health if attached, always to `violations`) and returns
        False, but the machine still adopts `to`: it mirrors what the runtime actually did, so one
        missed event cannot make every later transition look illegal.
        """
        if to not in PHASES:
            raise ValueError(f"unknown phase {to!r}; expected one of {list(PHASES)}")
        with self._lock:
            src = self._phase
            legal = self.can_transition(to)
            self._phase = to
            self._history.append({"from": src, "to": to, "legal": legal, "reason": reason, "ts": time.time()})
            if not legal:
                violation = {"from": src, "to": to, "reason": reason}
                self._violations.append(violation)
                if self._health is not None:
                    self._health.report_fault(
                        "turn_controller",
                        "ILLEGAL_TRANSITION",
                        f"illegal turn phase transition {src} -> {to}",
                        context=violation,
                    )
            return legal

    def history(self) -> list[dict]:
        with self._lock:
            return list(self._history)

    def violations(self) -> list[dict]:
        with self._lock:
            return list(self._violations)

    def audit_turn(
        self,
        heard: str,
        say: str,
        tools_called: list[dict],
        health: HealthAndFaultMachine | None = None,
    ) -> list[dict]:
        """Structural integrity check of one finished turn. Returns the findings (empty if clean)."""
        health = health if health is not None else self._health
        tools = list(tools_called or [])
        text = _normalise(say)
        findings: list[dict] = []

        if not text:
            if self.phase != ERROR:
                findings.append(
                    {
                        "code": "EMPTY_REPLY",
                        "message": "turn completed without an error but produced no reply text",
                        "evidence": {"heard": str(heard or "")[:200], "tools": len(tools)},
                    }
                )
        else:
            claim = _mutation_claim(text)
            if not tools and claim:
                findings.append(
                    {
                        "code": "UNCOMMITTED_CLAIM",
                        "message": f"reply claims a saved change ({claim!r}) but no tool was called",
                        "evidence": {"claim": claim, "say": str(say)[:200]},
                    }
                )
            failed = [
                str(t.get("name", "?")) if isinstance(t, Mapping) else "?"
                for t in tools
                if _tool_ok(t) is False
            ]
            if failed and not _FAILURE_CUE.search(text):
                cue = claim or (_SUCCESS_CUE.search(text) or [None])[0]
                if cue:
                    findings.append(
                        {
                            "code": "FALSE_TOOL_SUCCESS",
                            "message": f"tool(s) {failed} returned ok=False but the reply claims success ({cue!r})",
                            "evidence": {"failed_tools": failed, "claim": cue, "say": str(say)[:200]},
                        }
                    )

        if health is not None:
            if findings:
                for f in findings:
                    health.report_fault("turn_audit", f["code"], f["message"], context=f["evidence"])
            else:
                health.report_ok("turn_audit", "last turn clean")
        return findings
