import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from robin_machines import (  # noqa: E402
    ContractVerifier,
    HealthAndFaultMachine,
    RuntimeConfig,
    TurnAuditMachine,
)


def _obj(*methods):
    """Plain object exposing exactly the named callables."""
    return type("Fake", (), {m: (lambda self, *a, **k: None) for m in methods})()


MEMORY = ("snapshot", "add_turn", "update_people", "update_objects", "upsert_guest", "enroll_active_person")
TC = ("begin_listening", "end_listening", "begin_speaking", "end_speaking", "fail", "recover")
PRON = ("all", "apply", "set", "clear")


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class RuntimeConfigTests(unittest.TestCase):
    def test_defaults_are_valid(self):
        cfg = RuntimeConfig()
        cfg.validate()
        d = cfg.to_dict()
        self.assertEqual(d["chunk_min_chars"], 14)
        self.assertEqual(d["sla_ttfa_ms"], 600.0)
        self.assertEqual(d["tool_preamble_policy"], "allow")
        self.assertEqual(len(d), 11)
        self.assertNotIn("_lock", d)

    def test_every_bound_is_enforced_and_names_the_field(self):
        cases = {
            "chunk_min_chars": (0, 121),
            "chunk_max_words": (1, 81),
            "max_hotwords": (-1, 101),
            "stt_low_conf_threshold": (-0.01, 1.01),
            "browser_endpoint_ms": (149, 2001),
            "echo_tail_ms": (-1.0, 1000.5),
            "sla_stt_ms": (49.0, 5001.0),
            "sla_ttft_ms": (49.0, 5001.0),
            "sla_tts_ms": (19.0, 5001.0),
            "sla_ttfa_ms": (99.0, 10001.0),
        }
        for name, bad_values in cases.items():
            for bad in bad_values:
                with self.subTest(field=name, value=bad):
                    with self.assertRaises(ValueError) as ctx:
                        RuntimeConfig().patch({name: bad})
                    self.assertIn(name, str(ctx.exception))

    def test_bound_edges_are_accepted(self):
        cfg = RuntimeConfig()
        cfg.patch({"chunk_min_chars": 1, "chunk_max_words": 80, "max_hotwords": 0})
        cfg.patch({"stt_low_conf_threshold": 1.0, "browser_endpoint_ms": 2000, "echo_tail_ms": 0})
        self.assertEqual(cfg.max_hotwords, 0)
        self.assertIsInstance(cfg.echo_tail_ms, float)

    def test_wrong_types_rejected(self):
        for updates in (
            {"chunk_min_chars": 14.5},
            {"chunk_min_chars": "14"},
            {"max_hotwords": True},
            {"echo_tail_ms": "fast"},
            {"sla_stt_ms": float("nan")},
            {"tool_preamble_policy": "maybe"},
        ):
            with self.subTest(updates=updates):
                with self.assertRaises(ValueError) as ctx:
                    RuntimeConfig().patch(updates)
                self.assertIn(next(iter(updates)), str(ctx.exception))

    def test_cross_field_invariants(self):
        with self.assertRaises(ValueError) as ctx:
            RuntimeConfig(chunk_min_chars=100, chunk_max_words=4)
        self.assertIn("chunk_min_chars", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            RuntimeConfig().patch({"sla_ttfa_ms": 200.0})  # below sla_ttft_ms=300
        self.assertIn("sla_ttfa_ms", str(ctx.exception))

    def test_validate_catches_direct_mutation(self):
        cfg = RuntimeConfig()
        cfg.chunk_max_words = 999
        with self.assertRaises(ValueError) as ctx:
            cfg.validate()
        self.assertIn("chunk_max_words", str(ctx.exception))

    def test_unknown_key_rejected_without_mutation(self):
        cfg = RuntimeConfig()
        before = cfg.to_dict()
        with self.assertRaises(ValueError) as ctx:
            cfg.patch({"chunk_min_chars": 20, "chunk_min_char": 5})
        self.assertIn("chunk_min_char", str(ctx.exception))
        self.assertEqual(cfg.to_dict(), before)

    def test_partial_invalid_patch_rolls_back_everything(self):
        cfg = RuntimeConfig()
        before = cfg.to_dict()
        with self.assertRaises(ValueError):
            cfg.patch({"chunk_min_chars": 20, "max_hotwords": 50, "echo_tail_ms": 99999.0})
        self.assertEqual(cfg.to_dict(), before)

    def test_valid_patch_returns_updated_dict(self):
        cfg = RuntimeConfig()
        out = cfg.patch({"tool_preamble_policy": "suppress", "sla_tts_ms": 180})
        self.assertEqual(out["tool_preamble_policy"], "suppress")
        self.assertEqual(out["sla_tts_ms"], 180.0)
        self.assertEqual(out, cfg.to_dict())

    def test_concurrent_patches_never_leave_an_invalid_config(self):
        cfg = RuntimeConfig()
        errors = []

        def worker(i):
            for j in range(200):
                try:
                    # Pairs that are only valid together; half of the patches are invalid.
                    if (i + j) % 2:
                        cfg.patch({"chunk_min_chars": 100, "chunk_max_words": 40})
                    else:
                        cfg.patch({"chunk_min_chars": 10, "chunk_max_words": 2})
                    cfg.patch({"chunk_max_words": 1000})
                except ValueError:
                    pass
                try:
                    cfg.validate()
                except ValueError as e:  # pragma: no cover - only on a real race
                    errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])


class ContractVerifierTests(unittest.TestCase):
    def test_complete_runtime_passes(self):
        out = ContractVerifier.verify_runtime(_obj(*MEMORY), _obj(*TC), _obj(*PRON), True)
        self.assertTrue(out["ok"])
        self.assertEqual([c["component"] for c in out["checks"]], ["memory", "turn_controller", "pronunciation"])
        self.assertTrue(all(c["ok"] and c["missing"] == [] for c in out["checks"]))

    def test_missing_upsert_guest_fails_loud_and_is_named(self):
        memory = _obj(*(m for m in MEMORY if m != "upsert_guest"))
        self.assertFalse(hasattr(memory, "upsert_guest"))  # the exact bug the demo hid behind hasattr
        out = ContractVerifier.verify_runtime(memory, _obj(*TC), _obj(*PRON), True)
        self.assertFalse(out["ok"])
        by_name = {c["component"]: c for c in out["checks"]}
        self.assertFalse(by_name["memory"]["ok"])
        self.assertEqual(by_name["memory"]["missing"], ["upsert_guest"])
        self.assertTrue(by_name["turn_controller"]["ok"])
        self.assertTrue(by_name["pronunciation"]["ok"])

    def test_non_callable_attribute_counts_as_missing(self):
        tc = _obj(*TC)
        tc.recover = "not a method"
        out = ContractVerifier.verify_runtime(_obj(*MEMORY), tc, _obj(*PRON), True)
        self.assertFalse(out["ok"])
        self.assertEqual(out["checks"][1]["missing"], ["recover"])

    def test_none_component_lists_every_method(self):
        out = ContractVerifier.verify_runtime(None, _obj(*TC), _obj(*PRON), True)
        self.assertFalse(out["ok"])
        self.assertEqual(out["checks"][0]["missing"], list(MEMORY))

    def test_pronunciation_none_is_failure_with_tts_and_explicit_waiver_without(self):
        with_tts = ContractVerifier.verify_runtime(_obj(*MEMORY), _obj(*TC), None, True)
        self.assertFalse(with_tts["ok"])
        self.assertEqual(with_tts["checks"][2]["missing"], list(PRON))
        without = ContractVerifier.verify_runtime(_obj(*MEMORY), _obj(*TC), None, False)
        self.assertTrue(without["ok"])
        self.assertIn("waived", without["checks"][2])

    def test_broken_pronunciation_still_fails_without_tts(self):
        out = ContractVerifier.verify_runtime(_obj(*MEMORY), _obj(*TC), _obj("all", "apply"), False)
        self.assertFalse(out["ok"])
        self.assertEqual(out["checks"][2]["missing"], ["set", "clear"])


class HealthAndFaultMachineTests(unittest.TestCase):
    def test_full_state_cycle(self):
        h = HealthAndFaultMachine()
        self.assertEqual(h.state("stt"), "UNKNOWN")
        self.assertEqual(h.snapshot()["status"], "healthy")
        self.assertIn("stt", h.snapshot()["unverified"])

        h.report_ok("stt", "warm")
        self.assertEqual(h.state("stt"), "HEALTHY")

        h.report_fault("stt", "TIMEOUT", "no reply in 2 s")
        self.assertEqual(h.state("stt"), "DEGRADED")
        self.assertEqual(h.snapshot()["status"], "degraded")

        h.report_fault("stt", "TIMEOUT", "no reply in 2 s")
        self.assertEqual(h.state("stt"), "DEGRADED")
        h.report_fault("stt", "TIMEOUT", "no reply in 2 s")
        self.assertEqual(h.state("stt"), "DOWN")
        snap = h.snapshot()
        self.assertEqual(snap["status"], "down")
        self.assertEqual(snap["subsystems"]["stt"]["consecutive_failures"], 3)
        self.assertEqual(snap["subsystems"]["stt"]["last_error"], {"code": "TIMEOUT", "message": "no reply in 2 s"})

        h.report_ok("stt")
        snap = h.snapshot()
        self.assertEqual(snap["subsystems"]["stt"]["state"], "HEALTHY")
        self.assertEqual(snap["subsystems"]["stt"]["consecutive_failures"], 0)
        self.assertEqual(snap["status"], "healthy")
        self.assertNotIn("stt", snap["unverified"])

    def test_severe_fault_goes_straight_down_and_stays_down(self):
        h = HealthAndFaultMachine()
        h.report_fault("camera", "DEVICE_LOST", "usb gone", severe=True, context={"index": 0})
        self.assertEqual(h.state("camera"), "DOWN")
        h.report_fault("camera", "FRAME_DROP", "one frame")
        self.assertEqual(h.state("camera"), "DOWN")
        event = h.faults()[0]
        self.assertTrue(event["severe"])
        self.assertEqual(event["context"], {"index": 0})
        self.assertEqual(event["subsystem"], "camera")

    def test_unknown_subsystem_is_rejected(self):
        h = HealthAndFaultMachine()
        with self.assertRaises(ValueError):
            h.report_fault("sst", "X", "typo")
        with self.assertRaises(ValueError):
            h.report_ok("sst")

    def test_fault_ring_buffer_is_bounded(self):
        h = HealthAndFaultMachine()
        for i in range(250):
            h.report_fault("llm", "E", f"fault {i}")
        faults = h.faults()
        self.assertEqual(len(faults), 100)
        self.assertEqual(faults[0]["message"], "fault 150")
        self.assertEqual(faults[-1]["message"], "fault 249")
        snap = h.snapshot()
        self.assertEqual(snap["fault_count"], 250)
        self.assertEqual(len(snap["faults"]), 20)
        self.assertEqual(snap["faults"][-1]["message"], "fault 249")

    def test_latency_stats(self):
        h = HealthAndFaultMachine()
        self.assertTrue(h.record_latency("stt", 100, 350))
        self.assertTrue(h.record_latency("stt", 350, 350))
        self.assertFalse(h.record_latency("stt", 351, 350))
        stt = h.snapshot()["latency"]["stt"]
        self.assertEqual(stt, {"count": 3, "p50_ms": 350.0, "max_ms": 351.0, "budget_ms": 350.0, "breached_recent": False})
        empty = h.snapshot()["latency"]["tts"]
        self.assertEqual(empty["count"], 0)
        self.assertIsNone(empty["p50_ms"])
        for _ in range(40):
            h.record_latency("ttft", 10, 300)
        self.assertEqual(h.snapshot()["latency"]["ttft"]["count"], 20)

    def test_record_latency_rejects_bad_input(self):
        h = HealthAndFaultMachine()
        for args in (("asr", 1, 1), ("stt", -1, 100), ("stt", float("nan"), 100), ("stt", 10, 0)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    h.record_latency(*args)

    def test_watchdog_flags_3x_throttling_once_per_cooldown_and_recovers(self):
        clock = FakeClock()
        h = HealthAndFaultMachine(sla_cooldown_s=30.0, clock=clock)
        for _ in range(5):
            self.assertTrue(h.record_latency("ttft", 250, 300))
        self.assertEqual(h.faults(), [])

        # Thermal throttle: everything takes 3x as long.
        self.assertFalse(h.record_latency("ttft", 750, 300))
        self.assertFalse(h.record_latency("ttft", 750, 300))
        self.assertEqual(h.faults(), [])  # two breaches are not yet a pattern
        self.assertFalse(h.record_latency("ttft", 750, 300))
        faults = h.faults()
        self.assertEqual(len(faults), 1)
        self.assertEqual((faults[0]["subsystem"], faults[0]["code"]), ("performance", "SLA_BREACH"))
        self.assertEqual(faults[0]["context"]["stage"], "ttft")
        snap = h.snapshot()
        self.assertEqual(snap["status"], "degraded")
        self.assertTrue(snap["latency"]["ttft"]["breached_recent"])
        self.assertEqual(snap["channels"]["performance"]["state"], "DEGRADED")

        for _ in range(10):  # still throttled, inside the cooldown: no fault spam
            h.record_latency("ttft", 750, 300)
        self.assertEqual(len(h.faults()), 1)

        clock.t = 31.0
        h.record_latency("ttft", 750, 300)
        self.assertEqual(len(h.faults()), 2)

        for _ in range(3):  # cooled down: breaches fall to 2 of the last 5
            h.record_latency("ttft", 250, 300)
        snap = h.snapshot()
        self.assertFalse(snap["latency"]["ttft"]["breached_recent"])
        self.assertEqual(snap["channels"]["performance"]["state"], "HEALTHY")
        self.assertEqual(snap["status"], "healthy")

    def test_cooldown_is_per_stage(self):
        h = HealthAndFaultMachine(clock=FakeClock())
        for stage in ("stt", "tts"):
            for _ in range(3):
                h.record_latency(stage, 900, 300)
        self.assertEqual([f["context"]["stage"] for f in h.faults()], ["stt", "tts"])

    def test_isolated_spikes_do_not_trip_the_watchdog(self):
        h = HealthAndFaultMachine(clock=FakeClock())
        for ms in (900, 100, 100, 900, 100, 100, 900, 100, 100):
            h.record_latency("ttfa", ms, 600)
        self.assertEqual(h.faults(), [])

    def test_concurrent_reports_are_all_counted(self):
        h = HealthAndFaultMachine()

        def worker():
            for _ in range(500):
                h.report_fault("llm", "E", "x")
                h.record_latency("stt", 10, 100)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        snap = h.snapshot()
        self.assertEqual(snap["fault_count"], 4000)
        self.assertEqual(snap["subsystems"]["llm"]["consecutive_failures"], 4000)
        self.assertEqual(len(h.faults()), 100)


class TurnPhaseTests(unittest.TestCase):
    def test_full_legal_turn(self):
        h = HealthAndFaultMachine()
        m = TurnAuditMachine(h)
        self.assertEqual(m.phase, "IDLE")
        for phase in ("LISTENING", "DECIDING", "TOOL_RUNNING", "SPEAKING", "IDLE"):
            self.assertTrue(m.transition(phase), phase)
        self.assertEqual(m.phase, "IDLE")
        self.assertEqual(h.faults(), [])
        self.assertEqual(m.violations(), [])

    def test_no_tool_turn_and_error_recovery_are_legal(self):
        m = TurnAuditMachine()
        for phase in ("LISTENING", "DECIDING", "SPEAKING", "IDLE", "LISTENING", "ERROR", "IDLE"):
            self.assertTrue(m.transition(phase), phase)
        self.assertEqual(m.violations(), [])

    def test_illegal_transition_is_reported_to_health(self):
        h = HealthAndFaultMachine()
        m = TurnAuditMachine(h)
        self.assertFalse(m.can_transition("TOOL_RUNNING"))
        self.assertFalse(m.transition("TOOL_RUNNING", reason="tool fired with no turn open"))
        fault = h.faults()[0]
        self.assertEqual((fault["subsystem"], fault["code"]), ("turn_controller", "ILLEGAL_TRANSITION"))
        self.assertEqual(fault["context"]["from"], "IDLE")
        self.assertEqual(fault["context"]["to"], "TOOL_RUNNING")
        self.assertEqual(h.state("turn_controller"), "DEGRADED")
        # The machine follows reality, so the next real step is judged from where the runtime is.
        self.assertEqual(m.phase, "TOOL_RUNNING")
        self.assertTrue(m.transition("SPEAKING"))
        self.assertEqual(len(h.faults()), 1)

    def test_error_must_return_to_idle(self):
        m = TurnAuditMachine()
        m.transition("LISTENING")
        m.transition("ERROR")
        self.assertFalse(m.transition("SPEAKING"))
        self.assertEqual(m.violations(), [{"from": "ERROR", "to": "SPEAKING", "reason": ""}])

    def test_illegal_transition_without_health_is_still_kept(self):
        m = TurnAuditMachine()
        self.assertFalse(m.transition("SPEAKING"))
        self.assertEqual(len(m.violations()), 1)
        self.assertFalse(m.history()[-1]["legal"])

    def test_unknown_phase_raises(self):
        with self.assertRaises(ValueError):
            TurnAuditMachine().transition("THINKING")

    def test_custom_transition_table(self):
        m = TurnAuditMachine(transitions={"IDLE": ["LISTENING", "SPEAKING"], "SPEAKING": ["IDLE"]})
        self.assertTrue(m.transition("SPEAKING"))
        with self.assertRaises(ValueError):
            TurnAuditMachine(transitions={"IDLE": ["DREAMING"]})


class TurnAuditTests(unittest.TestCase):
    def codes(self, say, tools=(), heard="hello"):
        return [f["code"] for f in TurnAuditMachine().audit_turn(heard, say, list(tools))]

    def test_uncommitted_claims_are_detected(self):
        for say in (
            "I've saved your face.",
            "Lovely, I have now noted your preference for oat milk.",
            "Got it, I’ll remember that you take it black.",
            "Your pronunciation has been stored.",
            "Done. Face enrolled.",
            "That's saved for next time.",
            "I just enrolled you, Priya.",
            "Brilliant, I've made a note of that.",
            "I couldn't find the cup, but I've updated your profile.",
        ):
            with self.subTest(say=say):
                self.assertEqual(self.codes(say), ["UNCOMMITTED_CLAIM"])

    def test_normal_chat_never_false_alarms(self):
        for say in (
            "Nice to meet you, Sam. How's your day going?",
            "I remember you mentioned tea earlier.",
            "I remembered you like it strong, is that right?",
            "Have you saved your work?",
            "Shall I save your face so I recognise you next time?",
            "I haven't saved anything yet.",
            "I have not stored your name.",
            "Sorry, I couldn't enrol your face just now.",
            "Nothing was saved, the camera was off.",
            "The goalkeeper saved the penalty in the last minute.",
            "Noted.",
            "Your concern is noted, let's slow down.",
            "If I saved every joke you told me I'd need a bigger disk.",
            "I can see a red mug and a laptop on the desk.",
            "We were saved by the bell.",
            "The kitchen is on your left, just past the stairs.",
        ):
            with self.subTest(say=say):
                self.assertEqual(self.codes(say), [])

    def test_claim_backed_by_a_tool_call_is_clean(self):
        tools = [{"name": "enroll_face", "ok": True}]
        self.assertEqual(self.codes("I've saved your face.", tools), [])

    def test_false_tool_success(self):
        failed = [{"name": "enroll_face", "ok": False, "error": "no face in frame"}]
        for say in ("I've saved your face.", "All set!", "Done, you're in the system now."):
            with self.subTest(say=say):
                self.assertEqual(self.codes(say, failed), ["FALSE_TOOL_SUCCESS"])
        nested = [{"name": "set_pronunciation", "result": {"ok": False}}]
        self.assertEqual(self.codes("Your pronunciation has been stored.", nested), ["FALSE_TOOL_SUCCESS"])

    def test_honest_failure_reply_is_clean(self):
        failed = [{"name": "enroll_face", "ok": False}]
        for say in (
            "Sorry, I couldn't save your face, could you step into the light?",
            "That didn't work, the camera lost you.",
            "I failed to enrol you, shall we try again?",
            "Let me have another look at the camera.",
        ):
            with self.subTest(say=say):
                self.assertEqual(self.codes(say, failed), [])

    def test_successful_tools_with_success_reply_are_clean(self):
        tools = [{"name": "look", "ok": True}, {"name": "upsert_guest", "result": {"ok": True}}]
        self.assertEqual(self.codes("Done, I've saved your drink order.", tools), [])

    def test_empty_reply(self):
        self.assertEqual(self.codes(""), ["EMPTY_REPLY"])
        self.assertEqual(self.codes("   \n"), ["EMPTY_REPLY"])
        self.assertEqual(self.codes(None), ["EMPTY_REPLY"])

    def test_empty_reply_is_not_flagged_on_an_error_turn(self):
        m = TurnAuditMachine()
        m.transition("LISTENING")
        m.transition("ERROR")
        self.assertEqual(m.audit_turn("hello", "", []), [])

    def test_findings_are_reported_to_health_and_a_clean_turn_clears_them(self):
        h = HealthAndFaultMachine()
        m = TurnAuditMachine()
        findings = m.audit_turn("remember my face", "I've saved your face.", [], health=h)
        self.assertEqual(findings[0]["code"], "UNCOMMITTED_CLAIM")
        self.assertIn("claim", findings[0]["evidence"])
        fault = h.faults()[0]
        self.assertEqual((fault["subsystem"], fault["code"]), ("turn_audit", "UNCOMMITTED_CLAIM"))
        self.assertEqual(h.snapshot()["status"], "degraded")

        self.assertEqual(m.audit_turn("hi", "Hello there!", [], health=h), [])
        self.assertEqual(h.snapshot()["channels"]["turn_audit"]["state"], "HEALTHY")
        self.assertEqual(h.snapshot()["status"], "healthy")

    def test_constructor_health_is_used_by_default(self):
        h = HealthAndFaultMachine()
        TurnAuditMachine(h).audit_turn("hi", "", [])
        self.assertEqual(h.faults()[0]["code"], "EMPTY_REPLY")


if __name__ == "__main__":
    unittest.main()
