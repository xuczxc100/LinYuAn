import unittest
import time
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any
from unittest.mock import patch

import lyacore.protocol as protocol
from lyacore.protocol import ActionProposal, ApprovalAuthority, EventEnvelope, EventKind, PolicyGate
from lyacore.runtime import RunLimits, run_bounded


class EventProtocolTests(unittest.TestCase):
    def make_event(self, payload=None):
        return EventEnvelope(1, "evt-1", "corr-1", "2026-11-28T00:00:00Z",
                             EventKind.OBSERVATION, "test", True,
                             payload if payload is not None else {"text": "untrusted"})

    def test_versioned_envelope_roundtrips_and_marks_external_data_untrusted(self):
        event = self.make_event()
        restored = EventEnvelope.from_dict(event.to_dict())
        self.assertEqual(restored, event)
        self.assertTrue(restored.untrusted)

    def test_external_envelope_cannot_claim_trusted_provenance(self):
        payload = self.make_event().to_dict()
        payload["untrusted"] = False
        restored = EventEnvelope.from_dict(payload)
        self.assertTrue(restored.untrusted)
        direct = EventEnvelope(1, "evt", "corr", "2026-11-28T00:00:00Z",
                               EventKind.OBSERVATION, "claimed", False, {})
        self.assertTrue(direct.untrusted)

    def test_rejects_schema_mismatch_oversize_nonfinite_and_deep_payload(self):
        with self.assertRaisesRegex(ValueError, "version"):
            EventEnvelope(2, "e", "c", "2026-11-28T00:00:00Z", EventKind.OBSERVATION, "x", True, {})
        with self.assertRaisesRegex(ValueError, "version"):
            EventEnvelope(True, "e", "c", "2026-11-28T00:00:00Z", EventKind.OBSERVATION, "x", True, {})
        with self.assertRaisesRegex(ValueError, "timezone"):
            EventEnvelope(1, "e", "c", "2026-11-28T00:00:00", EventKind.OBSERVATION, "x", True, {})
        with self.assertRaisesRegex(ValueError, "size"):
            self.make_event({"x": "a" * EventEnvelope.MAX_ENCODED_BYTES})
        with self.assertRaisesRegex(ValueError, "finite"):
            self.make_event({"x": float("nan")})
        nested = {"v": 0}
        for _ in range(10):
            nested = {"v": nested}
        with self.assertRaisesRegex(ValueError, "nesting"):
            self.make_event(nested)

    def test_payload_is_deeply_immutable_and_detached_from_caller(self):
        source: dict[str, Any] = {"nested": {"values": [1, 2]}}
        event = self.make_event(source)
        event_payload: Any = event.payload
        source["nested"]["values"].append(float("nan"))
        self.assertEqual(event.to_dict()["payload"], {"nested": {"values": [1, 2]}})
        with self.assertRaises(TypeError):
            event_payload: Any = event.payload
            event_payload["extra"] = "unvalidated"
        with self.assertRaises(TypeError):
            event_payload["nested"]["extra"] = "unvalidated"

    def test_runtime_policy_cannot_be_overridden_by_proposal(self):
        authority = ApprovalAuthority()
        gate = PolicyGate(allowed_tools={"read"}, approval_authority=authority,
                          max_argument_bytes=64)
        proposal = ActionProposal("a", "read", {"path": "x"}, "e")
        approval = authority.issue(proposal)
        self.assertTrue(gate.authorize(proposal, approval=approval))
        self.assertFalse(gate.authorize(proposal, approval=approval))  # one use only
        self.assertFalse(gate.authorize(proposal, approval=True))
        self.assertFalse(gate.authorize(ActionProposal("a", "write", {}, "e"),
                                        approval=authority.issue(proposal)))
        oversized = ActionProposal("a", "read", {"x": "z" * 100}, "e")
        self.assertFalse(gate.authorize(oversized, approval=authority.issue(oversized)))
        with self.assertRaises(TypeError):
            proposal.arguments["path"] = "../secret"
        with self.assertRaises(TypeError):
            ActionProposal("a", "read", {"nested": {"path": "safe"}}, "e").arguments["nested"]["path"] = "unsafe"
        with self.assertRaises(ValueError):
            ActionProposal("a", "read", ["not", "object"], "e")
        with self.assertRaisesRegex(ValueError, "length"):
            ActionProposal("a" * 257, "read", {}, "e")

    def test_policy_gate_rejects_invalid_argument_byte_limits(self):
        authority = ApprovalAuthority()
        for invalid in (True, 1.5, float("inf"), 0, 16 * 1024 + 1):
            with self.subTest(limit=invalid), self.assertRaises(ValueError):
                PolicyGate(allowed_tools={"read"}, approval_authority=authority,
                           max_argument_bytes=invalid)

    def test_pending_approvals_are_bounded_under_concurrency(self):
        authority = ApprovalAuthority(max_pending=1)
        proposals = [ActionProposal("a1", "read", {}, "e1"),
                     ActionProposal("a2", "read", {}, "e2")]
        barrier = Barrier(2)
        original_nonce = protocol.secrets.token_urlsafe

        def synchronized_nonce(size):
            barrier.wait(timeout=2)
            return original_nonce(size)

        def issue(proposal):
            try:
                authority.issue(proposal)
                return "issued"
            except OverflowError:
                return "full"

        with patch("lyacore.protocol.secrets.token_urlsafe", side_effect=synchronized_nonce):
            with ThreadPoolExecutor(max_workers=2) as workers:
                outcomes = list(workers.map(issue, proposals))
        self.assertCountEqual(outcomes, ["issued", "full"])
        self.assertEqual(len(authority._issued), 1)


class BoundedRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.events = [EventEnvelope(1, f"e{i}", "c", "2026-11-28T00:00:00Z", EventKind.OBSERVATION,
                                     "test", True, {"n": i}) for i in range(5)]

    def test_event_limit_and_cancellation_are_runtime_owned(self):
        result = run_bounded(self.events, handler=lambda event: event.event_id,
                             limits=RunLimits(max_events=2, max_seconds=5))
        self.assertEqual(result.processed, 2)
        self.assertEqual(result.stop_reason, "event_limit")
        self.assertEqual(result.outputs, ("e0", "e1"))
        cancelled = run_bounded(self.events, handler=lambda event: event.event_id,
                                limits=RunLimits(), cancelled=lambda: True)
        self.assertEqual(cancelled.processed, 0)
        self.assertEqual(cancelled.stop_reason, "cancelled")

    def test_run_limits_reject_nonfinite_and_noninteger_values(self):
        with self.assertRaises(ValueError):
            RunLimits(max_seconds=float("nan"))
        with self.assertRaises(ValueError):
            RunLimits(max_events=True)
        with self.assertRaises(ValueError):
            RunLimits(max_event_bytes=1.5)

    def test_time_budget_stops_before_next_event(self):
        def slow(_event):
            time.sleep(0.05)
            return "finished"
        result = run_bounded([self.events[0]], handler=slow,
                            limits=RunLimits(max_events=10, max_seconds=0.01))
        self.assertEqual(result.processed, 0)
        self.assertEqual(result.stop_reason, "time_limit")

    def test_handler_error_reports_prior_successful_events(self):
        def fails_second(event):
            if event.event_id == "e1":
                raise RuntimeError("expected test failure")
            return event.event_id
        result = run_bounded(self.events[:2], handler=fails_second,
                             limits=RunLimits(max_seconds=2))
        self.assertEqual(result.stop_reason, "handler_error")
        self.assertEqual(result.processed, 1)
        self.assertEqual(result.outputs, ())

    def test_abrupt_worker_exit_reports_completed_events(self):
        def exits_on_second(event):
            if event.event_id == "e1":
                os._exit(7)
            return event.event_id

        result = run_bounded(self.events[:2], handler=exits_on_second,
                             limits=RunLimits(max_seconds=2))
        self.assertEqual(result.stop_reason, "handler_error")
        self.assertEqual(result.processed, 1)

    def test_time_budget_terminates_inflight_handler_process(self):
        def slow(_event):
            time.sleep(1)
            return "too late"
        started = time.monotonic()
        result = run_bounded([self.events[0]], handler=slow,
                             limits=RunLimits(max_seconds=0.05))
        self.assertEqual(result.stop_reason, "time_limit")
        self.assertEqual(result.processed, 0)
        self.assertLess(time.monotonic() - started, 0.5)

    def test_time_budget_reports_completed_events_before_timeout(self):
        def slow_second(event):
            if event.event_id == "e1":
                time.sleep(1)
            return event.event_id

        result = run_bounded(self.events[:2], handler=slow_second,
                             limits=RunLimits(max_seconds=0.3))
        self.assertEqual(result.stop_reason, "time_limit")
        self.assertEqual(result.processed, 1)

    def test_cancellation_terminates_inflight_handler_process(self):
        started = time.monotonic()
        def slow(_event):
            time.sleep(1)
            return "too late"
        result = run_bounded([self.events[0]], handler=slow,
                             limits=RunLimits(max_seconds=2),
                             cancelled=lambda: time.monotonic() - started > 0.05)
        self.assertEqual(result.stop_reason, "cancelled")
        self.assertEqual(result.processed, 0)
        self.assertLess(result.elapsed_seconds, 0.5)

    def test_cancellation_reports_completed_events_before_stop(self):
        started = time.monotonic()

        def slow_second(event):
            if event.event_id == "e1":
                time.sleep(1)
            return event.event_id

        result = run_bounded(self.events[:2], handler=slow_second,
                             limits=RunLimits(max_seconds=2),
                             cancelled=lambda: time.monotonic() - started > 0.3)
        self.assertEqual(result.stop_reason, "cancelled")
        self.assertEqual(result.processed, 1)

    def test_worker_memory_budget_is_enforced(self):
        def allocates(_event):
            return len(bytearray(64 * 1024 * 1024))
        result = run_bounded([self.events[0]], handler=allocates,
                             limits=RunLimits(max_seconds=2, max_memory_bytes=8 * 1024 * 1024))
        self.assertEqual(result.stop_reason, "handler_error")
        self.assertIn("MemoryError", result.error or "")

    def test_result_size_is_preflighted_before_serialization(self):
        result = run_bounded([self.events[0]], handler=lambda _event: "x" * 100_000,
                             limits=RunLimits(max_seconds=2, max_result_bytes=1024))
        self.assertEqual(result.stop_reason, "result_limit")
        self.assertIn("byte limit", result.error or "")

    def test_result_larger_than_pipe_buffer_is_delivered_before_deadline(self):
        result = run_bounded([self.events[0]], handler=lambda _event: "x" * 200_000,
                             limits=RunLimits(max_seconds=2, max_result_bytes=1024 * 1024))
        self.assertEqual(result.stop_reason, "input_exhausted")
        self.assertEqual(len(result.outputs[0]), 200_000)

    def test_event_size_budget_stops_before_handler(self):
        event = EventEnvelope(1, "large", "c", "2026-11-28T00:00:00Z",
                              EventKind.OBSERVATION, "test", True, {"x": "value"})
        result = run_bounded([event], handler=lambda item: item.event_id,
                             limits=RunLimits(max_event_bytes=8))
        self.assertEqual(result.processed, 0)
        self.assertEqual(result.stop_reason, "event_size_limit")
        self.assertEqual(result.outputs, ())


if __name__ == "__main__":
    unittest.main()
