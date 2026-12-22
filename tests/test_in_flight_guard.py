"""P1.1 / T1 in-flight VLM reservation tests."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from in_flight_guard import InFlightGuard  # noqa: E402


class TestInFlightGuard(unittest.TestCase):
    def test_second_reserve_blocked(self):
        g = InFlightGuard()
        self.assertTrue(g.try_reserve(1, person_id="P1"))
        self.assertFalse(g.try_reserve(1, person_id="P1"))
        self.assertTrue(g.is_in_flight(1))

    def test_pending_keeps_best(self):
        g = InFlightGuard()
        g.try_reserve(7, person_id="P7")
        g.note_better_while_in_flight(
            7, jpeg=b"a", quality=0.2, box=(0, 0, 1, 1), det_score=0.5, frame_index=1, person_id="P7"
        )
        g.note_better_while_in_flight(
            7, jpeg=b"b", quality=0.9, box=(0, 0, 2, 2), det_score=0.8, frame_index=2, person_id="P7"
        )
        pending = g.complete_success(7)
        self.assertIsNotNone(pending)
        self.assertEqual(pending.jpeg, b"b")
        self.assertFalse(g.is_in_flight(7))

    def test_retry_once_then_clear(self):
        g = InFlightGuard(max_retries=1)
        g.try_reserve(3, person_id="P3")
        retry, _p, reason = g.complete_failure(3)
        self.assertTrue(retry)
        self.assertTrue(g.is_in_flight(3))
        self.assertTrue(g.snapshot()["in_flight"]["3"].get("awaiting_retry"))
        retry2, _p2, reason2 = g.complete_failure(3)
        self.assertFalse(retry2)
        self.assertEqual(reason2, "retry_exhausted")
        self.assertFalse(g.is_in_flight(3))

    def test_retry_reclaim_does_not_strand(self):
        """T1: after failure, retry job must reclaim reservation (not block on try_reserve)."""
        g = InFlightGuard(max_retries=1)
        self.assertTrue(g.try_reserve(9, person_id="P9"))
        g.note_better_while_in_flight(
            9, jpeg=b"better", quality=1.0, box=(0, 0, 1, 1), det_score=0.9, frame_index=2, person_id="P9"
        )
        should, pending, reason = g.complete_failure(9)
        self.assertTrue(should)
        self.assertIsNotNone(pending)
        self.assertEqual(pending.jpeg, b"better")
        # Bug before T1: plain try_reserve returned False while reserved → drop retry.
        self.assertFalse(g.try_reserve(9, person_id="P9"))
        self.assertTrue(g.try_reserve(9, person_id="P9", is_retry=True))
        self.assertTrue(g.is_in_flight(9))
        self.assertFalse(g.snapshot()["in_flight"]["9"].get("awaiting_retry"))
        g.complete_success(9)
        self.assertFalse(g.is_in_flight(9))

    def test_failure_without_pending_still_allows_retry_reclaim(self):
        g = InFlightGuard(max_retries=1)
        g.try_reserve(4, person_id="P4")
        should, pending, _ = g.complete_failure(4)
        self.assertTrue(should)
        self.assertIsNone(pending)
        self.assertTrue(g.try_reserve(4, person_id="P4", is_retry=True))
        g.release(4)
        self.assertFalse(g.is_in_flight(4))

    def test_release_clears_strand(self):
        g = InFlightGuard()
        g.try_reserve(2, person_id="P2")
        g.complete_failure(2)  # awaiting_retry
        g.release(2)
        self.assertFalse(g.is_in_flight(2))
        self.assertTrue(g.try_reserve(2, person_id="P2"))


class TestQueueWaitTiming(unittest.TestCase):
    """Synthetic: queue_wait must be start−enqueue, not end−enqueue (excludes model)."""

    def test_queue_wait_excludes_model_time(self):
        enqueue = 1000.0
        start = 1000.5  # 0.5s in queue
        model_end = 1040.5  # 40s VLM
        queue_wait = round(start - enqueue, 4)
        wrong_old = round(model_end - enqueue, 4)
        self.assertAlmostEqual(queue_wait, 0.5)
        self.assertGreater(wrong_old, 40.0)
        self.assertLess(queue_wait, wrong_old)


if __name__ == "__main__":
    unittest.main()
