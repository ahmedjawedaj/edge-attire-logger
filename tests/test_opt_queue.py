"""OPT-02 prep unit tests — bounded queue / drop policy (mock only)."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from opt_queue import BoundedDescriptionQueue  # noqa: E402


class TestOptQueue(unittest.TestCase):
    def test_accepts_until_bound(self):
        q = BoundedDescriptionQueue(bound=2, drop_policy="drop_newest_when_full")
        self.assertTrue(q.offer("a").accepted)
        self.assertTrue(q.offer("b").accepted)
        d = q.offer("c")
        self.assertFalse(d.accepted)
        self.assertTrue(d.dropped)
        self.assertEqual(d.drop_reason, "queue_full_drop_newest")
        self.assertEqual(len(q), 2)
        self.assertEqual(q.offered, 3)
        self.assertEqual(q.accepted, 2)
        self.assertEqual(q.dropped_jobs, 1)

    def test_drop_oldest_keeps_newest(self):
        q = BoundedDescriptionQueue(bound=2, drop_policy="drop_oldest_when_full")
        q.offer("a")
        q.offer("b")
        d = q.offer("c")
        self.assertTrue(d.accepted)
        self.assertTrue(d.dropped)
        self.assertEqual([q.pop(), q.pop()], ["b", "c"])

    def test_bound_must_be_positive(self):
        with self.assertRaises(ValueError):
            BoundedDescriptionQueue(bound=0)

    def test_keep_best_per_track_replaces_worse(self):
        q = BoundedDescriptionQueue(bound=2, drop_policy="keep_best_per_track")
        q.offer({"track_id": 1, "quality": 0.2, "name": "a"})
        d = q.offer({"track_id": 1, "quality": 0.9, "name": "b"})
        self.assertTrue(d.accepted)
        self.assertTrue(d.replaced)
        self.assertEqual(d.kind, "replace_same_track")
        self.assertEqual(d.drop_reason, "replaced_worse_same_track")
        self.assertEqual(len(q), 1)
        self.assertEqual(q.pop()["name"], "b")
        # P1.4: replacement must NOT count as accepted_new + rejected
        self.assertEqual(q.accepted_new, 1)
        self.assertEqual(q.replaced_same_track, 1)
        self.assertEqual(q.rejected_incoming, 0)
        self.assertEqual(q.offered, 2)
        snap = q.snapshot()
        self.assertTrue(snap["identity_holds"])

    def test_keep_best_evicts_global_worst(self):
        q = BoundedDescriptionQueue(bound=2, drop_policy="keep_best_per_track")
        q.offer({"track_id": 1, "quality": 0.1})
        q.offer({"track_id": 2, "quality": 0.5})
        d = q.offer({"track_id": 3, "quality": 0.8})
        self.assertTrue(d.accepted)
        self.assertTrue(d.evicted)
        ids = {_job_tid(x) for x in [q.pop(), q.pop()]}
        self.assertEqual(ids, {2, 3})
        self.assertEqual(q.evicted_from_queue, 1)
        self.assertTrue(q.snapshot()["identity_holds"])

    def test_p14_identity_after_mixed_ops(self):
        q = BoundedDescriptionQueue(bound=1, drop_policy="keep_best_per_track")
        q.offer({"track_id": 1, "quality": 0.5})
        q.offer({"track_id": 1, "quality": 0.2})  # reject kept better
        q.offer({"track_id": 2, "quality": 0.9})  # evict 1, accept 2
        snap = q.snapshot()
        self.assertTrue(snap["identity_holds"])
        self.assertEqual(
            snap["offered"],
            snap["accepted_new"] + snap["replaced_same_track"] + snap["rejected_incoming"],
        )


def _job_tid(job):
    return job["track_id"]


if __name__ == "__main__":
    unittest.main()
