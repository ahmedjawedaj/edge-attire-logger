"""P6 unit tests for entry-to-post stage helper."""
from __future__ import annotations

import unittest

from entry_to_post import StageTimer, from_vlm_stats


class TestEntryToPost(unittest.TestCase):
    def test_stage_timer_records_duration(self):
        t = StageTimer()
        t.mark("prefill")
        t.end_stage("prefill", start_mark="prefill")
        self.assertIn("prefill", t.durations_s)
        snap = t.snapshot()
        self.assertIn("stages_s", snap)
        self.assertIn("total_known_s", snap)

    def test_from_vlm_stats_maps_prompt_and_decode(self):
        stages = from_vlm_stats(
            {"prompt_ms": 1000.0, "predicted_ms": 2000.0, "wall_s": 3.5, "e2e_job_s": 4.0},
            det_ms=50.0,
            queue_wait_s=0.25,
        )
        self.assertEqual(stages["stages_s"]["prefill"], 1.0)
        self.assertEqual(stages["stages_s"]["decode"], 2.0)
        self.assertEqual(stages["stages_s"]["gate_detector"], 0.05)
        self.assertEqual(stages["stages_s"]["queue_wait"], 0.25)


if __name__ == "__main__":
    unittest.main()
