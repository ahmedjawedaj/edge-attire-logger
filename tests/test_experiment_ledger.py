"""OPT-01: ledger structure and optimized config schema stay separate from B0."""
import copy
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import config  # noqa: E402
from experiment_ledger import (  # noqa: E402
    accepted_chain,
    load_ledger,
    validate_ledger,
)


class TestExperimentLedger(unittest.TestCase):
    def test_repo_ledger_valid(self):
        data = load_ledger()
        self.assertEqual(validate_ledger(data), [])
        self.assertEqual(data["accepted_tip"], "B0_teacher")
        chain = accepted_chain(data)
        self.assertEqual(chain[0]["entry_id"], "B0_teacher")
        self.assertIsNone(chain[0]["parent_entry_id"])

    def test_broken_parent_detected(self):
        data = load_ledger()
        bad = copy.deepcopy(data)
        bad["entries"].append({
            "entry_id": "OPT_orphan",
            "kind": "optimization",
            "status": "discarded",
            "parent_entry_id": "missing_parent",
            "config_path": "configs/optimized/OPT_scaffold.yaml",
            "config_id": "OPT_orphan",
            "measured_deficiency": "test",
            "exact_change": "test",
            "host_class": "mock",
            "replay_speed": "n/a",
            "cold_or_warm": "n/a",
            "evidence": {},
            "metrics_summary": {},
            "keep_discard_reason": "unit test",
            "recorded_at": "2026-11-09",
        })
        problems = validate_ledger(bad)
        self.assertTrue(any("missing_parent" in p for p in problems))

    def test_scaffold_loads_and_passes_optimized_rules(self):
        cfg = config.load_config(REPO / "configs" / "optimized" / "OPT_scaffold.yaml")
        self.assertEqual(config.validate_b0(cfg), [])  # non-B0 → B0 rules skipped
        self.assertEqual(config.validate_optimized(cfg), [])

    def test_optimized_without_lineage_rejected(self):
        cfg = config.load_config(REPO / "configs" / "optimized" / "OPT_scaffold.yaml")
        del cfg["lineage"]
        reasons = config.validate_optimized(cfg)
        self.assertTrue(any("lineage" in r for r in reasons))

    def test_b0_still_rejects_vision_quant(self):
        cfg = config.load_config(REPO / "configs" / "invalid" / "vision_below_f16.yaml")
        reasons = config.validate_b0(cfg)
        self.assertTrue(reasons)

    def test_b0_unchanged_by_lineage_key(self):
        cfg = config.load_config(REPO / "configs" / "b0_teacher.yaml")
        self.assertNotIn("lineage", cfg)
        self.assertEqual(config.validate_b0(cfg), [])
        self.assertEqual(config.validate_optimized(cfg), [])


if __name__ == "__main__":
    unittest.main()
