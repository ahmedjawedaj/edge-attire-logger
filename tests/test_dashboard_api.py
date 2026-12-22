"""Dashboard demo / live API payload tests (no server required)."""
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "dashboard"))

import app as dash_app  # noqa: E402


class TestDashboardApi(unittest.TestCase):
    def test_status_payload_serializable(self):
        payload = dash_app.status_payload()
        self.assertEqual(payload["accepted_tip"], "B0_teacher")
        self.assertIn("claim_banner", payload)
        self.assertIn(payload["claim_level"], {"demo_not_gate_b", "live_bridge_after_task5"})
        if payload["lead_accepted_task5"]:
            self.assertIn("Task 5 B0 accepted", payload["claim_banner"])
        else:
            self.assertIn("not maintainer-accepted B0", payload["claim_banner"])
        json.dumps(payload)

    def test_live_payload_shape(self):
        live = dash_app.live_payload()
        self.assertIn("events", live)
        self.assertIn("n_events", live)
        self.assertIn("has_frame", live)
        self.assertIn("people", live)
        self.assertIn("n_people", live)
        json.dumps(live)

    def test_resolve_live_frame_rejects_escape(self):
        self.assertIsNone(dash_app.resolve_live_frame("../secrets.txt"))
        self.assertIsNone(dash_app.resolve_live_frame("notframes/x.jpg"))

    def test_static_index_exists(self):
        self.assertTrue((REPO / "dashboard" / "static" / "index.html").is_file())


if __name__ == "__main__":
    unittest.main()
