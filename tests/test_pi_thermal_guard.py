"""Parent-side thermal abort used by BASE-04/05/06 characterization wrappers."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from characterize_child import (SOFT_TEMP_LIMIT_NOW, board_thermal_fault,  # noqa: E402
                                preflight_board_cool_enough)


class TestBoardThermalFault(unittest.TestCase):
    def test_under_voltage_aborts_immediately(self):
        fault, hot = board_thermal_fault(70.0, "0x1", None, 10.0, 80.0, 15.0)
        self.assertEqual(fault["reason"], "power_fault")
        self.assertIsNone(hot)

    def test_soft_temp_throttle_bit_aborts(self):
        fault, _ = board_thermal_fault(72.0, hex(SOFT_TEMP_LIMIT_NOW), None, 10.0, 80.0, 15.0)
        self.assertEqual(fault["reason"], "thermal_throttle")

    def test_hot_needs_hold_time(self):
        fault, hot = board_thermal_fault(81.0, "0x0", None, 100.0, 80.0, 15.0)
        self.assertIsNone(fault)
        self.assertEqual(hot, 100.0)
        fault, hot = board_thermal_fault(81.0, "0x0", 100.0, 115.0, 80.0, 15.0)
        self.assertEqual(fault["reason"], "thermal_fault")
        self.assertIn("81.0", fault["detail"])

    def test_cool_down_clears_hot_timer(self):
        fault, hot = board_thermal_fault(70.0, "0x0", 50.0, 60.0, 80.0, 15.0)
        self.assertIsNone(fault)
        self.assertIsNone(hot)

    def test_throttle_abort_can_be_disabled(self):
        fault, _ = board_thermal_fault(72.0, hex(SOFT_TEMP_LIMIT_NOW), None, 10.0, 80.0, 15.0,
                                       abort_on_throttle=False)
        self.assertIsNone(fault)


class TestPreflightOnHost(unittest.TestCase):
    def test_host_without_vcgencmd_is_not_ok_for_run(self):
        # On a laptop this should refuse --run with a clear reason (vcgencmd missing).
        import os

        prev = os.environ.pop("EDGELOG_SKIP_PI_THERMAL", None)
        try:
            status = preflight_board_cool_enough(75.0, log=lambda *_: None)
            if status["temp_c"] is None:
                self.assertFalse(status["ok"])
                self.assertIn("vcgencmd", status["reason"])
        finally:
            if prev is not None:
                os.environ["EDGELOG_SKIP_PI_THERMAL"] = prev

    def test_host_can_skip_pi_sensor_preflight_via_env(self):
        # P2: host CI / Mac must skip Pi-only sensor access without failing the suite.
        import os

        prev = os.environ.get("EDGELOG_SKIP_PI_THERMAL")
        os.environ["EDGELOG_SKIP_PI_THERMAL"] = "1"
        try:
            status = preflight_board_cool_enough(75.0, log=lambda *_: None)
            self.assertTrue(status.get("skipped"))
            self.assertFalse(status["ok"])  # --run still refused; Pi must unset env
            self.assertIn("EDGELOG_SKIP_PI_THERMAL", status["reason"])
        finally:
            if prev is None:
                os.environ.pop("EDGELOG_SKIP_PI_THERMAL", None)
            else:
                os.environ["EDGELOG_SKIP_PI_THERMAL"] = prev


if __name__ == "__main__":
    unittest.main()
