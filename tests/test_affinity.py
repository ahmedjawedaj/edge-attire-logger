import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from affinity import snapshot  # noqa: E402


class TestAffinity(unittest.TestCase):
    def test_snapshot_has_pid(self):
        s = snapshot()
        self.assertIn("pid", s)
        self.assertIn("cpu_count", s)


if __name__ == "__main__":
    unittest.main()
