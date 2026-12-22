"""Motion gate: idle-like noise should not fire; large change should."""
import sys
import unittest
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from live_motion_gate import MotionGate  # noqa: E402


def _jpeg(color=(10, 10, 10), box=None, noise=0):
    from PIL import Image, ImageDraw
    import random

    img = Image.new("RGB", (160, 120), color)
    if noise:
        rnd = random.Random(0)
        px = img.load()
        for y in range(0, 120, 2):
            for x in range(0, 160, 2):
                d = rnd.randint(-noise, noise)
                r, g, b = px[x, y]
                px[x, y] = (max(0, min(255, r + d)), max(0, min(255, g + d)), max(0, min(255, b + d)))
    if box:
        ImageDraw.Draw(img).rectangle(box, fill=(220, 220, 220))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


class TestLiveMotionGate(unittest.TestCase):
    def test_noise_does_not_fire(self):
        gate = MotionGate(threshold=40.0, cooldown_s=0.0, streak=2)
        self.assertFalse(gate.observe(_jpeg(noise=0), mono=0.0).moved)
        # small sensor-like noise between frames
        for t in range(1, 6):
            d = gate.observe(_jpeg(noise=8), mono=float(t))
            self.assertFalse(d.moved, msg=f"t={t} score={d.score} reason={d.reason}")

    def test_large_change_fires_after_streak(self):
        gate = MotionGate(threshold=20.0, cooldown_s=0.0, streak=2)
        self.assertFalse(gate.observe(_jpeg(), mono=0.0).moved)
        d1 = gate.observe(_jpeg(box=(10, 10, 80, 100)), mono=1.0)
        self.assertFalse(d1.moved)
        self.assertEqual(d1.reason, "streak")
        d2 = gate.observe(_jpeg(box=(90, 10, 150, 100)), mono=2.0)
        self.assertTrue(d2.moved)
        self.assertEqual(d2.reason, "motion")


if __name__ == "__main__":
    unittest.main()
