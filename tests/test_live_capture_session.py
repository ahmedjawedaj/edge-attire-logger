"""Burst → describe once → wait-clear session for live clothing."""
import sys
import unittest
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from live_capture_session import LiveCaptureSession, SessionState  # noqa: E402


def _jpeg(color=(40, 40, 40), box=None):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (160, 120), color)
    if box:
        ImageDraw.Draw(img).rectangle(box, fill=(200, 200, 200))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class TestLiveCaptureSession(unittest.TestCase):
    def test_burst_then_wait_clear_then_idle(self):
        s = LiveCaptureSession(
            burst_target=3,
            burst_min=2,
            clear_streak_needed=2,
            burst_max_seconds=60.0,
            min_foreground_frac=0.01,
            min_height_frac=0.15,
            min_area_frac=0.02,
            prefer_hog=False,
        )
        empty = _jpeg()
        person = _jpeg(box=(30, 20, 90, 110))

        # Learn background while idle/static.
        a = s.observe(
            jpeg=empty,
            mono=0.0,
            motion_score=5.0,
            motion_fired=False,
            quality_ok=True,
            sharpness=100.0,
            mean_brightness=80.0,
        )
        self.assertEqual(a.state, SessionState.IDLE)

        # Motion + person-sized change starts burst.
        a = s.observe(
            jpeg=person,
            mono=1.0,
            motion_score=50.0,
            motion_fired=True,
            quality_ok=True,
            sharpness=120.0,
            mean_brightness=90.0,
        )
        self.assertEqual(a.state, SessionState.BURST)
        self.assertFalse(a.start_describe)

        a = s.observe(
            jpeg=person,
            mono=2.0,
            motion_score=45.0,
            motion_fired=False,
            quality_ok=True,
            sharpness=130.0,
            mean_brightness=90.0,
        )
        self.assertFalse(a.start_describe)

        a = s.observe(
            jpeg=person,
            mono=3.0,
            motion_score=40.0,
            motion_fired=False,
            quality_ok=True,
            sharpness=140.0,
            mean_brightness=90.0,
        )
        self.assertTrue(a.start_describe)
        self.assertIsNotNone(a.best_jpeg)
        self.assertEqual(a.state, SessionState.WAIT_CLEAR)

        # Still moving — stay wait_clear (no second describe).
        a = s.observe(
            jpeg=person,
            mono=4.0,
            motion_score=50.0,
            motion_fired=True,
            quality_ok=True,
            sharpness=100.0,
            mean_brightness=90.0,
        )
        self.assertEqual(a.state, SessionState.WAIT_CLEAR)
        self.assertFalse(a.start_describe)

        # Scene empty/static → re-arm.
        a = s.observe(
            jpeg=empty,
            mono=5.0,
            motion_score=5.0,
            motion_fired=False,
            quality_ok=True,
            sharpness=80.0,
            mean_brightness=40.0,
        )
        a = s.observe(
            jpeg=empty,
            mono=6.0,
            motion_score=4.0,
            motion_fired=False,
            quality_ok=True,
            sharpness=80.0,
            mean_brightness=40.0,
        )
        self.assertEqual(a.state, SessionState.IDLE)
        self.assertIn("armed", a.detail)

    def test_empty_foreground_skips_vlm(self):
        s = LiveCaptureSession(burst_target=3, burst_min=2, min_foreground_frac=0.05)
        empty = _jpeg()
        s.observe(
            jpeg=empty,
            mono=0.0,
            motion_score=3.0,
            motion_fired=False,
            quality_ok=True,
            sharpness=90.0,
            mean_brightness=40.0,
        )
        # Tiny change vs background + motion fire → skip.
        tiny = _jpeg(box=(70, 50, 75, 55))
        a = s.observe(
            jpeg=tiny,
            mono=1.0,
            motion_score=50.0,
            motion_fired=True,
            quality_ok=True,
            sharpness=100.0,
            mean_brightness=50.0,
        )
        self.assertEqual(a.state, SessionState.IDLE)
        self.assertIsNotNone(a.skip_reason)
        self.assertFalse(a.start_describe)


if __name__ == "__main__":
    unittest.main()
