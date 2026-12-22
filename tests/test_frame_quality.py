"""Frame quality gate unit tests."""
import sys
import unittest
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from frame_quality import assess_jpeg  # noqa: E402


def _jpeg_from_image(img) -> bytes:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class TestFrameQuality(unittest.TestCase):
    def test_clear_pattern_passes(self):
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (320, 240), (80, 90, 100))
        d = ImageDraw.Draw(img)
        # High-frequency edges → sharp + contrast
        for x in range(0, 320, 8):
            d.line([(x, 0), (x, 240)], fill=(220, 220, 220), width=2)
        for y in range(0, 240, 8):
            d.line([(0, y), (320, y)], fill=(40, 40, 40), width=1)
        q = assess_jpeg(_jpeg_from_image(img))
        self.assertTrue(q.ok, msg=f"{q}")

    def test_near_black_is_too_dark(self):
        from PIL import Image

        img = Image.new("RGB", (320, 240), (5, 5, 5))
        q = assess_jpeg(_jpeg_from_image(img))
        self.assertFalse(q.ok)
        self.assertEqual(q.reason, "too_dark")

    def test_heavy_blur_rejected(self):
        from PIL import Image, ImageDraw, ImageFilter

        img = Image.new("RGB", (320, 240), (90, 100, 110))
        d = ImageDraw.Draw(img)
        d.rectangle([40, 40, 280, 200], fill=(200, 50, 50))
        img = img.filter(ImageFilter.GaussianBlur(radius=12))
        q = assess_jpeg(_jpeg_from_image(img), min_sharpness=80.0)
        self.assertFalse(q.ok)
        # Heavy blur often collapses contrast as well as sharpness.
        self.assertIn(q.reason, ("too_blurry", "low_contrast"))


if __name__ == "__main__":
    unittest.main()
