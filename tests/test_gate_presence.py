"""Presence / size gate for live path (interim GATE-01)."""
import sys
import unittest
from io import BytesIO
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from gate.presence import (  # noqa: E402
    crop_presence_jpeg,
    estimate_blob_presence,
    evaluate_presence,
    try_hog_presence,
)


def _jpeg(color=(40, 40, 40), box=None, size=(320, 240)):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", size, color)
    if box:
        ImageDraw.Draw(img).rectangle(box, fill=(200, 200, 200))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _bg(jpeg, downscale=64):
    from PIL import Image

    img = Image.open(BytesIO(jpeg)).convert("L").resize((downscale, downscale))
    return list(img.getdata())


class TestPresence(unittest.TestCase):
    def test_tiny_blob_rejected(self):
        empty = _jpeg()
        tiny = _jpeg(box=(150, 200, 170, 220))  # small corner blob
        bg = _bg(empty)
        d = evaluate_presence(
            tiny,
            bg,
            min_height_frac=0.22,
            min_area_frac=0.04,
            prefer_hog=False,
        )
        self.assertFalse(d.ok)
        self.assertIn("person_too", d.reason)

    def test_tall_person_accepted(self):
        empty = _jpeg()
        person = _jpeg(box=(100, 40, 200, 220))  # ~75% height
        bg = _bg(empty)
        d = evaluate_presence(
            person,
            bg,
            min_height_frac=0.22,
            min_area_frac=0.04,
            prefer_hog=False,
        )
        self.assertTrue(d.ok, d.reason)
        self.assertIsNotNone(d.box)
        self.assertGreaterEqual(d.box.height_frac, 0.22)

    def test_opencv_without_hog_uses_the_blob(self):
        cv2 = mock.Mock(spec=["imdecode", "IMREAD_COLOR"])  # OpenCV 5 has no HOGDescriptor
        person = _jpeg(box=(100, 40, 200, 220))
        with mock.patch.dict(sys.modules, {"cv2": cv2}):
            self.assertIsNone(try_hog_presence(person))
            d = evaluate_presence(person, _bg(_jpeg()), prefer_hog=True)
        self.assertTrue(d.ok, d.reason)
        self.assertEqual(d.box.source, "blob")

    def test_crop_min_side(self):
        empty = _jpeg()
        person = _jpeg(box=(80, 30, 220, 220))
        bg = _bg(empty)
        box = estimate_blob_presence(person, bg)
        self.assertIsNotNone(box)
        cropped, meta = crop_presence_jpeg(person, box, min_side=128)
        self.assertGreater(len(cropped), 100)
        self.assertEqual(meta["claim_level"], "live_presence_crop_not_vs_b0")


if __name__ == "__main__":
    unittest.main()
