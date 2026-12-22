"""VLM JPEG long-edge fit (upscale + downscale)."""
from __future__ import annotations

import unittest
from io import BytesIO

from PIL import Image

from vlm_image_prep import fit_long_edge_jpeg


def _jpeg(w: int, h: int) -> bytes:
    img = Image.new("RGB", (w, h), color=(40, 80, 120))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class TestFitLongEdge(unittest.TestCase):
    def test_downscale(self) -> None:
        out, (nw, nh) = fit_long_edge_jpeg(_jpeg(1280, 720), 600)
        self.assertEqual(max(nw, nh), 600)
        self.assertGreater(len(out), 100)

    def test_upscale(self) -> None:
        out, (nw, nh) = fit_long_edge_jpeg(_jpeg(200, 400), 600)
        self.assertEqual(max(nw, nh), 600)
        self.assertGreater(len(out), 100)

    def test_already_target(self) -> None:
        raw = _jpeg(600, 400)
        out, (nw, nh) = fit_long_edge_jpeg(raw, 600)
        self.assertEqual((nw, nh), (600, 400))
        self.assertEqual(out, raw)


if __name__ == "__main__":
    unittest.main()
