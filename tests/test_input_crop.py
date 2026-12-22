"""INPUT-01 prep — crop vs full-frame offline estimates."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import config  # noqa: E402
from input_crop import CropBox, compare_full_vs_crop, estimate_image_tokens  # noqa: E402


class TestInputCrop(unittest.TestCase):
    def test_crop_uses_fewer_estimated_tokens(self):
        full = estimate_image_tokens(800, 600)
        crop = estimate_image_tokens(200, 400)
        self.assertGreater(full, crop)
        meta = compare_full_vs_crop((800, 600), CropBox(100, 50, 300, 450))
        self.assertEqual(meta["claim_level"], "offline_estimate_not_vs_b0")
        self.assertLess(meta["crop_tokens_est"], meta["full_frame_tokens_est"])
        self.assertLess(meta["token_ratio_crop_over_full"], 1.0)

    def test_clamp_keeps_box_inside_frame(self):
        c = CropBox(-10, -5, 900, 700).clamped(800, 600)
        self.assertEqual((c.x0, c.y0, c.x1, c.y1), (0, 0, 800, 600))

    def test_input_config_scaffold(self):
        cfg = config.load_config(REPO / "configs" / "optimized" / "OPT_INPUT01_person_crop.yaml")
        self.assertEqual(config.validate_optimized(cfg), [])
        self.assertTrue(cfg["source"]["person_or_doorway_crop"])
        # B0 forbids crop
        b0 = config.load_config(REPO / "configs" / "b0_teacher.yaml")
        reasons = config.validate_b0(b0)
        self.assertEqual(reasons, [])
        self.assertFalse(b0["source"]["person_or_doorway_crop"])


if __name__ == "__main__":
    unittest.main()
