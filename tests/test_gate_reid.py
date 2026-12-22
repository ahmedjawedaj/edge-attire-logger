"""Unit tests for R2 identity store (track + embedding + TTL/clothing)."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from gate.reid import (  # noqa: E402
    IdentityStore,
    clamp_reuse_ttl_s,
    cosine,
    crop_embedding,
)


class TestReId(unittest.TestCase):
    def test_new_track_then_reuse_no_vlm_after_describe(self):
        store = IdentityStore()
        t0 = 1_000_000.0
        d1 = store.decide(track_id=7, embedding=[1.0, 0.0, 0.0], now_wall=t0)
        self.assertEqual(d1.action, "new")
        store.mark_described(d1.person_id, embedding=[1.0, 0.0, 0.0], now_wall=t0)
        d2 = store.decide(track_id=7, embedding=[1.0, 0.0, 0.0], now_wall=t0 + 30.0)
        self.assertEqual(d2.action, "reuse_no_vlm")
        self.assertIn("already_available", d2.reason)
        self.assertEqual(d2.person_id, d1.person_id)

    def test_returning_person_via_embedding_r2(self):
        store = IdentityStore(embed_threshold=0.9)
        t0 = 1_000_000.0
        d1 = store.decide(track_id=1, embedding=[1.0, 0.0, 0.0, 0.0], now_wall=t0)
        store.mark_described(d1.person_id, embedding=[1.0, 0.0, 0.0, 0.0], now_wall=t0)
        # New track id, same embedding → returning A, no VLM
        d2 = store.decide(track_id=99, embedding=[1.0, 0.0, 0.0, 0.0], now_wall=t0 + 60.0)
        self.assertEqual(d2.action, "reuse_no_vlm")
        self.assertEqual(d2.person_id, d1.person_id)

    def test_ttl_expiry_forces_vlm(self):
        store = IdentityStore(reuse_ttl_s=120.0)  # 2 min
        t0 = 1_000_000.0
        d1 = store.decide(track_id=1, embedding=[1.0, 0.0, 0.0], now_wall=t0)
        store.mark_described(d1.person_id, embedding=[1.0, 0.0, 0.0], now_wall=t0)
        d2 = store.decide(track_id=1, embedding=[1.0, 0.0, 0.0], now_wall=t0 + 121.0)
        self.assertEqual(d2.action, "reuse_needs_vlm")
        self.assertIn("ttl_expired", d2.reason)

    def test_clothing_change_forces_vlm(self):
        store = IdentityStore()
        t0 = 1_000_000.0
        sig_a = ("blue", "black", "none", "absent", "absent")
        sig_b = ("red", "black", "jacket", "absent", "absent")
        d1 = store.decide(track_id=3, embedding=[1.0, 0.0, 0.0], clothing_sig=sig_a, now_wall=t0)
        store.mark_described(
            d1.person_id, embedding=[1.0, 0.0, 0.0], clothing_sig=sig_a, now_wall=t0
        )
        d2 = store.decide(
            track_id=3, embedding=[1.0, 0.0, 0.0], clothing_sig=sig_b, now_wall=t0 + 10.0
        )
        self.assertEqual(d2.action, "reuse_needs_vlm")
        self.assertIn("clothing_changed", d2.reason)

    def test_ttl_clamped_to_1_20_min(self):
        self.assertEqual(clamp_reuse_ttl_s(10.0), 60.0)
        self.assertEqual(clamp_reuse_ttl_s(99999.0), 1200.0)
        store = IdentityStore(reuse_ttl_s=5.0)
        self.assertEqual(store.reuse_ttl_s, 60.0)

    def test_cosine_and_embed_helpers(self):
        self.assertAlmostEqual(cosine([1, 0], [1, 0]), 1.0)
        # tiny red JPEG
        from io import BytesIO
        from PIL import Image

        buf = BytesIO()
        Image.new("RGB", (32, 64), (200, 20, 20)).save(buf, format="JPEG")
        emb = crop_embedding(buf.getvalue())
        self.assertEqual(len(emb), 120)  # HSV 3*24 + RGB 3*16
        self.assertAlmostEqual(sum(x * x for x in emb), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
