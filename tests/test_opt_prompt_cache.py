"""OPT-03 prep unit tests — prompt cache request builders."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import config  # noqa: E402
from opt_prompt_cache import (  # noqa: E402
    build_b0_request,
    build_opt03_cached_request,
    cache_settings_from_config,
)


class TestOptPromptCache(unittest.TestCase):
    def test_b0_request_passes_validate_request(self):
        body = build_b0_request(prompt="describe the person")
        self.assertEqual(config.validate_request(body), [])

    def test_opt03_enables_cache_prompt(self):
        body = build_opt03_cached_request(prompt="describe the person", reuse_cache=True)
        self.assertTrue(body["cache_prompt"])
        self.assertEqual(body["claim_level"], "scaffold_not_vs_b0")
        # Must NOT pass B0 request validation — intentional.
        self.assertTrue(any("cache_prompt" in r for r in config.validate_request(body)))

    def test_cache_settings_summary(self):
        s = cache_settings_from_config(
            {"prompt_cache": True, "image_feature_reuse": False, "chat_history_reuse": False,
             "lifecycle_policy": "persistent_server_prompt_cache_on"}
        )
        self.assertTrue(s["prompt_cache"])
        self.assertFalse(s["chat_history_reuse"])

    def test_opt03_config_validates_optimized(self):
        cfg = config.load_config(REPO / "configs" / "optimized" / "OPT_03_prompt_cache.yaml")
        self.assertEqual(config.validate_optimized(cfg), [])
        self.assertTrue(cfg["runtime"]["prompt_cache"])


if __name__ == "__main__":
    unittest.main()
