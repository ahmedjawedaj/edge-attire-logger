"""Model bytes are checked against the frozen manifest before anything is loaded.

The failure that matters: a file with the right name and the right size whose bytes are a different
conversion. Hash reuse must be tied to the file's immutable state, and `.sha256` sidecars are not trusted.
"""
import hashlib
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import model_guard  # noqa: E402

DECODER = "qwen3.5-2b-bf16.gguf"
VISION = "mmproj-qwen3.5-2b-f16.gguf"


class GuardCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 guard with spaces ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.payloads = {DECODER: b"frozen decoder bytes (larger)", VISION: b"frozen vision bytes"}
        self.repo = self.root / "repo"
        (self.repo / "manifests").mkdir(parents=True)
        (self.repo / "manifests/models.json").write_text(json.dumps({"artifacts": [
            {"role": "baseline_language_decoder", "file": DECODER, "bytes": len(self.payloads[DECODER]),
             "sha256": hashlib.sha256(self.payloads[DECODER]).hexdigest()},
            {"role": "baseline_vision_encoder_projector", "file": VISION, "bytes": len(self.payloads[VISION]),
             "sha256": hashlib.sha256(self.payloads[VISION]).hexdigest()}]}))
        self.models = self.root / "EdgeLog models" / "gguf"
        self.models.mkdir(parents=True)
        self.cache = self.root / "cache" / "model_hashes.json"

    def write(self, name, payload=None):
        path = self.models / name
        path.write_bytes(self.payloads[name] if payload is None else payload)
        return path

    def verify(self, **kwargs):
        return model_guard.verify_models({"language": self.models / DECODER, "vision": self.models / VISION},
                                         repo=self.repo, cache_file=self.cache, **kwargs)


class TestVerification(GuardCase):
    def test_matching_files_pass_and_report_both_hashes(self):
        self.write(DECODER)
        self.write(VISION)
        record = self.verify()
        self.assertTrue(record["ok"], record["problems"])
        self.assertEqual([entry["role"] for entry in record["artifacts"]], ["language", "vision"])
        for entry in record["artifacts"]:
            self.assertTrue(entry["matches"])
            self.assertEqual(entry["sha256"], entry["expected_sha256"])
            self.assertEqual(entry["hash_source"], "hashed")

    def test_right_name_right_size_wrong_bytes_is_rejected(self):
        self.write(DECODER, b"x" * len(self.payloads[DECODER]))  # a different conversion, same size
        self.write(VISION)
        record = self.verify()
        self.assertFalse(record["ok"])
        self.assertEqual(len(record["problems"]), 1)
        self.assertIn("not the frozen", record["problems"][0])
        self.assertIn("do not edit manifests/models.json", record["problems"][0])
        decoder = record["artifacts"][0]
        self.assertFalse(decoder["matches"])
        self.assertEqual(decoder["bytes"], decoder["expected_bytes"])
        self.assertNotEqual(decoder["sha256"], decoder["expected_sha256"])

    def test_wrong_size_is_rejected_without_hashing(self):
        self.write(DECODER, b"short")
        self.write(VISION)
        record = self.verify()
        self.assertFalse(record["ok"])
        self.assertEqual(record["artifacts"][0]["hash_source"], "not_hashed_size_mismatch")
        self.assertIsNone(record["artifacts"][0]["sha256"])

    def test_missing_file_is_a_problem_not_an_exception(self):
        self.write(VISION)
        record = self.verify()
        self.assertFalse(record["ok"])
        self.assertIn("missing model file", record["problems"][0])

    def test_a_correct_sidecar_next_to_wrong_bytes_does_not_help(self):
        path = self.write(DECODER, b"y" * len(self.payloads[DECODER]))
        self.write(VISION)
        # A tool wrote a .sha256 claiming the frozen hash; the guard must hash the file itself.
        path.with_name(path.name + ".sha256").write_text(
            hashlib.sha256(self.payloads[DECODER]).hexdigest() + f"  {DECODER}\n")
        self.assertFalse(self.verify()["ok"])

    def test_a_broken_manifest_is_reported_clearly(self):
        (self.repo / "manifests/models.json").write_text("{not json")
        with self.assertRaisesRegex(model_guard.ModelGuardError, "Cannot read the baseline model"):
            self.verify()


class TestHashCache(GuardCase):
    def test_an_unchanged_file_is_not_hashed_again(self):
        self.write(DECODER)
        self.write(VISION)
        self.assertEqual(self.verify()["artifacts"][0]["hash_source"], "hashed")
        second = self.verify()
        self.assertTrue(second["ok"])
        self.assertEqual([entry["hash_source"] for entry in second["artifacts"]],
                         ["cached_for_unchanged_file"] * 2)

    def test_a_rewritten_file_invalidates_its_cached_hash(self):
        decoder = self.write(DECODER)
        self.write(VISION)
        self.verify()
        time.sleep(0.01)
        decoder.write_bytes(b"z" * len(self.payloads[DECODER]))  # same size, new content and mtime
        record = self.verify()
        self.assertFalse(record["ok"])
        self.assertEqual(record["artifacts"][0]["hash_source"], "hashed")

    def test_a_corrupt_cache_file_is_ignored(self):
        self.cache.parent.mkdir(parents=True)
        self.cache.write_text("not json at all")
        self.write(DECODER)
        self.write(VISION)
        self.assertTrue(self.verify()["ok"])

    def test_verification_without_the_cache_always_hashes(self):
        self.write(DECODER)
        self.write(VISION)
        self.verify()
        record = self.verify(use_cache=False)
        self.assertEqual([entry["hash_source"] for entry in record["artifacts"]], ["hashed"] * 2)


class TestReuseForTheManifest(GuardCase):
    def test_unchanged_files_allow_reusing_the_verified_hashes(self):
        self.write(DECODER)
        self.write(VISION)
        record = self.verify()
        self.assertTrue(model_guard.unchanged_since(record))
        artifacts = model_guard.manifest_artifacts(record)
        self.assertEqual(len(artifacts), 2)
        self.assertTrue(all(item["matches_frozen_manifest"] for item in artifacts))
        self.assertEqual(artifacts[0]["sha256"], hashlib.sha256(self.payloads[DECODER]).hexdigest())

    def test_a_model_swapped_during_the_run_is_detected(self):
        decoder = self.write(DECODER)
        self.write(VISION)
        record = self.verify()
        time.sleep(0.01)
        decoder.write_bytes(b"w" * len(self.payloads[DECODER]))
        self.assertFalse(model_guard.unchanged_since(record))

    def test_a_deleted_model_is_detected(self):
        decoder = self.write(DECODER)
        self.write(VISION)
        record = self.verify()
        decoder.unlink()
        self.assertFalse(model_guard.unchanged_since(record))


class TestRealManifest(unittest.TestCase):
    def test_the_repository_manifest_declares_both_baseline_roles(self):
        artifacts = model_guard.baseline_artifacts(REPO)
        self.assertEqual(artifacts["language"]["file"], DECODER)
        self.assertEqual(artifacts["language"]["bytes"], 3897388000)
        self.assertEqual(artifacts["vision"]["sha256"],
                         "044a0ea136cca70711ae16e23b24d754b44eab6f2462d187aee4d7c7a9503d36")


if __name__ == "__main__":
    unittest.main()
