"""Verified import of already-converted baseline models: nothing is published on a mismatch.

The real failure modes are a file that is still being copied, a same-size file with different contents
(the recorded cross-platform conversion difference), an accepted file that must never be overwritten and
paths containing spaces.
"""
import argparse
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import import_models as imp  # noqa: E402


class ImportCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 import with spaces ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.payloads = {"qwen3.5-2b-bf16.gguf": b"frozen decoder bytes (larger artifact)",
                         "mmproj-qwen3.5-2b-f16.gguf": b"frozen vision bytes"}
        self.spec = {"artifacts": [{"file": name, "required_precision": precision,
                                    "bytes": len(payload),
                                    "sha256": hashlib.sha256(payload).hexdigest()}
                                   for (name, payload), precision in
                                   zip(self.payloads.items(), ("BF16", "F16"))]}
        self.staging = self.root / "import from pi"
        self.staging.mkdir()
        self.args = argparse.Namespace(model_root=self.root / "EdgeLog models", candidate=None,
                                       candidate_dir=[self.staging], move=False, settle_seconds=0,
                                       note="copied from the Pi", dry_run=False)

    @property
    def output(self):
        return self.args.model_root / "gguf"

    def stage(self, name=None, payload=None):
        name = name or "qwen3.5-2b-bf16.gguf"
        path = self.staging / name
        path.write_bytes(payload if payload is not None else self.payloads[name])
        return path

    def artifact(self, name):
        return next(a for a in self.spec["artifacts"] if a["file"] == name)


class TestIdentification(ImportCase):
    def test_a_matching_candidate_is_identified_by_hash_not_by_name(self):
        candidate = self.stage("some-other-name.gguf", self.payloads["qwen3.5-2b-bf16.gguf"])
        artifact, digest = imp.identify(candidate, self.spec["artifacts"], settle_seconds=0)
        self.assertEqual(artifact["file"], "qwen3.5-2b-bf16.gguf")
        self.assertEqual(digest, self.artifact("qwen3.5-2b-bf16.gguf")["sha256"])

    def test_a_same_size_different_content_candidate_is_rejected_with_both_hashes(self):
        candidate = self.stage("qwen3.5-2b-bf16.gguf", b"different bytes same!")
        candidate.write_bytes(b"x" * len(self.payloads["qwen3.5-2b-bf16.gguf"]))
        with self.assertRaises(imp.PreparationError) as caught:
            imp.identify(candidate, self.spec["artifacts"], settle_seconds=0)
        message = str(caught.exception)
        self.assertIn("right size but SHA-256", message)
        self.assertIn(self.artifact("qwen3.5-2b-bf16.gguf")["sha256"], message)
        self.assertIn("do not edit manifests/models.json", message)

    def test_a_partial_transfer_is_not_hashed_or_accepted(self):
        candidate = self.stage("qwen3.5-2b-bf16.gguf", b"half")
        with self.assertRaisesRegex(imp.PreparationError, "matches no baseline artifact"):
            imp.identify(candidate, self.spec["artifacts"], settle_seconds=0)

    def test_a_file_whose_size_is_still_changing_is_refused(self):
        candidate = self.stage()
        growing = iter([self.payloads["qwen3.5-2b-bf16.gguf"] + b"more"])

        def sleep(_seconds):
            candidate.write_bytes(next(growing))
        with self.assertRaisesRegex(imp.PreparationError, "still being written"):
            imp.identify(candidate, self.spec["artifacts"], settle_seconds=0.01, sleep=sleep)

    def test_a_hidden_in_flight_copy_is_refused_before_any_work(self):
        candidate = self.staging / ".qwen3.5-2b-bf16.gguf.incoming.tmp"
        candidate.write_bytes(self.payloads["qwen3.5-2b-bf16.gguf"])
        with self.assertRaisesRegex(imp.PreparationError, "in-flight copy"):
            imp.identify(candidate, self.spec["artifacts"], settle_seconds=0,
                         hash_file=lambda path: self.fail("the candidate must not be hashed"))

    def test_a_staging_folder_with_only_in_flight_files_explains_the_wait(self):
        (self.staging / ".partial.incoming").write_bytes(b"still copying")
        with self.assertRaisesRegex(imp.PreparationError, "nothing to import yet"):
            imp.candidate_paths(self.args)


class TestPublishing(ImportCase):
    def test_both_verified_candidates_are_published_with_checksums_and_evidence(self):
        for name in self.payloads:
            self.stage(name)
        entries = imp.import_candidates(self.args, self.spec)
        for name, payload in self.payloads.items():
            published = self.output / name
            self.assertEqual(published.read_bytes(), payload)
            self.assertIn(hashlib.sha256(payload).hexdigest(), (self.output / f"{name}.sha256").read_text())
        self.assertEqual({entry["action"] for entry in entries}, {"copied"})
        history = json.loads((self.output / "imports.json").read_text())
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["note"], "copied from the Pi")
        for candidate in self.staging.iterdir():  # copy by default: the source stays for comparison
            self.assertTrue(candidate.is_file())

    def test_a_rejected_candidate_publishes_nothing_and_is_kept(self):
        bad = self.stage("qwen3.5-2b-bf16.gguf", b"x" * len(self.payloads["qwen3.5-2b-bf16.gguf"]))
        self.stage("mmproj-qwen3.5-2b-f16.gguf")
        with self.assertRaisesRegex(imp.PreparationError, "rejected"):
            imp.import_candidates(self.args, self.spec)
        self.assertFalse((self.output / "qwen3.5-2b-bf16.gguf").exists())
        self.assertFalse((self.output / "qwen3.5-2b-bf16.gguf.importing").exists())
        self.assertTrue(bad.is_file())
        history = json.loads((self.output / "imports.json").read_text())
        rejected = [entry for entry in history if entry["action"] == "rejected"]
        self.assertEqual(len(rejected), 1)
        self.assertIn("SHA-256", rejected[0]["reason"])
        # The verified vision file is still published; one bad candidate does not block the other.
        self.assertTrue((self.output / "mmproj-qwen3.5-2b-f16.gguf").is_file())

    def test_an_existing_mismatched_published_file_is_never_overwritten(self):
        self.output.mkdir(parents=True)
        accepted = self.output / "qwen3.5-2b-bf16.gguf"
        accepted.write_bytes(b"y" * len(self.payloads["qwen3.5-2b-bf16.gguf"]))
        self.stage("qwen3.5-2b-bf16.gguf")
        with self.assertRaisesRegex(imp.PreparationError, "rejected"):
            imp.import_candidates(self.args, self.spec)
        self.assertEqual(accepted.read_bytes(), b"y" * len(self.payloads["qwen3.5-2b-bf16.gguf"]))

    def test_an_already_published_file_is_reverified_not_recopied(self):
        self.output.mkdir(parents=True)
        (self.output / "qwen3.5-2b-bf16.gguf").write_bytes(self.payloads["qwen3.5-2b-bf16.gguf"])
        self.stage("qwen3.5-2b-bf16.gguf")
        entries = imp.import_candidates(self.args, self.spec)
        self.assertEqual(entries[0]["action"], "already_published")

    def test_a_failed_local_copy_leaves_the_target_untouched(self):
        candidate = self.stage()
        artifact = self.artifact("qwen3.5-2b-bf16.gguf")
        target = self.output / artifact["file"]
        with self.assertRaisesRegex(imp.PreparationError, "the local copy failed"):
            imp.publish(candidate, target, artifact, artifact["sha256"],
                        hash_file=lambda path: "0" * 64)
        self.assertFalse(target.exists())
        self.assertFalse(target.with_name(target.name + ".importing").exists())

    def test_move_only_removes_the_candidate_after_a_verified_publish(self):
        candidate = self.stage()
        self.args.move = True
        self.args.candidate_dir = None
        self.args.candidate = [candidate]
        imp.import_candidates(self.args, self.spec)
        self.assertFalse(candidate.exists())
        self.assertEqual((self.output / "qwen3.5-2b-bf16.gguf").read_bytes(),
                         self.payloads["qwen3.5-2b-bf16.gguf"])

    def test_dry_run_neither_hashes_nor_writes(self):
        self.stage()
        self.args.dry_run = True
        entries = imp.import_candidates(self.args, self.spec)
        self.assertEqual(entries[0]["action"], "dry_run")
        self.assertEqual(entries[0]["size_matches"], ["qwen3.5-2b-bf16.gguf"])
        self.assertFalse(self.output.exists())

    def test_spaces_in_both_paths_are_handled(self):
        self.assertIn(" ", str(self.staging))
        self.assertIn(" ", str(self.args.model_root))
        self.stage()
        imp.import_candidates(self.args, self.spec)
        self.assertTrue((self.output / "qwen3.5-2b-bf16.gguf").is_file())


class TestManifestReuse(unittest.TestCase):
    def test_the_real_manifest_is_loaded_through_the_shared_verifier(self):
        spec = imp.prep.load_spec()
        files = {artifact["file"]: artifact for artifact in spec["artifacts"]}
        self.assertEqual(files["qwen3.5-2b-bf16.gguf"]["bytes"], 3897388000)
        self.assertEqual(files["qwen3.5-2b-bf16.gguf"]["sha256"],
                         "ecbfdc766ca114c2afaf4e39aff394e96be2804d00785bffac673c5880f5df40")
        self.assertEqual(files["mmproj-qwen3.5-2b-f16.gguf"]["bytes"], 668227136)
        self.assertEqual(files["mmproj-qwen3.5-2b-f16.gguf"]["sha256"],
                         "044a0ea136cca70711ae16e23b24d754b44eab6f2462d187aee4d7c7a9503d36")


if __name__ == "__main__":
    unittest.main()
