"""T2: tip preflight blocks missing Q8/INT8; diagnostic overrides need explicit flags."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from run_identity import (  # noqa: E402
    TipPreflightError,
    build_run_manifest,
    resolve_tip_artifacts,
    sha256_file,
    write_run_manifest,
)


def _touch(p: Path, data: bytes = b"x") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


class TestTipPreflight(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.models = self.root / "models"
        self.dets = self.root / "repo" / "models" / "detectors"
        self.repo = self.root / "repo"
        self.repo.mkdir()
        _touch(self.models / "qwen3.5-2b-q4_k_m.gguf", b"decoder")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_missing_q8_blocks_tip(self):
        _touch(self.dets / "yolov8n_int8_320.onnx", b"int8")
        with self.assertRaises(TipPreflightError) as ctx:
            resolve_tip_artifacts(repo=self.repo, models_dir=self.models, detectors_dir=self.dets)
        self.assertIn("Q8", str(ctx.exception))

    def test_missing_int8_blocks_even_if_fp_present(self):
        _touch(self.models / "mmproj-qwen3.5-2b-q8_0.gguf", b"q8")
        _touch(self.dets / "yolov8n_320.onnx", b"fp")
        with self.assertRaises(TipPreflightError) as ctx:
            resolve_tip_artifacts(repo=self.repo, models_dir=self.models, detectors_dir=self.dets)
        self.assertIn("INT8", str(ctx.exception))

    def test_tip_ok_with_q8_and_int8(self):
        _touch(self.models / "mmproj-qwen3.5-2b-q8_0.gguf", b"q8")
        _touch(self.dets / "yolov8n_int8_320.onnx", b"int8")
        art = resolve_tip_artifacts(repo=self.repo, models_dir=self.models, detectors_dir=self.dets)
        self.assertEqual(art.run_label, "tip_q4_q8_int8_320")  # parent Q4 tip label
        self.assertEqual(art.mmproj_kind, "q8")
        self.assertEqual(art.detector_kind, "int8_320")
        self.assertFalse(art.diagnostic)

    def test_task8_lora_decoder_gets_tip_lora_label(self):
        _touch(self.models / "mmproj-qwen3.5-2b-q8_0.gguf", b"q8")
        _touch(self.dets / "yolov8n_int8_320.onnx", b"int8")
        lora = self.models / "qwen3.5-2b-task8_lora-q4_k_m.gguf"
        _touch(lora, b"lora")
        art = resolve_tip_artifacts(
            repo=self.repo, models_dir=self.models, detectors_dir=self.dets, decoder=lora
        )
        self.assertEqual(art.run_label, "tip_task8_lora_q4_q8_int8_320")
        self.assertFalse(art.diagnostic)

    def test_f16_requires_diagnostic_flag(self):
        _touch(self.models / "mmproj-qwen3.5-2b-q8_0.gguf", b"q8")
        _touch(self.models / "mmproj-qwen3.5-2b-f16.gguf", b"f16")
        _touch(self.dets / "yolov8n_int8_320.onnx", b"int8")
        with self.assertRaises(TipPreflightError):
            resolve_tip_artifacts(
                repo=self.repo,
                models_dir=self.models,
                detectors_dir=self.dets,
                use_f16_mmproj=True,
                allow_diagnostic_fallback=False,
            )
        art = resolve_tip_artifacts(
            repo=self.repo,
            models_dir=self.models,
            detectors_dir=self.dets,
            use_f16_mmproj=True,
            allow_diagnostic_fallback=True,
        )
        self.assertTrue(art.diagnostic)
        self.assertEqual(art.mmproj_kind, "f16")
        self.assertIn("diagnostic", art.run_label)

    def test_fp_detector_needs_both_flags(self):
        _touch(self.models / "mmproj-qwen3.5-2b-q8_0.gguf", b"q8")
        _touch(self.dets / "yolov8n_320.onnx", b"fp")
        with self.assertRaises(TipPreflightError):
            resolve_tip_artifacts(
                repo=self.repo,
                models_dir=self.models,
                detectors_dir=self.dets,
                allow_fp_detector=True,
                allow_diagnostic_fallback=False,
            )
        art = resolve_tip_artifacts(
            repo=self.repo,
            models_dir=self.models,
            detectors_dir=self.dets,
            allow_fp_detector=True,
            allow_diagnostic_fallback=True,
        )
        self.assertEqual(art.detector_kind, "fp_320")
        self.assertTrue(art.diagnostic)

    def test_manifest_records_hashes_and_label(self):
        _touch(self.models / "mmproj-qwen3.5-2b-q8_0.gguf", b"q8data")
        _touch(self.dets / "yolov8n_int8_320.onnx", b"int8data")
        art = resolve_tip_artifacts(repo=self.repo, models_dir=self.models, detectors_dir=self.dets)
        out = self.root / "out"
        man = build_run_manifest(
            repo=self.repo,
            run_id="live_test",
            out_dir=out,
            artifacts=art,
            mock=True,
        )
        path = write_run_manifest(out / "run_manifest.json", man)
        loaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["schema"], "edgelog_run_manifest_v1")
        self.assertEqual(loaded["run_label"], "tip_q4_q8_int8_320")
        self.assertEqual(
            loaded["artifacts"]["mmproj"]["sha256"],
            sha256_file(self.models / "mmproj-qwen3.5-2b-q8_0.gguf"),
        )
        self.assertEqual(
            loaded["artifacts"]["detector"]["sha256"],
            sha256_file(self.dets / "yolov8n_int8_320.onnx"),
        )
        self.assertFalse(loaded["llama"]["cache_prompt"])
        self.assertTrue(loaded["gate"]["mock"])


if __name__ == "__main__":
    unittest.main()
