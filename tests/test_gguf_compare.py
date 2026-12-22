"""Per-tensor GGUF comparison: find which tensors differ and by how much, without numpy or model files.

The fixtures are tiny GGUF files written by this test, including the recorded failure shape: identical
metadata and tensor table, identical size, a handful of differing F32 values.
"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import compare_gguf as cg  # noqa: E402


def gguf_string(text):
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path, metadata, tensors, alignment=32):
    """Minimal GGUF v3 writer: metadata {key: (value_type, value)}, tensors {name: (type_id, dims, bytes)}."""
    header = GGUF = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, (value_type, value) in metadata.items():
        header += gguf_string(key) + struct.pack("<I", value_type)
        if value_type == cg.STRING_TYPE:
            header += gguf_string(value)
        else:
            fmt, _size = cg.SCALAR_TYPES[value_type]
            header += struct.pack(fmt, value)
    offset = 0
    payloads = []
    for name, (type_id, dims, data) in tensors.items():
        header += gguf_string(name) + struct.pack("<I", len(dims))
        header += b"".join(struct.pack("<Q", dim) for dim in dims)
        header += struct.pack("<IQ", type_id, offset)
        payloads.append(data)
        offset += len(data)
    pad = -len(header) % alignment
    Path(path).write_bytes(header + b"\0" * pad + b"".join(payloads))
    assert header[:4] == GGUF[:4]


def f32(values):
    return struct.pack(f"<{len(values)}f", *values)


class TestReader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 gguf with spaces ")
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_header_metadata_and_tensor_table_are_read(self):
        path = self.dir / "a.gguf"
        write_gguf(path, {"general.architecture": (cg.STRING_TYPE, "qwen35"),
                          "general.alignment": (4, 32),
                          "qwen35.block_count": (4, 25)},
                   {"token_embd.weight": (0, [4, 2], f32([1.0] * 8)),
                    "blk.0.ssm_a": (30, [2], b"\x01\x02\x03\x04")})
        head = cg.read_header(path)
        self.assertEqual(head["gguf_version"], 3)
        self.assertEqual(head["metadata"]["general.architecture"], "qwen35")
        self.assertEqual(head["tensor_count"], 2)
        self.assertEqual(head["tensors"]["token_embd.weight"],
                         {"shape": [4, 2], "type": "F32", "type_id": 0, "offset": 0,
                          "elements": 8, "bytes": 32})
        self.assertEqual(head["tensors"]["blk.0.ssm_a"]["type"], "BF16")
        self.assertEqual(head["data_start"] % 32, 0)

    def test_a_non_gguf_file_is_reported_clearly(self):
        path = self.dir / "not-a-model.bin"
        path.write_bytes(b"this is not a model")
        with self.assertRaisesRegex(cg.GGUFError, "does not start with the GGUF magic"):
            cg.read_header(path)

    def test_a_long_metadata_array_is_summarized_not_dumped(self):
        path = self.dir / "vocab.gguf"
        raw = (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + gguf_string("tokenizer.ggml.tokens")
               + struct.pack("<I", cg.ARRAY_TYPE) + struct.pack("<IQ", cg.STRING_TYPE, 3)
               + gguf_string("a") + gguf_string("b") + gguf_string("c"))
        path.write_bytes(raw + b"\0" * (-len(raw) % 32))
        value = cg.read_header(path)["metadata"]["tokenizer.ggml.tokens"]
        self.assertEqual(value["array_length"], 3)
        self.assertEqual(value["array_first_items"], ["a", "b", "c"])
        self.assertEqual(len(value["array_sha256"]), 64)


class TestComparison(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 gguf compare ")
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.metadata = {"general.architecture": (cg.STRING_TYPE, "qwen35"), "general.alignment": (4, 32)}

    def build_pair(self, tensors_a, tensors_b, metadata_b=None):
        a, b = self.dir / "accepted.gguf", self.dir / "candidate.gguf"
        write_gguf(a, self.metadata, tensors_a)
        write_gguf(b, metadata_b or self.metadata, tensors_b)
        return a, b

    def test_identical_files_report_no_differences(self):
        tensors = {"blk.0.weight": (0, [4], f32([1.5, 2.5, 3.5, 4.5]))}
        a, b = self.build_pair(tensors, dict(tensors))
        report = cg.compare(a, b)
        self.assertTrue(report["metadata"]["identical"])
        self.assertEqual(report["differing_tensors"], {})
        self.assertEqual(report["identical_tensors"], 1)
        self.assertEqual(report["verdict"], "identical tensor data")
        self.assertEqual(report["accepted"]["sha256"], report["candidate"]["sha256"])

    def test_a_few_differing_f32_values_are_located_and_measured(self):
        base = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        changed = list(base)
        changed[1] = 2.0000002
        changed[4] = 5.5
        a, b = self.build_pair(
            {"blk.0.ssm_a": (0, [6], f32(base)), "blk.0.attn_norm.weight": (0, [2], f32([1.0, 1.0]))},
            {"blk.0.ssm_a": (0, [6], f32(changed)), "blk.0.attn_norm.weight": (0, [2], f32([1.0, 1.0]))})
        report = cg.compare(a, b)
        self.assertEqual(report["accepted"]["file_bytes"], report["candidate"]["file_bytes"])
        self.assertNotEqual(report["accepted"]["sha256"], report["candidate"]["sha256"])
        self.assertTrue(report["metadata"]["identical"])
        self.assertEqual(report["tensor_structure_differences"], {})
        self.assertEqual(list(report["differing_tensors"]), ["blk.0.ssm_a"])
        difference = report["differing_tensors"]["blk.0.ssm_a"]
        self.assertEqual(difference["differing_elements"], 2)
        self.assertEqual([example["element"] for example in difference["examples"]], [1, 4])
        self.assertAlmostEqual(difference["max_abs_diff"], 0.5, places=6)
        self.assertEqual(difference["type"], "F32")
        self.assertNotEqual(difference["sha256_a"], difference["sha256_b"])
        self.assertEqual(report["identical_tensors"], 1)
        self.assertIn("1 of 2 tensors differ", report["verdict"])

    def test_bf16_and_f16_differences_are_decoded_to_readable_values(self):
        a, b = self.build_pair(
            {"bf": (30, [2], struct.pack("<HH", 0x3F80, 0x4000)),
             "half": (1, [2], struct.pack("<ee", 1.0, 2.0))},
            {"bf": (30, [2], struct.pack("<HH", 0x3F80, 0x4040)),
             "half": (1, [2], struct.pack("<ee", 1.0, 3.0))})
        report = cg.compare(a, b, file_hash=False)
        bf = report["differing_tensors"]["bf"]
        self.assertEqual(bf["examples"][0], {"element": 1, "accepted": 2.0, "candidate": 3.0})
        half = report["differing_tensors"]["half"]
        self.assertEqual(half["examples"][0]["candidate"], 3.0)
        self.assertNotIn("sha256", report["accepted"])

    def test_structural_differences_are_reported_without_comparing_bytes(self):
        a, b = self.build_pair(
            {"shared": (0, [2], f32([1.0, 2.0])), "only_accepted": (0, [1], f32([9.0]))},
            {"shared": (0, [2, 1], f32([1.0, 2.0])), "only_candidate": (0, [1], f32([9.0]))},
            metadata_b={**self.metadata, "general.architecture": (cg.STRING_TYPE, "clip")})
        report = cg.compare(a, b, file_hash=False)
        self.assertEqual(report["tensor_structure_differences"]["only_accepted"], "only_in_accepted")
        self.assertEqual(report["tensor_structure_differences"]["only_candidate"], "only_in_candidate")
        self.assertEqual(report["tensor_structure_differences"]["shared"]["accepted"]["shape"], [2])
        self.assertFalse(report["metadata"]["identical"])
        self.assertEqual(report["metadata"]["differing"]["general.architecture"],
                         {"accepted": "qwen35", "candidate": "clip"})
        self.assertEqual(report["tensors_compared"], 0)

    def test_metadata_only_mode_skips_tensor_data(self):
        a, b = self.build_pair({"x": (0, [2], f32([1.0, 2.0]))}, {"x": (0, [2], f32([1.0, 3.0]))})
        report = cg.compare(a, b, metadata_only=True, file_hash=False)
        self.assertEqual(report["tensor_data"], "skipped (--metadata-only)")
        self.assertNotIn("differing_tensors", report)
        self.assertIn("skipped", cg.summarize(report))

    def test_examples_are_capped_so_no_tensor_data_is_exported(self):
        a, b = self.build_pair({"x": (0, [8], f32([0.0] * 8))},
                               {"x": (0, [8], f32([float(i + 1) for i in range(8)]))})
        report = cg.compare(a, b, max_examples=3, file_hash=False)
        difference = report["differing_tensors"]["x"]
        self.assertEqual(difference["differing_elements"], 8)
        self.assertEqual(len(difference["examples"]), 3)
        self.assertLess(len(json.dumps(report)), 4000)

    def test_cli_writes_a_report_and_leaves_both_files_untouched(self):
        a, b = self.build_pair({"x": (0, [2], f32([1.0, 2.0]))}, {"x": (0, [2], f32([1.0, 2.5]))})
        before = (a.read_bytes(), b.read_bytes())
        report_path = self.dir / "diagnostics" / "report.json"
        self.assertEqual(cg.main([str(a), str(b), "--report", str(report_path)]), 0)
        saved = json.loads(report_path.read_text())
        self.assertIn("read-only diagnostic", saved["note"])
        self.assertEqual((a.read_bytes(), b.read_bytes()), before)

    def test_cli_reports_an_unreadable_file_without_a_traceback(self):
        broken = self.dir / "broken.gguf"
        broken.write_bytes(b"GGUF")
        self.assertEqual(cg.main([str(broken), str(broken), "--report", str(self.dir / "r.json")]), 1)


if __name__ == "__main__":
    unittest.main()
