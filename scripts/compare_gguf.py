#!/usr/bin/env python3
"""Offline per-tensor comparison of two GGUF files: metadata, tensor digests and small numeric differences.

Written for one open question: a freshly converted decoder has the recorded size and an identical metadata
and tensor table, but a different whole-file SHA-256 (docs/PLATFORM_RUNTIME.md). A whole-file
hash cannot say which tensors differ, so this tool reads both files locally and reports:

  * header/metadata differences (long arrays are summarized by type, count and digest, never dumped),
  * per-tensor shape/type/offset differences and a SHA-256 of each tensor's raw bytes,
  * for differing tensors: how many elements differ, the largest absolute/relative difference and a few
    example values (F32, F16 and BF16 are decoded; other types are shown as raw hex words).

It is read only: no model file is modified, no manifest value is changed and no tensor data is written to
the report. Keep reports and candidate files outside Git.

    python3 scripts/compare_gguf.py ACCEPTED.gguf CANDIDATE.gguf
    python3 scripts/compare_gguf.py A.gguf B.gguf --metadata-only --report ~/EdgeLog_models/diagnostics/meta.json
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import struct
import sys
from pathlib import Path

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

# value_type -> (struct format, size) for scalar metadata values
SCALAR_TYPES = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
                6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}
STRING_TYPE, ARRAY_TYPE = 8, 9

# ggml tensor type -> (name, block elements, bytes per block). Types this project does not use are listed
# as unknown rather than guessed, so an unexpected file is reported instead of mis-sized.
GGML_TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
              6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
              10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
              13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
              24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8),
              28: ("F64", 1, 8), 30: ("BF16", 1, 2)}
CHUNK = 4 * 1024 * 1024


class GGUFError(RuntimeError):
    """The file is not a GGUF file this reader understands."""


class Reader:
    """Sequential little-endian reader over an open binary file."""

    def __init__(self, stream):
        self.stream = stream

    def raw(self, size):
        data = self.stream.read(size)
        if len(data) != size:
            raise GGUFError(f"Unexpected end of file after {self.stream.tell()} bytes")
        return data

    def unpack(self, fmt, size):
        return struct.unpack(fmt, self.raw(size))[0]

    def string(self):
        return self.raw(self.unpack("<Q", 8)).decode("utf-8", errors="replace")

    def value(self, value_type):
        """Metadata value; arrays become a summary so a 150k-token vocabulary never enters the report."""
        if value_type in SCALAR_TYPES:
            fmt, size = SCALAR_TYPES[value_type]
            return self.unpack(fmt, size)
        if value_type == STRING_TYPE:
            return self.string()
        if value_type == ARRAY_TYPE:
            element_type = self.unpack("<I", 4)
            count = self.unpack("<Q", 8)
            digest = hashlib.sha256()
            preview = []
            for index in range(count):
                item = self.value(element_type)
                digest.update(repr(item).encode("utf-8"))
                if index < 4:
                    preview.append(item)
            return {"array_element_type": element_type, "array_length": count,
                    "array_sha256": digest.hexdigest(), "array_first_items": preview}
        raise GGUFError(f"Unknown metadata value type {value_type}")


def type_name(type_id):
    return GGML_TYPES[type_id][0] if type_id in GGML_TYPES else f"unknown_type_{type_id}"


def tensor_bytes(type_id, dims):
    elements = 1
    for dim in dims:
        elements *= dim
    if type_id not in GGML_TYPES:
        return elements, None
    _, block, block_bytes = GGML_TYPES[type_id]
    if elements % block:
        raise GGUFError(f"{elements} elements is not a multiple of the {type_name(type_id)} block size {block}")
    return elements, elements // block * block_bytes


def read_header(path):
    """Header, metadata and tensor table of a GGUF file; no tensor data is read."""
    path = Path(path)
    with path.open("rb") as stream:
        reader = Reader(stream)
        magic = reader.raw(4)
        if magic != GGUF_MAGIC:
            raise GGUFError(f"{path} does not start with the GGUF magic (found {magic!r})")
        version = reader.unpack("<I", 4)
        if version not in (2, 3):
            raise GGUFError(f"{path} has unsupported GGUF version {version}")
        tensor_count = reader.unpack("<Q", 8)
        kv_count = reader.unpack("<Q", 8)
        metadata = {}
        for _ in range(kv_count):
            key = reader.string()
            metadata[key] = reader.value(reader.unpack("<I", 4))
        tensors = {}
        for _ in range(tensor_count):
            name = reader.string()
            dims = [reader.unpack("<Q", 8) for _ in range(reader.unpack("<I", 4))]
            type_id = reader.unpack("<I", 4)
            offset = reader.unpack("<Q", 8)
            elements, nbytes = tensor_bytes(type_id, dims)
            tensors[name] = {"shape": dims, "type": type_name(type_id), "type_id": type_id,
                             "offset": offset, "elements": elements, "bytes": nbytes}
        alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
        if not isinstance(alignment, int) or alignment <= 0:
            raise GGUFError(f"{path} declares an invalid general.alignment {alignment!r}")
        position = stream.tell()
        data_start = position + (-position % alignment)
    return {"path": str(path), "file_bytes": path.stat().st_size, "gguf_version": version,
            "alignment": alignment, "tensor_count": tensor_count, "metadata_count": kv_count,
            "data_start": data_start, "metadata": metadata, "tensors": tensors}


def decode_elements(data, type_id):
    """Values of a raw tensor chunk for the precisions this project converts, else raw words."""
    if type_id == 0:
        return list(struct.unpack(f"<{len(data) // 4}f", data))
    if type_id == 1:
        return list(struct.unpack(f"<{len(data) // 2}e", data))
    if type_id == 30:  # BF16: the high 16 bits of a float32
        words = struct.unpack(f"<{len(data) // 2}H", data)
        return [struct.unpack("<f", struct.pack("<I", word << 16))[0] for word in words]
    width = GGML_TYPES.get(type_id, (None, 1, 1))[2]
    return [data[i:i + width].hex() for i in range(0, len(data), width)]


def element_width(type_id):
    if type_id in (0,):
        return 4
    if type_id in (1, 30):
        return 2
    return GGML_TYPES.get(type_id, (None, 1, 1))[2]


def compare_tensor(stream_a, stream_b, info_a, info_b, data_start_a, data_start_b, max_examples):
    """Digest both copies of one tensor and summarize how the bytes differ, reading in chunks."""
    size = info_a["bytes"]
    digest_a, digest_b = hashlib.sha256(), hashlib.sha256()
    width = element_width(info_a["type_id"])
    step = CHUNK - (CHUNK % max(width, 1))
    differing, examples = 0, []
    max_abs, max_rel = 0.0, 0.0
    stream_a.seek(data_start_a + info_a["offset"])
    stream_b.seek(data_start_b + info_b["offset"])
    position = 0
    while position < size:
        want = min(step, size - position)
        chunk_a, chunk_b = stream_a.read(want), stream_b.read(want)
        if len(chunk_a) != want or len(chunk_b) != want:
            raise GGUFError(f"Tensor {info_a.get('name', '')} is truncated in one of the files")
        digest_a.update(chunk_a)
        digest_b.update(chunk_b)
        if chunk_a != chunk_b:
            values_a = decode_elements(chunk_a, info_a["type_id"])
            values_b = decode_elements(chunk_b, info_b["type_id"])
            for index, (left, right) in enumerate(zip(values_a, values_b)):
                if left == right:
                    continue
                differing += 1
                if isinstance(left, float) and isinstance(right, float):
                    absolute = abs(left - right)
                    max_abs = max(max_abs, absolute)
                    max_rel = max(max_rel, absolute / abs(left) if left else float("inf"))
                if len(examples) < max_examples:
                    examples.append({"element": position // width + index, "accepted": left, "candidate": right})
        position += want
    return {"sha256_a": digest_a.hexdigest(), "sha256_b": digest_b.hexdigest(),
            "identical": digest_a.hexdigest() == digest_b.hexdigest(),
            "differing_elements": differing, "max_abs_diff": max_abs,
            "max_rel_diff": max_rel, "examples": examples}


def compare_metadata(a, b):
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    differing = {key: {"accepted": a[key], "candidate": b[key]}
                 for key in sorted(set(a) & set(b)) if a[key] != b[key]}
    return {"only_in_accepted": only_a, "only_in_candidate": only_b, "differing": differing,
            "identical": not (only_a or only_b or differing)}


def compare(path_a, path_b, *, metadata_only=False, max_examples=8, file_hash=True, hash_file=None):
    """Full comparison report for two GGUF files."""
    head_a, head_b = read_header(path_a), read_header(path_b)
    digest = hash_file or sha256_file
    report = {
        "compared_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "accepted": {k: head_a[k] for k in ("path", "file_bytes", "gguf_version", "alignment",
                                            "tensor_count", "metadata_count", "data_start")},
        "candidate": {k: head_b[k] for k in ("path", "file_bytes", "gguf_version", "alignment",
                                             "tensor_count", "metadata_count", "data_start")},
        "metadata": compare_metadata(head_a["metadata"], head_b["metadata"]),
        "note": "read-only diagnostic; no model file or manifest hash was changed",
    }
    if file_hash:
        report["accepted"]["sha256"] = digest(path_a)
        report["candidate"]["sha256"] = digest(path_b)
    structure = {}
    shared = []
    for name in sorted(set(head_a["tensors"]) | set(head_b["tensors"])):
        info_a, info_b = head_a["tensors"].get(name), head_b["tensors"].get(name)
        if info_a is None or info_b is None:
            structure[name] = "only_in_candidate" if info_a is None else "only_in_accepted"
        elif (info_a["shape"], info_a["type_id"]) != (info_b["shape"], info_b["type_id"]):
            structure[name] = {"accepted": {"shape": info_a["shape"], "type": info_a["type"]},
                               "candidate": {"shape": info_b["shape"], "type": info_b["type"]}}
        elif info_a["bytes"] is None:
            structure[name] = f"unsupported tensor type {info_a['type']}; bytes not computed"
        else:
            shared.append(name)
    report["tensor_structure_differences"] = structure
    report["tensors_compared"] = len(shared)
    if metadata_only:
        report["tensor_data"] = "skipped (--metadata-only)"
        return report
    differences, identical = {}, []
    with Path(path_a).open("rb") as stream_a, Path(path_b).open("rb") as stream_b:
        for name in shared:
            info_a, info_b = head_a["tensors"][name], head_b["tensors"][name]
            info_a = dict(info_a, name=name)
            result = compare_tensor(stream_a, stream_b, info_a, info_b,
                                    head_a["data_start"], head_b["data_start"], max_examples)
            if result["identical"]:
                identical.append(name)
            else:
                differences[name] = dict(result, type=info_a["type"], shape=info_a["shape"],
                                         elements=info_a["elements"])
    report["identical_tensors"] = len(identical)
    report["differing_tensors"] = differences
    report["verdict"] = ("identical tensor data" if not differences else
                         f"{len(differences)} of {len(shared)} tensors differ")
    return report


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(report):
    lines = [f"accepted : {report['accepted']['path']} ({report['accepted']['file_bytes']} bytes)",
             f"candidate: {report['candidate']['path']} ({report['candidate']['file_bytes']} bytes)",
             f"metadata identical: {report['metadata']['identical']}",
             f"tensor structure differences: {len(report['tensor_structure_differences'])}"]
    if isinstance(report.get("tensor_data"), str):
        lines.append(report["tensor_data"])
        return "\n".join(lines)
    lines.append(f"verdict: {report['verdict']}")
    for name, result in list(report["differing_tensors"].items())[:20]:
        lines.append(f"  {name} [{result['type']} {result['shape']}]: "
                     f"{result['differing_elements']} of {result['elements']} elements differ, "
                     f"max abs diff {result['max_abs_diff']:.3e}")
    if len(report["differing_tensors"]) > 20:
        lines.append(f"  ... {len(report['differing_tensors']) - 20} more")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("accepted", type=Path, help="the accepted/reference GGUF file")
    parser.add_argument("candidate", type=Path, help="the freshly converted or copied GGUF file")
    parser.add_argument("--report", type=Path,
                        help="where to write the JSON report (default: ~/EdgeLog_models/diagnostics/, outside Git)")
    parser.add_argument("--metadata-only", action="store_true", help="skip tensor data (fast structural check)")
    parser.add_argument("--no-file-hash", action="store_true", help="skip the whole-file SHA-256 of both files")
    parser.add_argument("--max-examples", type=int, default=8,
                        help="example differing values kept per tensor (small on purpose)")
    args = parser.parse_args(argv)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = (args.report or
                   Path.home() / "EdgeLog_models/diagnostics" / f"gguf_compare_{stamp}.json").expanduser()
    try:
        report = compare(args.accepted, args.candidate, metadata_only=args.metadata_only,
                         max_examples=args.max_examples, file_hash=not args.no_file_hash)
    except (GGUFError, OSError, struct.error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(summarize(report))
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
