"""Regressions for FIX-03/FIX-04 (review findings P2, the reliability review notes):

- strict official replay preflight: a valid SHA-256 for every frame, finite non-boolean timestamps, a finite
  positive FPS, a duration consistent with the frames and event windows really covered by frames; malformed
  manifests produce validation problems instead of incidental exceptions; weaker checks exist only in the
  explicitly labelled diagnostic mode, which `run.py` selects only for DIAGNOSTIC manifests;
- one shared passage validator for the annotation page and the composer: enums, real ordered in-range frame
  boundaries whose files exist, passage-ID agreement. The page's actual /save route answers an invalid save
  with HTTP 400 and writes nothing; the composer reports every excluded candidate instead of dropping it.
"""
import csv
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import inspect_passages  # noqa: E402
import run as run_py  # noqa: E402
from data import compose, verify_stream as verify_stream_mod  # noqa: E402
from data.passage_validation import Problem, validate_inspection_rows, validate_passage_row  # noqa: E402
from data.verify_stream import DIAGNOSTIC, OFFICIAL, load_manifest, verify_stream  # noqa: E402

SMOKE = REPO / "data" / "smoke"
FRAME = (SMOKE / "synthetic_scene.jpg").read_bytes()      # an original 550x368 photo
SHA = hashlib.sha256(FRAME).hexdigest()


def jpeg(size=(800, 600), source=FRAME):
    """A real JPEG of the requested size (streams declare 800x600, so fixtures must really be that size)."""
    from PIL import Image
    buf = io.BytesIO()
    with Image.open(io.BytesIO(source)) as img:
        img.convert("RGB").resize(size).save(buf, "JPEG", quality=92)
    return buf.getvalue()


FRAME_800 = jpeg()
SHA_800 = hashlib.sha256(FRAME_800).hexdigest()


def distinct_jpeg(n, size=(800, 600)):
    """A valid JPEG of the given size whose bytes differ per n (so every frame has its own hash)."""
    from PIL import Image
    buf = io.BytesIO()
    with Image.open(io.BytesIO(FRAME)) as img:
        img.convert("RGB").resize(size).save(buf, "JPEG", quality=60 + (n % 35))
    return buf.getvalue()
TRUNCATED = FRAME_800[:len(FRAME_800) // 2]                  # decodes on open(), fails on load()
NOT_AN_IMAGE = bytes(range(256)) * 40                        # non-empty, not an image at all
CANDIDATE_FIELDS = ["passage_id", "recording", "sequence", "portal", "direction", "session", "camera", "part",
                    "recording_day", "subject_id", "gt_first_frame", "gt_last_frame", "gt_labelled_frames",
                    "gt_span_s", "gap_from_previous_s", "overlapping_subjects", "recording_first_frame",
                    "recording_last_frame"]


def codes(problems):
    return [p.code for p in problems]


# --------------------------------------------------------------------------------------------------------
# fixtures


def official_stream(root, n=60, fps=30.0, hashes=True, events=True):
    """A stream manifest exactly as the composer writes one, with its 800x600 frame files on disk."""
    (root / "f").mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(n):
        (root / "f" / f"{i:04d}.jpg").write_bytes(FRAME_800)
        frame = {"t": round(i / fps, 4), "path": f"f/{i:04d}.jpg"}
        if hashes:
            frame["sha256"] = SHA_800
        frames.append(frame)
    stream = {"stream_id": "official_test", "purpose": "evaluation stream", "fps": fps, "width": 800,
              "height": 600, "duration_s": round(n / fps, 3), "frames": frames, "events": []}
    if events:
        stream["events"] = [{"event_id": "e000", "subject_id": "0001", "passage_id": "P1E_S1_C1#000",
                             "entry_t": round(10 / fps, 3), "exit_t": round(40 / fps, 3),
                             "pattern": "single", "window_source": "inspected"}]
    return stream


def capture_stream(root, n=20, fps=15.06):
    """A capture-timestamp diagnostic stream: irregular t, duration == last t, no recorded hashes/events
    (the convention documented in data/manifests/streams/campus_dryrun_20261016.json)."""
    (root / "c").mkdir(parents=True, exist_ok=True)
    frames, t = [], 0.0
    for i in range(n):
        (root / "c" / f"{i:06d}.jpg").write_bytes(FRAME_800)
        frames.append({"t": round(t, 3), "path": f"c/{i:06d}.jpg"})
        t += 0.028 if i % 3 else 0.12          # auto-exposure makes real capture intervals irregular
    return {"stream_id": "capture_test", "purpose": "DIAGNOSTIC dry run on real camera frames",
            "fps": fps, "width": 800, "height": 600, "duration_s": frames[-1]["t"], "frames": frames}


def candidate(passage_id, subject_id="0001", recording="P1E_S1_C1", gt=(20, 30), bounds=(0, 199),
              overlapping="", day="2010-04-16", portal="P1", direction="E", camera="1"):
    return {"passage_id": passage_id, "recording": recording, "sequence": recording[:-3],
            "portal": portal, "direction": direction, "session": "1", "camera": camera, "part": "",
            "recording_day": day, "subject_id": subject_id, "gt_first_frame": str(gt[0]),
            "gt_last_frame": str(gt[1]), "gt_labelled_frames": str(gt[1] - gt[0] + 1), "gt_span_s": "1.0",
            "gap_from_previous_s": "", "overlapping_subjects": overlapping,
            "recording_first_frame": str(bounds[0]), "recording_last_frame": str(bounds[1])}


def inspection(usable="yes", second="no", first="10", last="40", pid="P1E_S1_C1#000"):
    return {"passage_id": pid, "usable": usable, "second_person": second, "first_visible_frame": first,
            "last_visible_frame": last, "note": "", "inspector": "tester",
            "inspected_at": "2026-10-23T12:00:00"}


def write_candidates(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CANDIDATE_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return path


# --------------------------------------------------------------------------------------------------------
# FIX-03: strict official replay preflight


class TestOfficialPreflight(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def verify(self, stream, **kw):
        return verify_stream(stream, self.root, **kw)

    def test_intact_official_stream_passes_and_reports_its_mode(self):
        problems, stats = self.verify(official_stream(self.root))
        self.assertEqual(problems, [])
        self.assertEqual(stats["mode"], OFFICIAL)
        self.assertEqual(stats["hash_checked"], 60)
        self.assertEqual(stats["hash_missing"], 0)
        self.assertEqual(stats["events"], 1)
        self.assertEqual(stats["frames"], 60)

    def test_every_frame_needs_a_recorded_hash_in_official_mode(self):
        no_hashes = official_stream(self.root, hashes=False)
        problems, stats = self.verify(no_hashes)
        self.assertEqual(stats["hash_checked"], 0)
        self.assertEqual(len(problems), 50 + 1)                   # all 60 frames, truncated at max_problems
        self.assertTrue(all("no recorded sha256" in p or "not shown" in p for p in problems), problems)
        self.assertEqual(self.verify(no_hashes, mode=DIAGNOSTIC)[0], [],
                         "the weaker diagnostic mode still accepts unhashed frames")

        one_missing = official_stream(self.root)
        del one_missing["frames"][17]["sha256"]
        problems, stats = self.verify(one_missing)
        self.assertEqual(problems, ["frame 17: no recorded sha256 for f/0017.jpg "
                                    "(official replay verifies every frame)"])
        self.assertEqual(stats["hash_missing"], 1)

    def test_malformed_hashes_are_rejected_in_both_modes(self):
        for bad in ("not-a-hash", SHA[:-1], SHA.upper(), SHA + "ab", 12345, ["x" * 64], True):
            stream = official_stream(self.root)
            stream["frames"][3]["sha256"] = bad
            for mode in (OFFICIAL, DIAGNOSTIC):
                with self.subTest(hash=bad, mode=mode):
                    problems, _ = self.verify(stream, mode=mode)
                    self.assertTrue(any("sha256 must be 64 lowercase hex" in p for p in problems), problems)

    def test_mismatching_hash_still_blocks(self):
        stream = official_stream(self.root)
        (self.root / "f" / "0008.jpg").write_bytes(FRAME_800[:-10] + b"tampered!!")
        self.assertTrue(any("SHA-256 mismatch" in p for p in self.verify(stream)[0]))

    def test_non_finite_and_non_numeric_timestamps_are_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf"), True, False, "0.5", None, [0.5], -1):
            stream = official_stream(self.root)
            stream["frames"][5]["t"] = value
            for mode in (OFFICIAL, DIAGNOSTIC):
                with self.subTest(t=value, mode=mode):
                    problems, _ = self.verify(stream, mode=mode)
                    self.assertTrue(any(p.startswith("frame 5: invalid timestamp") for p in problems), problems)

    def test_nan_timestamp_does_not_slip_through_the_ordering_comparison(self):
        # the reproduced finding: NaN compares false against everything, so it used to pass unnoticed
        stream = official_stream(self.root)
        stream["frames"][5]["t"] = float("nan")
        problems, _ = self.verify(stream)
        self.assertTrue(problems)
        self.assertTrue(all(not math.isnan(f["t"]) for f in stream["frames"] if isinstance(f["t"], float)
                            and f is not stream["frames"][5]))

    def test_fps_must_be_finite_and_positive(self):
        for value in (None, 0, -5, float("nan"), float("inf"), "30", True):
            stream = official_stream(self.root)
            if value is None:
                del stream["fps"]
            else:
                stream["fps"] = value
            with self.subTest(fps=value):
                problems, _ = self.verify(stream)
                self.assertTrue(any("fps must be a finite positive number" in p for p in problems), problems)

    def test_duration_must_be_consistent_with_the_frames(self):
        stream = official_stream(self.root)
        last_t = stream["frames"][-1]["t"]
        ok_cases = {"capture convention (duration == last t)": last_t,
                    "composer convention (last t + one frame)": round(last_t + 1 / 30, 3)}
        for name, duration in ok_cases.items():
            stream["duration_s"] = duration
            with self.subTest(name):
                self.assertEqual(self.verify(stream)[0], [])
        bad_cases = {"ends before the last frame": round(last_t - 0.5, 3),
                     "far beyond the last frame": round(last_t + 5, 3),
                     "zero": 0, "negative": -2.0, "text": "2.0", "nan": float("nan")}
        for name, duration in bad_cases.items():
            stream["duration_s"] = duration
            with self.subTest(name):
                problems, _ = self.verify(stream)
                self.assertTrue(any("duration_s" in p for p in problems), (name, problems))
        del stream["duration_s"]
        self.assertTrue(any("duration_s missing" in p for p in self.verify(stream)[0]))
        self.assertEqual(self.verify(stream, mode=DIAGNOSTIC)[0], [],
                         "a diagnostic stream may omit the declared duration")

    def test_event_windows_must_be_valid_and_covered_by_frames(self):
        base = official_stream(self.root)
        cases = {
            "after the end": [{"event_id": "e000", "entry_t": 1.5, "exit_t": 9.0}],
            "reversed": [{"event_id": "e000", "entry_t": 1.5, "exit_t": 1.0}],
            "negative": [{"event_id": "e000", "entry_t": -1.0, "exit_t": 0.5}],
            "nan": [{"event_id": "e000", "entry_t": float("nan"), "exit_t": 0.5}],
            "text": [{"event_id": "e000", "entry_t": "0.1", "exit_t": 0.5}],
            "no id": [{"event_id": None, "entry_t": 0.1, "exit_t": 0.5}],
            "duplicate id": [{"event_id": "e000", "entry_t": 0.1, "exit_t": 0.5},
                             {"event_id": "e000", "entry_t": 0.6, "exit_t": 0.9}],
            "not an object": ["e000"],
            "not a list": {"event_id": "e000"},
        }
        for name, events in cases.items():
            if isinstance(events, list):     # FIX-04: an inspected window, so only the broken field is tested
                events = [{**e, "window_source": "inspected"} if isinstance(e, dict) else e for e in events]
            stream = {**base, "events": events}
            with self.subTest(name):
                self.assertTrue(self.verify(stream)[0], name)

    def test_an_event_in_a_frame_gap_is_not_covered(self):
        stream = official_stream(self.root, n=20)                 # frames 0.0 .. 0.6333 s
        stream["frames"] += [{"t": round(2.0 + i / 30, 4), "path": f"f/{i:04d}.jpg", "sha256": SHA_800}
                             for i in range(20)]
        stream["duration_s"] = round(stream["frames"][-1]["t"] + 1 / 30, 3)
        stream["events"] = [{"event_id": "e000", "entry_t": 1.0, "exit_t": 1.5, "window_source": "inspected"}]
        problems, _ = self.verify(stream)
        self.assertEqual(problems, ["event e000: no stream frame lies inside 1.0..1.5"])

    def test_malformed_manifests_report_validation_problems_not_exceptions(self):
        bad_manifests = {
            "not an object": [1, 2, 3],
            "frames not a list": {"fps": 30, "duration_s": 1.0, "frames": {"t": 0}},
            "frame not an object": {"fps": 30, "duration_s": 1.0, "frames": ["f/0000.jpg"]},
            "path not a string": {"fps": 30, "duration_s": 1.0, "frames": [{"t": 0, "path": 7}]},
            "no frames key": {"fps": 30, "duration_s": 1.0},
            "empty frames": {"fps": 30, "duration_s": 1.0, "frames": []},
            "frame without path": {"fps": 30, "duration_s": 1.0, "frames": [{"t": 0}]},
            "events not a list": {"fps": 30, "duration_s": 1.0, "frames": [], "events": "e000"},
        }
        for name, manifest in bad_manifests.items():
            with self.subTest(name):
                problems, stats = self.verify(manifest)
                self.assertTrue(problems, name)
                self.assertTrue(all(isinstance(p, str) for p in problems))
                self.assertEqual(stats["mode"], OFFICIAL)
        missing = self.root / "nope.json"
        self.assertTrue(any("cannot be read" in p for p in verify_stream(missing, self.root)[0]))
        broken = self.root / "broken.json"
        broken.write_text("{not json")
        self.assertTrue(any("not valid JSON" in p for p in verify_stream(broken, self.root)[0]))

    def test_official_mode_cannot_skip_hash_verification(self):
        stream = official_stream(self.root)
        (self.root / "f" / "0008.jpg").write_bytes(FRAME_800[:-10] + b"tampered!!")
        problems, stats = self.verify(stream, check_hash=False)
        self.assertTrue(any("cannot skip SHA-256" in p for p in problems), problems)
        self.assertTrue(any("SHA-256 mismatch" in p for p in problems), "hashes are still verified")
        self.assertEqual(stats["hash_checked"], 60)
        # the weaker option stays available for explicitly diagnostic verification only
        self.assertEqual(verify_stream(stream, self.root, check_hash=False, mode=DIAGNOSTIC)[1]["hash_checked"], 0)

    def test_unknown_mode_is_a_programming_error(self):
        with self.assertRaises(ValueError):
            verify_stream(official_stream(self.root), self.root, mode="lenient")

    def test_capture_timestamp_diagnostic_stream_keeps_its_timing_convention(self):
        stream = capture_stream(self.root)
        self.assertEqual(verify_stream(stream, self.root, mode=DIAGNOSTIC)[0], [])
        official_problems, _ = verify_stream(stream, self.root)
        self.assertTrue(all("no recorded sha256" in p for p in official_problems), official_problems)

    def test_recorded_campus_diagnostic_manifest_remains_structurally_valid(self):
        # the supplied 1,777-frame capture manifest: its frames are not on this machine, so the only problems
        # may be unreadable files - no timing, FPS, duration or event problems in either mode
        path = REPO / "data" / "manifests" / "streams" / "campus_dryrun_20261016.json"
        if not path.exists():
            self.skipTest("campus dry-run manifest not present")
        for mode in (DIAGNOSTIC, OFFICIAL):
            problems, stats = verify_stream(path, self.root, max_problems=5000, mode=mode)
            with self.subTest(mode=mode):
                self.assertEqual(stats["frames"], 1777)
                self.assertEqual(stats["missing"], 1777)
                self.assertTrue(all("missing or unreadable" in p for p in problems),
                                [p for p in problems if "missing or unreadable" not in p][:5])


class TestFrameImageValidation(unittest.TestCase):
    """A recorded hash proves the bytes are the expected ones; it does not prove they are a usable frame."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def corrupt_frame(self, data, index=8):
        """Replace one frame file and record the hash of the *replacement*, so hashing alone cannot notice."""
        stream = official_stream(self.root)
        (self.root / "f" / f"{index:04d}.jpg").write_bytes(data)
        stream["frames"][index]["sha256"] = hashlib.sha256(data).hexdigest()
        return stream

    def test_nonempty_invalid_jpeg_with_a_matching_hash_is_blocked(self):
        stream = self.corrupt_frame(NOT_AN_IMAGE)
        problems, stats = verify_stream(stream, self.root)
        self.assertEqual([p for p in problems if "SHA-256" in p], [], "the hash matches: only decoding sees it")
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("f/0008.jpg does not decode as an image", problems[0])
        self.assertEqual(stats["hash_checked"], 60)
        self.assertEqual((stats["image_checked"], stats["image_failed"]), (59, 1))
        self.assertEqual(stats["image_validation"], "pillow")

    def test_truncated_jpeg_with_a_matching_hash_is_blocked_in_both_modes(self):
        stream = self.corrupt_frame(TRUNCATED)
        for mode in (OFFICIAL, DIAGNOSTIC):
            with self.subTest(mode=mode):
                problems, stats = verify_stream(stream, self.root, mode=mode)
                self.assertTrue(any("does not decode as an image" in p for p in problems), problems)
                self.assertTrue(any("truncated" in p.lower() for p in problems), problems)
                self.assertEqual(stats["image_failed"], 1)

    def test_official_mode_cannot_skip_image_validation(self):
        stream = self.corrupt_frame(NOT_AN_IMAGE)
        problems, stats = verify_stream(stream, self.root, check_images=False)
        self.assertTrue(any("cannot skip frame image validation" in p for p in problems), problems)
        self.assertTrue(any("does not decode as an image" in p for p in problems), "images are still decoded")
        # the weaker option stays available for explicitly diagnostic verification only
        diag_problems, diag_stats = verify_stream(stream, self.root, check_images=False, mode=DIAGNOSTIC)
        self.assertEqual(diag_problems, [])
        self.assertEqual((diag_stats["image_checked"], diag_stats["image_validation"]), (0, "off"))

    def test_original_dataset_and_camera_jpegs_are_accepted_unchanged(self):
        # no format, quality or colour rule: the supplied original photos pass as they are
        for name, size in (("synthetic_person_1.jpg", (640, 425)), ("synthetic_page.jpg", (640, 488))):
            data = (SMOKE / name).read_bytes()
            (self.root / "orig").mkdir(exist_ok=True)
            (self.root / "orig" / name).write_bytes(data)
            stream = {"stream_id": "orig", "fps": 30, "width": size[0], "height": size[1], "duration_s": 0.1,
                      "frames": [{"t": i / 30, "path": f"orig/{name}",
                                  "sha256": hashlib.sha256(data).hexdigest()} for i in range(3)]}
            with self.subTest(name):
                problems, stats = verify_stream(stream, self.root, strict_declared_inputs=True)
                self.assertEqual(problems, [])
                self.assertEqual(stats["frame_sizes"], [f"{size[0]}x{size[1]}"])
                self.assertEqual(stats["unique_frame_files"], 1, "each distinct file is read and decoded once")
                self.assertEqual(stats["image_checked"], 3)

    def test_mixed_frame_sizes_are_reported(self):
        stream = self.corrupt_frame(jpeg((640, 480)))
        problems, stats = verify_stream(stream, self.root)
        self.assertTrue(any("frames do not all have the same size" in p for p in problems), problems)
        self.assertEqual(sorted(stats["frame_sizes"]), ["640x480", "800x600"])

    def test_declared_resolution_is_enforced_for_official_inputs(self):
        stream = official_stream(self.root)
        stream.update(width=1920, height=1080)
        self.assertEqual(verify_stream(stream, self.root)[0], [],
                         "the library default stays compatible with callers that declare a nominal size")
        problems, _ = verify_stream(stream, self.root, strict_declared_inputs=True)
        self.assertEqual(problems, ["frames are 800x600 but the manifest declares 1920x1080 (e.g. f/0000.jpg)"])
        for bad in ({"width": "800"}, {"height": 0}, {"width": None}, {"height": True}):
            stream = {**official_stream(self.root), **bad}
            with self.subTest(bad):
                self.assertTrue(any("width/height must be positive integers" in p
                                    for p in verify_stream(stream, self.root)[0]))

    def test_unavailable_pillow_is_reported_and_only_blocks_official_inputs(self):
        stream = official_stream(self.root)
        with mock.patch.object(verify_stream_mod, "_image_decoder",
                               return_value=(None, "Pillow is not installed (x); install Pillow")):
            problems, stats = verify_stream(stream, self.root)
            self.assertEqual(problems, [], "existing callers and hosts without Pillow are not broken")
            self.assertEqual(stats["image_validation"], "unavailable")
            strict, _ = verify_stream(stream, self.root, strict_declared_inputs=True)
            self.assertEqual(strict, ["frame images cannot be validated: Pillow is not installed (x); "
                                      "install Pillow"])


class TestVerifyStreamCli(unittest.TestCase):
    """The CLI preflight path operators actually run: python -m data.verify_stream ..."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def run_cli(self, *extra, stream=None):
        path = self.root / "stream.json"
        path.write_text(json.dumps(stream if stream is not None else official_stream(self.root)))
        cmd = [sys.executable, "-B", "-m", "data.verify_stream", str(path), "--data-root", str(self.root)]
        return subprocess.run(cmd + list(extra), cwd=REPO / "src", capture_output=True, text=True)

    def test_intact_official_stream_exits_zero(self):
        done = self.run_cli()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("OK", done.stdout)
        self.assertIn("'image_validation': 'pillow'", done.stdout)
        self.assertIn("'frame_sizes': ['800x600']", done.stdout)

    def test_invalid_jpeg_with_a_matching_hash_blocks_the_cli(self):
        stream = official_stream(self.root)
        (self.root / "f" / "0003.jpg").write_bytes(NOT_AN_IMAGE)
        stream["frames"][3]["sha256"] = hashlib.sha256(NOT_AN_IMAGE).hexdigest()
        blocked = self.run_cli(stream=stream)
        self.assertEqual(blocked.returncode, 1, blocked.stdout + blocked.stderr)
        self.assertIn("does not decode as an image", blocked.stdout)
        self.assertIn("BLOCKED: 1 problem(s)", blocked.stdout)

    def test_declared_resolution_mismatch_blocks_the_cli(self):
        stream = official_stream(self.root)
        stream.update(width=1280, height=720)
        blocked = self.run_cli(stream=stream)
        self.assertEqual(blocked.returncode, 1, blocked.stdout + blocked.stderr)
        self.assertIn("the manifest declares 1280x720", blocked.stdout)

    def test_malformed_manifest_file_is_a_controlled_cli_failure(self):
        for name, text in (("invalid JSON", "{not json"), ("top-level list", "[1, 2, 3]")):
            path = self.root / "bad.json"
            path.write_text(text)
            cmd = [sys.executable, "-B", "-m", "data.verify_stream", str(path), "--data-root", str(self.root)]
            done = subprocess.run(cmd, cwd=REPO / "src", capture_output=True, text=True)
            with self.subTest(name):
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                self.assertEqual(done.stderr, "", "a malformed manifest is a reported problem, not a traceback")
                self.assertIn("PROBLEM:", done.stdout)

    def test_weakening_flags_need_diagnostic_mode(self):
        for flag in ("--no-hash", "--no-image-check"):
            with self.subTest(flag):
                refused = self.run_cli(flag)
                self.assertEqual(refused.returncode, 2)
                self.assertIn("--mode diagnostic", refused.stderr)
                diagnostic = self.run_cli(flag, "--mode", "diagnostic")
                self.assertEqual(diagnostic.returncode, 0, diagnostic.stdout + diagnostic.stderr)
                self.assertIn("DIAGNOSTIC verification", diagnostic.stdout)


class TestBaselineEntrypointPreflight(unittest.TestCase):
    """The real entry point: `python run.py baseline --stream <manifest> --mock-vlm 0.01`.

    A malformed manifest must end as a structured blocked_preflight run (exit 1, run manifest written, no
    scheduler or model), not a traceback. Nothing is written into the repository's own results/: REPO is
    pointed at a temporary copy holding only the prompt file the run needs.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.repo = self.tmp / "repo"
        prompts = self.repo / "configs" / "prompts"
        prompts.mkdir(parents=True)
        shutil.copy(REPO / "configs" / "prompts" / "b0_people_v1.txt", prompts)
        self.data_root = self.tmp / "data"
        self.data_root.mkdir()

    def baseline(self, *extra):
        """Run the actual CLI in-process; returns (exit_code, [run folders])."""
        import runtime
        argv = ["run.py", "baseline", "--config", str(REPO / "configs" / "b0_teacher.yaml"),
                "--mock-vlm", "0.01", *extra]
        with mock.patch.object(run_py, "REPO", self.repo), \
             mock.patch.dict(os.environ, {"EDGELOG_DATA_ROOT": str(self.data_root)}), \
             mock.patch.object(sys, "argv", argv), \
             mock.patch.object(runtime, "Runtime", side_effect=AssertionError("no model may be loaded")), \
             mock.patch("builtins.print"), \
             self.assertRaises(SystemExit) as cm:
            run_py.main()
        runs = sorted(p for p in (self.repo / "results").iterdir()) if (self.repo / "results").exists() else []
        return cm.exception.code, runs

    def blocked(self, *extra):
        code, runs = self.baseline(*extra)
        self.assertEqual(code, 1)
        self.assertEqual(len(runs), 1, runs)
        manifest = json.loads((runs[0] / "run_manifest.json").read_text())
        self.assertEqual(manifest["run_completion_status"], "blocked_preflight")
        self.assertFalse(manifest["preflight"]["ok"])
        self.assertEqual(sorted(p.name for p in runs[0].iterdir()), ["client.log", "run_manifest.json"],
                         "a blocked run starts no scheduler, sink or model")
        return manifest, runs[0]

    def write_stream(self, stream):
        path = self.tmp / "stream.json"
        path.write_text(json.dumps(stream))
        return path

    def test_invalid_json_manifest_is_a_structured_blocked_run(self):
        path = self.tmp / "broken.json"
        path.write_text("{not json")
        manifest, run_dir = self.blocked("--stream", str(path))
        self.assertIn("not valid JSON", manifest["termination_reason"])
        self.assertTrue(any("not valid JSON" in p for p in manifest["preflight"]["problems"]))
        self.assertIn("unidentified_stream", run_dir.name)
        self.assertIn("PREFLIGHT PROBLEM", (run_dir / "client.log").read_text())

    def test_top_level_list_manifest_is_a_structured_blocked_run(self):
        manifest, _ = self.blocked("--stream", str(self.write_stream([1, 2, 3])))
        self.assertIn("manifest must be a JSON object", manifest["termination_reason"])

    def test_missing_stream_file_is_a_structured_blocked_run(self):
        manifest, _ = self.blocked("--stream", str(self.tmp / "absent.json"))
        self.assertIn("cannot be read", manifest["termination_reason"])
        self.assertIsNone(manifest["stream_manifest_sha256"])

    def test_missing_stream_id_is_a_structured_blocked_run(self):
        stream = official_stream(self.data_root)
        del stream["stream_id"]
        manifest, run_dir = self.blocked("--stream", str(self.write_stream(stream)))
        self.assertTrue(any("stream_id missing" in p for p in manifest["preflight"]["problems"]))
        self.assertEqual(manifest["stream_id"], run_py.UNIDENTIFIED_STREAM_ID)
        self.assertIn("unidentified_stream", run_dir.name)

    def test_unsafe_stream_id_cannot_escape_the_results_folder(self):
        stream = official_stream(self.data_root)
        stream["stream_id"] = "../../escaped stream"
        manifest, run_dir = self.blocked("--stream", str(self.write_stream(stream)))
        self.assertTrue(any("not a plain identifier" in p for p in manifest["preflight"]["problems"]))
        self.assertEqual(run_dir.parent, self.repo / "results")
        self.assertNotIn("..", run_dir.name)
        self.assertEqual(run_dir.name, f"diag_escaped_stream_{manifest['run_id'].split('_')[-2]}_"
                                       f"{manifest['run_id'].split('_')[-1]}")

    def test_invalid_jpeg_with_a_matching_hash_blocks_the_baseline_run(self):
        stream = official_stream(self.data_root)
        (self.data_root / "f" / "0004.jpg").write_bytes(NOT_AN_IMAGE)
        stream["frames"][4]["sha256"] = hashlib.sha256(NOT_AN_IMAGE).hexdigest()
        path = self.write_stream(stream)
        manifest, _ = self.blocked("--stream", str(path))
        self.assertIn("does not decode as an image", manifest["termination_reason"])
        self.assertEqual(manifest["preflight"]["mode"], "official")
        self.assertTrue(manifest["preflight"]["official"])
        self.assertEqual(manifest["preflight"]["stats"]["image_failed"], 1)
        self.assertEqual(manifest["stream_manifest_sha256"],
                         hashlib.sha256(path.read_bytes()).hexdigest())

    def test_declared_resolution_mismatch_blocks_the_baseline_run(self):
        stream = official_stream(self.data_root)
        stream.update(width=1920, height=1080)
        manifest, _ = self.blocked("--stream", str(self.write_stream(stream)))
        self.assertIn("the manifest declares 1920x1080", manifest["termination_reason"])

    def test_valid_official_stream_runs_and_records_the_manifest_hash(self):
        path = self.write_stream(official_stream(self.data_root))
        code, runs = self.baseline("--stream", str(path))
        self.assertEqual(code, 0)
        manifest = json.loads((runs[0] / "run_manifest.json").read_text())
        self.assertEqual(manifest["run_completion_status"], "completed")
        self.assertEqual(manifest["stream_manifest_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(manifest["evidence_scope"], "diagnostic_mock_vlm", "a mock run is never B0 evidence")
        preflight = manifest["preflight"]
        self.assertTrue(preflight["ok"])
        self.assertEqual(preflight["mode"], "official")
        stats = preflight["stats"]
        self.assertEqual(stats["hash_checked"], stats["frames"])
        self.assertEqual(stats["image_checked"], stats["frames"])
        self.assertEqual(stats["hash_missing"], 0)
        self.assertEqual(stats["image_failed"], 0)
        self.assertEqual(stats["frame_sizes"], ["800x600"])
        self.assertEqual(stats["image_validation"], "pillow")
        self.assertTrue((runs[0] / "jobs.jsonl").exists(), "the run really went through the scheduler")


class TestStreamLoadingForRuns(unittest.TestCase):
    def test_load_manifest_reports_instead_of_raising(self):
        tmp = Path(tempfile.mkdtemp())
        bad = tmp / "bad.json"
        bad.write_text("{nope")
        self.assertEqual(load_manifest(bad)[0], None)
        self.assertTrue(load_manifest(bad)[1][0].endswith(")"))
        self.assertEqual(load_manifest(tmp / "absent.json")[0], None)
        self.assertEqual(load_manifest([1])[0], None)
        good = {"stream_id": "s", "frames": []}
        self.assertEqual(load_manifest(good), (good, []))

    def test_stream_id_is_required_and_kept_a_plain_identifier(self):
        tmp = Path(tempfile.mkdtemp())
        path = tmp / "s.json"
        path.write_text(json.dumps({"frames": []}))
        stream, problems = run_py.load_stream_for_run(path)
        self.assertEqual(stream["stream_id"], run_py.UNIDENTIFIED_STREAM_ID)
        self.assertTrue(any("stream_id missing" in p for p in problems))
        path.write_text(json.dumps({"stream_id": "b0_P1E_C1_v1", "frames": []}))
        self.assertEqual(run_py.load_stream_for_run(path), ({"stream_id": "b0_P1E_C1_v1", "frames": []}, []))
        path.write_text(json.dumps({"stream_id": "../x y", "frames": []}))
        stream, problems = run_py.load_stream_for_run(path)
        self.assertEqual(stream["stream_id"], "x_y")
        self.assertTrue(any("not a plain identifier" in p for p in problems))
        path.write_text(json.dumps({"stream_id": "...", "frames": []}))
        self.assertEqual(run_py.load_stream_for_run(path)[0]["stream_id"], run_py.UNIDENTIFIED_STREAM_ID)


class TestPreflightModeSelection(unittest.TestCase):
    def test_official_streams_get_the_strict_preflight(self):
        self.assertEqual(run_py.preflight_mode({"stream_id": "s", "purpose": "evaluation stream"}), "official")
        self.assertEqual(run_py.preflight_mode({"stream_id": "s"}), "official")

    def test_only_explicitly_diagnostic_manifests_get_the_weaker_one(self):
        for purpose in ("DIAGNOSTIC dry run of the B0 pipeline on real camera frames; not evaluation data",
                        "DIAGNOSTIC provisional stream (uninspected passages)",
                        "diagnostic provisional stream"):
            with self.subTest(purpose=purpose):
                self.assertEqual(run_py.preflight_mode({"stream_id": "s", "purpose": purpose}), "diagnostic")


# --------------------------------------------------------------------------------------------------------
# FIX-04: one shared passage validator


class TestSharedPassageValidator(unittest.TestCase):
    def setUp(self):
        self.candidate = candidate("P1E_S1_C1#000")

    def test_valid_rows_including_a_crowded_passage(self):
        self.assertEqual(validate_passage_row(inspection(), self.candidate), [])
        self.assertEqual(validate_passage_row(inspection(second="yes"), self.candidate), [],
                         "a second person in view is a valid label (guide, Task 1), not an invalid row")
        self.assertEqual(validate_passage_row(inspection(usable="no", first="", last=""), self.candidate), [],
                         "an unusable passage needs no boundaries")
        self.assertEqual(validate_passage_row({**inspection(), "first_visible_frame": 10,
                                               "last_visible_frame": 40}, self.candidate), [],
                         "integer boundaries are accepted as well as the page's text")

    def test_each_failure_has_a_stable_code(self):
        cases = {
            "usable_invalid": inspection(usable="maybe"),
            "second_person_invalid": inspection(second="maybe"),
            "boundary_missing": inspection(first=""),
            "boundary_not_integer": inspection(first="ten"),
            "boundary_out_of_range": inspection(last="500"),
            "boundary_order": inspection(first="40", last="10"),
        }
        for code, row in cases.items():
            with self.subTest(code):
                self.assertIn(code, codes(validate_passage_row(row, self.candidate)))

    def test_passage_id_must_match_the_selected_candidate(self):
        problems = validate_passage_row(inspection(pid="P1E_S1_C1#099"), self.candidate,
                                        expect_passage_id="P1E_S1_C1#099")
        self.assertEqual(codes(problems), ["passage_id_mismatch"])
        self.assertIn("does not match the selected passage", problems[0].message)
        two_ids = validate_passage_row(inspection(pid="P1E_S1_C1#098"), self.candidate,
                                       expect_passage_id="P1E_S1_C1#099")
        self.assertEqual(codes(two_ids), ["passage_id_mismatch", "passage_id_mismatch"],
                         "a row saved under a different id than it carries is reported twice")
        self.assertEqual(validate_passage_row(inspection(), self.candidate,
                                              expect_passage_id="P1E_S1_C1#000"), [])

    def test_boundaries_must_point_at_real_frame_files_when_a_frame_root_is_given(self):
        root = Path(tempfile.mkdtemp())
        (root / "P1E_S1_C1").mkdir()
        for n in (10, 40):
            (root / "P1E_S1_C1" / f"{n:08d}.jpg").write_bytes(FRAME)
        self.assertEqual(validate_passage_row(inspection(), self.candidate, frames_root=root), [])
        problems = validate_passage_row(inspection(last="41"), self.candidate, frames_root=root)
        self.assertEqual(codes(problems), ["frame_file_missing"])
        self.assertIn("P1E_S1_C1/00000041.jpg", problems[0].message)

    def test_malformed_rows_and_candidates_are_reported_not_raised(self):
        self.assertEqual(codes(validate_passage_row("yes", self.candidate)), ["row_not_a_mapping"])
        self.assertEqual(codes(validate_passage_row(inspection(), ["candidate"])), ["candidate_not_a_mapping"])
        broken = {**self.candidate, "recording_last_frame": ""}
        self.assertIn("candidate_bounds_invalid", codes(validate_passage_row(inspection(), broken)))
        no_recording = {**self.candidate, "recording": ""}
        self.assertIn("candidate_recording_missing",
                      codes(validate_passage_row(inspection(), no_recording, frames_root=Path("/nope"))))

    def test_table_audit_flags_unknown_ids(self):
        bad = validate_inspection_rows({"P1E_S9_C9#000": inspection()}, [self.candidate])
        self.assertEqual(codes(bad["P1E_S9_C9#000"]), ["passage_id_unknown"])

    def test_page_and_composer_report_the_same_problems(self):
        row = inspection(first="ten", last="500", second="maybe")
        composer = compose.inspection_problems(row, self.candidate)
        _, _, _, page = inspect_passages.validate_save(
            {"idx": "0", "dir": "1", "pid": "P1E_S1_C1#000", "usable": "yes", "second": "maybe",
             "fv": "ten", "lv": "500"}, [self.candidate])
        self.assertEqual(composer, [p.message for p in page])

    def test_saved_176_row_audit_is_still_valid_and_keeps_its_labels(self):
        # P2: manifest grew from 53 → 176 inspection rows; keep structural validation strict.
        path = REPO / "data" / "manifests" / "passages_inspection_v1.csv"
        if not path.exists():
            self.skipTest("no inspection file yet")
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        with open(REPO / "data" / "manifests" / "passages_candidates_v1.csv", newline="", encoding="utf-8") as f:
            candidates = list(csv.DictReader(f))
        table = {r["passage_id"]: r for r in rows}
        self.assertEqual(len(rows), 176)
        self.assertEqual(len(table), 176, "one row per passage")
        self.assertEqual(validate_inspection_rows(table, candidates), {})
        crowded = [r["passage_id"] for r in rows if r["second_person"] == "yes"]
        self.assertGreaterEqual(
            len(crowded), 1, f"crowded labels are kept, not rewritten: {crowded}"
        )


# --------------------------------------------------------------------------------------------------------
# FIX-04: the actual /save route of the inspection page


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **kw):
        return None            # keep the 302 visible to the test instead of following it


class PassagePage:
    """The real inspection page (scripts/inspect_passages.py handler) on a random local port."""

    def __init__(self, passages, frames_root, out_path, results=None):
        self.results = {} if results is None else results
        handler = inspect_passages.build_handler(frames_root, passages, self.results, "tester",
                                                 out_path=out_path, now=lambda: "2026-10-23T12:00:00")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.opener = urllib.request.build_opener(NoRedirect)

    def get(self, path):
        url = f"http://127.0.0.1:{self.server.server_port}{path}"
        try:
            with self.opener.open(url, timeout=10) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode()

    def save(self, **params):
        return self.get("/save?" + urllib.parse.urlencode(params))

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class TestSaveEndpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.frames = self.tmp / "frames"
        (self.frames / "P1E_S1_C1").mkdir(parents=True)
        for n in list(range(10, 20)) + [40]:
            (self.frames / "P1E_S1_C1" / f"{n:08d}.jpg").write_bytes(FRAME)
        self.out = self.tmp / "passages_inspection_test.csv"
        self.passages = [candidate("P1E_S1_C1#000"), candidate("P1E_S1_C1#001", subject_id="0002")]
        self.page = PassagePage(self.passages, self.frames, self.out)
        self.valid = {"idx": 0, "dir": 1, "pid": "P1E_S1_C1#000", "usable": "yes", "second": "no",
                      "fv": 10, "lv": 40, "note": "walks through"}

    def tearDown(self):
        self.page.close()

    def assert_rejected(self, expect, **params):
        before = self.out.read_text() if self.out.exists() else None
        snapshot = dict(self.page.results)
        status, body = self.page.save(**params)
        self.assertEqual(status, 400, body)
        self.assertIn("Not saved", body)
        self.assertIn("Nothing was written", body)
        self.assertIn(expect, body)
        self.assertEqual(self.out.read_text() if self.out.exists() else None, before,
                         "an invalid save must not touch the results file")
        self.assertEqual(self.page.results, snapshot, "an invalid save must not change the saved rows")
        return body

    def test_valid_save_is_written_and_redirects(self):
        status, _ = self.page.save(**self.valid)
        self.assertEqual(status, 302)
        with open(self.out, newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows, [{"passage_id": "P1E_S1_C1#000", "usable": "yes", "second_person": "no",
                                 "first_visible_frame": "10", "last_visible_frame": "40",
                                 "note": "walks through", "inspector": "tester",
                                 "inspected_at": "2026-10-23T12:00:00"}])

    def test_unusable_passage_saves_without_boundaries(self):
        status, _ = self.page.save(idx=1, dir=1, pid="P1E_S1_C1#001", usable="no", second="no",
                                   fv="", lv="", note="hidden by the door")
        self.assertEqual(status, 302)
        self.assertEqual(self.page.results["P1E_S1_C1#001"]["first_visible_frame"], "")

    def test_noninteger_boundary_text_is_a_controlled_400(self):
        body = self.assert_rejected("first_visible_frame not an integer: 'ten'", **{**self.valid, "fv": "ten"})
        self.assertIn("[boundary_not_integer]", body)

    def test_frame_outside_the_recording_is_rejected(self):
        self.assert_rejected("outside the recording (0-199)", **{**self.valid, "lv": "500"})

    def test_frame_without_a_file_is_rejected(self):
        self.assert_rejected("has no frame file (P1E_S1_C1/00000039.jpg)", **{**self.valid, "lv": "39"})

    def test_reversed_boundaries_are_rejected(self):
        self.assert_rejected("is after last", **{**self.valid, "fv": "40", "lv": "10"})

    def test_missing_boundary_on_a_usable_passage_is_rejected(self):
        self.assert_rejected("last_visible_frame missing", **{**self.valid, "lv": ""})

    def test_mismatched_passage_id_is_rejected(self):
        self.assert_rejected("does not match the selected passage", **{**self.valid, "pid": "P1E_S1_C1#001"})

    def test_invalid_enums_are_rejected(self):
        self.assert_rejected("usable must be yes/no", **{**self.valid, "usable": "maybe"})
        self.assert_rejected("second_person must be yes/no", **{**self.valid, "second": "maybe"})
        self.assert_rejected("usable must be yes/no", idx=0, dir=1, pid="P1E_S1_C1#000", fv=10, lv=40)

    def test_malformed_index_and_direction_are_rejected(self):
        self.assert_rejected("idx must be an integer", **{**self.valid, "idx": "first"})
        self.assert_rejected("idx 7 is outside", **{**self.valid, "idx": 7})
        self.assert_rejected("idx must be an integer", **{k: v for k, v in self.valid.items() if k != "idx"})
        self.assert_rejected("dir must be one of", **{**self.valid, "dir": 5})
        self.assert_rejected("pid (passage id) missing", **{**self.valid, "pid": ""})

    def test_page_and_image_routes_answer_bad_parameters_with_400(self):
        self.assertEqual(self.page.get("/?i=abc")[0], 400)
        self.assertEqual(self.page.get("/?i=99")[0], 400)
        self.assertEqual(self.page.get("/img?rec=P1E_S1_C1&f=abc")[0], 400)
        self.assertEqual(self.page.get("/img?rec=P1E_S1_C1&f=999")[0], 404)
        self.assertEqual(self.page.get("/?i=0")[0], 200)


# --------------------------------------------------------------------------------------------------------
# FIX-04: the composer uses the same validator and reports what it leaves out


class TestComposerSelection(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.candidates = write_candidates(self.tmp / "candidates.csv", [
            candidate("P1E_S1_C1#000"),                                            # inspected, usable
            candidate("P1E_S1_C1#001"),                                            # inspected, second person
            candidate("P1E_S1_C1#002", subject_id="0002"),                         # inspected, unusable
            candidate("P1E_S1_C1#003", subject_id="0002"),                         # not inspected
            candidate("P1E_S1_C1#004", overlapping="0002"),                        # crowded in ground truth
            candidate("P2L_S1_C2#000", portal="P2", direction="L", camera="2"),    # another view
            candidate("P1E_S1_C1#005", subject_id="0009"),                         # not a test subject
        ])
        self.inspection = {
            "P1E_S1_C1#000": inspection(),
            "P1E_S1_C1#001": inspection(second="yes", pid="P1E_S1_C1#001"),
            "P1E_S1_C1#002": inspection(usable="no", first="", last="", pid="P1E_S1_C1#002"),
        }

    def select(self, provisional=False, **kw):
        return compose.select_passages("P1E", 1, {"0001", "0002"}, self.inspection, provisional,
                                       candidates_path=self.candidates, **kw)

    def test_only_inspected_single_person_passages_are_used(self):
        passages, _ = self.select()
        self.assertEqual([p["passage_id"] for p in passages], ["P1E_S1_C1#000"])
        self.assertEqual(passages[0]["window_source"], "inspected")
        self.assertEqual((passages[0]["first"], passages[0]["last"]), (10, 40),
                         "the inspected boundaries are used, never the ground-truth face span")

    def test_every_excluded_candidate_is_reported_with_a_reason(self):
        _, exclusions = self.select()
        self.assertEqual({x["passage_id"]: x["reason"] for x in exclusions}, {
            "P1E_S1_C1#001": "second_person",
            "P1E_S1_C1#002": "marked_unusable",
            "P1E_S1_C1#003": "not_inspected",
            "P1E_S1_C1#004": "overlapping_subjects",
        })
        for x in exclusions:
            self.assertTrue(x["detail"], x)

    def test_crowded_rules_follow_the_guide(self):
        # second_person = yes stays a valid, saved label; it is excluded from an ordinary stream by policy
        # (crowded sequences are a separate stress evaluation, spec 6.1), not treated as invalid data
        self.assertEqual(validate_passage_row(self.inspection["P1E_S1_C1#001"],
                                              candidate("P1E_S1_C1#001")), [])
        reasons = {x["passage_id"]: x["detail"] for x in self.select()[1]}
        self.assertIn("crowded stress stream", reasons["P1E_S1_C1#001"])
        self.assertIn("crowded stress stream", reasons["P1E_S1_C1#004"])

    def test_invalid_inspection_row_blocks_composition(self):
        self.inspection["P1E_S1_C1#000"] = inspection(first="")
        with self.assertRaises(compose.CompositionError) as cm:
            self.select()
        self.assertIn("first_visible_frame missing", str(cm.exception))

    def test_frame_files_are_checked_when_a_frame_root_is_given(self):
        frames_root = self.tmp / "frames"
        (frames_root / "P1E_S1_C1").mkdir(parents=True)
        (frames_root / "P1E_S1_C1" / "00000010.jpg").write_bytes(FRAME)      # frame 40 is missing
        with self.assertRaises(compose.CompositionError) as cm:
            self.select(frames_root=frames_root)
        self.assertIn("has no frame file", str(cm.exception))

    def test_provisional_face_span_only_without_inspection(self):
        passages, exclusions = self.select(provisional=True)
        by_id = {p["passage_id"]: p for p in passages}
        self.assertEqual(sorted(by_id), ["P1E_S1_C1#000", "P1E_S1_C1#003"])
        self.assertEqual(by_id["P1E_S1_C1#000"]["window_source"], "inspected")
        self.assertEqual(by_id["P1E_S1_C1#003"]["window_source"], "provisional_gt_span")
        self.assertNotIn("not_inspected", [x["reason"] for x in exclusions])

    def test_load_passages_keeps_its_old_signature(self):
        self.assertEqual([p["passage_id"] for p in
                          compose.load_passages("P1E", 1, {"0001", "0002"}, self.inspection, False,
                                                candidates_path=self.candidates)], ["P1E_S1_C1#000"])

    def test_stress_mode_keeps_only_crowded_inspected_passages(self):
        passages, exclusions = self.select(stress=True)
        self.assertEqual([p["passage_id"] for p in passages], ["P1E_S1_C1#001"])
        by_reason = {x["passage_id"]: x["reason"] for x in exclusions}
        self.assertEqual(by_reason["P1E_S1_C1#000"], "not_stress_crowded")
        self.assertEqual(by_reason["P1E_S1_C1#004"], "not_inspected",
                         "overlapping GT without an inspection row is not yet a stress event")
        self.assertNotIn("P1E_S1_C1#001", by_reason)


class TestComposedStreamPassesOfficialPreflight(unittest.TestCase):
    """Compose a small stream from fake frames and verify it with the strict official preflight."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.repo = self.tmp / "repo"
        manifests = self.repo / "data" / "manifests"
        manifests.mkdir(parents=True)
        write_candidates(manifests / "passages_candidates_v1.csv", [
            candidate("P1E_S1_C1#000"),
            candidate("P1E_S1_C1#001", subject_id="0002", gt=(30, 40)),
        ])
        self.inspection_path = manifests / "passages_inspection_v1.csv"
        with open(self.inspection_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(inspection()))
            w.writeheader()
            w.writerow(inspection())
        self.split = manifests / "split_v1.json"
        self.split.write_text(json.dumps({"split_id": "split_v1", "test_subjects": ["0001", "0002"],
                                          "dev_subjects": []}))
        self.data_root = self.tmp / "data"
        rec = self.data_root / "chokepoint" / "frames" / "P1E_S1_C1"
        rec.mkdir(parents=True)
        for n in range(81):
            # real 800x600 JPEGs, a different one per frame, like the dataset the composer reads
            (rec / f"{n:08d}.jpg").write_bytes(distinct_jpeg(n))
        (rec / "bg_img.txt").write_text("00000000.jpg\n00000001.jpg\n00000002.jpg\n")

    def compose_stream(self, stream_id, provisional=False, stress=False):
        args = SimpleNamespace(stream_id=stream_id, portal_dir="P1E", camera=1, split=str(self.split),
                               data_root=str(self.data_root), duration_min=0.05, gap_min=0.1, gap_max=0.1,
                               repeat_aa=0.0, repeat_aba=0.0, hard_negatives=False, seed=7,
                               provisional=provisional, stress=stress)
        with mock.patch.object(compose, "REPO", self.repo):
            return compose.compose(args), self.repo / "data" / "manifests" / "streams" / f"{stream_id}.json"

    def test_official_stream_satisfies_the_strict_preflight(self):
        stream, path = self.compose_stream("official_small")
        self.assertEqual(stream["purpose"], "evaluation stream")
        self.assertEqual(run_py.preflight_mode(stream), "official")
        problems, stats = verify_stream(path, self.data_root, mode=OFFICIAL, strict_declared_inputs=True)
        self.assertEqual(problems, [])
        self.assertEqual(stats["hash_missing"], 0)
        self.assertEqual(stats["hash_checked"], stats["frames"])
        self.assertEqual(stats["image_checked"], stats["frames"])
        self.assertEqual(stats["frame_sizes"], ["800x600"])
        self.assertEqual(stats["events"], len(stream["events"]))

    def test_official_stream_uses_inspected_boundaries_and_records_exclusions(self):
        stream, _ = self.compose_stream("official_small")
        self.assertEqual([e["window_source"] for e in stream["events"]], ["inspected"])
        event = stream["events"][0]
        self.assertAlmostEqual(event["exit_t"] - event["entry_t"], 31 / compose.FPS, places=2,
                               msg="31 inspected frames (10-40), not the 11-frame face span")
        composition = stream["composition"]
        self.assertEqual(composition["n_passages_used"], 1)
        self.assertEqual(composition["excluded_counts"], {"not_inspected": 1})
        self.assertEqual(composition["excluded_passages"][0]["passage_id"], "P1E_S1_C1#001")

    def test_composition_records_the_full_hash_of_every_input_file(self):
        stream, path = self.compose_stream("official_small")
        composition = stream["composition"]
        for key, file_path in (("split_sha256", self.split),
                               ("inspection_file_sha256", self.inspection_path),
                               ("passages_file_sha256",
                                self.repo / "data" / "manifests" / "passages_candidates_v1.csv")):
            with self.subTest(key):
                self.assertEqual(composition[key], hashlib.sha256(file_path.read_bytes()).hexdigest())
        # and the written stream manifest is identified by its own full hash, as run.py records it
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         run_py.sha256_file_or_none(path))

    def test_provisional_stream_is_labelled_diagnostic(self):
        stream, path = self.compose_stream("provisional_small", provisional=True)
        self.assertTrue(stream["purpose"].startswith("DIAGNOSTIC"), stream["purpose"])
        self.assertEqual(run_py.preflight_mode(stream), "diagnostic")
        self.assertIn("provisional_gt_span", [e["window_source"] for e in stream["events"]])
        self.assertEqual(verify_stream(path, self.data_root, mode=DIAGNOSTIC)[0], [])

    def test_relabelled_provisional_stream_cannot_pass_the_official_preflight(self):
        """FIX-04: the face-timestamp fallback is excluded by its windows, not only by the purpose label."""
        _, path = self.compose_stream("provisional_small", provisional=True)
        stream = json.loads(path.read_text())
        stream["purpose"] = "evaluation stream"          # someone drops the DIAGNOSTIC label
        path.write_text(json.dumps(stream))
        self.assertEqual(run_py.preflight_mode(stream), "official")
        problems, _ = verify_stream(path, self.data_root, mode=OFFICIAL, strict_declared_inputs=True)
        self.assertTrue(any("provisional_gt_span" in p and "diagnostic only" in p for p in problems), problems)
        self.assertEqual(verify_stream(path, self.data_root, mode=DIAGNOSTIC)[0], [])

    def test_provisional_events_are_scored_as_diagnostic_whatever_is_declared(self):
        from evaluation.inputs import classify_stream
        stream, _ = self.compose_stream("provisional_small", provisional=True)
        declared = {**stream, "purpose": "evaluation stream", "stream_class": "ordinary"}
        for manifest, override in ((stream, None), (declared, None), (declared, "ordinary")):
            with self.subTest(declared=manifest.get("stream_class"), override=override):
                self.assertEqual(classify_stream(manifest, override)[0], "diagnostic")
        official, _ = self.compose_stream("official_small")
        self.assertEqual(classify_stream({**official, "stream_class": "ordinary"})[0], "ordinary")

    def uninspected_variants(self):
        """The composed official stream, once with window_source dropped and once with an unknown value."""
        stream, path = self.compose_stream("official_small")
        self.assertEqual([e["window_source"] for e in stream["events"]], ["inspected"])
        missing = json.loads(json.dumps(stream))
        del missing["events"][0]["window_source"]
        guessed = json.loads(json.dumps(stream))
        guessed["events"][0]["window_source"] = "guessed"
        return stream, path, {"missing": (missing, "window_source missing"),
                              "unknown": (guessed, "window_source is 'guessed'")}

    def test_official_preflight_requires_an_inspected_window_on_every_event(self):
        """FIX-04 review: a missing or unknown window_source is not official, only `inspected` is."""
        stream, path, variants = self.uninspected_variants()
        self.assertEqual(verify_stream(path, self.data_root, mode=OFFICIAL, strict_declared_inputs=True)[0], [])
        event_id = stream["events"][0]["event_id"]
        for name, (manifest, shown) in variants.items():
            with self.subTest(name):
                path.write_text(json.dumps(manifest))
                self.assertEqual(run_py.preflight_mode(manifest), "official")
                problems, _ = verify_stream(path, self.data_root, mode=OFFICIAL, strict_declared_inputs=True)
                self.assertEqual(problems, [f"event {event_id}: {shown}; official streams need window_source "
                                            "'inspected' (an inspected passage window) on every event"])
                self.assertEqual(verify_stream(path, self.data_root, mode=DIAGNOSTIC)[0], [],
                                 "diagnostic verification does not require inspected windows")

    def test_events_without_an_inspected_window_are_scored_as_diagnostic(self):
        from evaluation.inputs import classify_stream, load_stream
        stream, path, variants = self.uninspected_variants()
        self.assertEqual(classify_stream({**stream, "stream_class": "ordinary"})[0], "ordinary")
        for name, (manifest, _) in variants.items():
            declared = {**manifest, "stream_class": "ordinary"}
            for candidate, override in ((manifest, None), (declared, None), (declared, "ordinary")):
                with self.subTest(name, declared=candidate.get("stream_class"), override=override):
                    cls, source = classify_stream(candidate, override)
                    self.assertEqual(cls, "diagnostic")
                    self.assertIn(repr(manifest["events"][0]["event_id"]), source)
                    self.assertIn(repr(manifest["events"][0].get("window_source")), source)
            with self.subTest(name, via="load_stream"):     # what the evaluator CLI scores, CLI override included
                path.write_text(json.dumps(declared))
                self.assertEqual(load_stream(path, "ordinary").stream_class, "diagnostic")

    def test_window_source_names_agree_between_data_and_evaluation(self):
        from data.passage_validation import INSPECTED_WINDOW_SOURCE, PROVISIONAL_WINDOW_SOURCE
        from evaluation import policy
        self.assertEqual(policy.PROVISIONAL_WINDOW_SOURCE, PROVISIONAL_WINDOW_SOURCE)
        self.assertEqual(policy.INSPECTED_WINDOW_SOURCE, INSPECTED_WINDOW_SOURCE)
        self.assertEqual((INSPECTED_WINDOW_SOURCE, PROVISIONAL_WINDOW_SOURCE), ("inspected", "provisional_gt_span"))

    def test_missing_passage_frame_blocks_composition(self):
        (self.data_root / "chokepoint" / "frames" / "P1E_S1_C1" / "00000020.jpg").unlink()
        with self.assertRaises(compose.CompositionError):
            self.compose_stream("broken_small")
        self.assertFalse((self.repo / "data" / "manifests" / "streams" / "broken_small.json").exists())


class TestProblemShape(unittest.TestCase):
    def test_problem_carries_code_field_and_message(self):
        p = Problem("usable_invalid", "usable", "usable must be yes/no, got 'maybe'")
        self.assertEqual((p.code, p.field), ("usable_invalid", "usable"))
        self.assertEqual(str(p), p.message)


if __name__ == "__main__":
    unittest.main()
