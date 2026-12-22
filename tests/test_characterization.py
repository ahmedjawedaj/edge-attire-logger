"""Focused checks for the BASE-04 and BASE-05 characterization wrappers (scripts/characterize_*.py).

Nothing here runs a model, a server or a camera: every child run is a fake subprocess runner that writes
the evidence files a real child would write. The timings in those fakes are obviously synthetic markers
(111, 2.22, 3.33 ...), never measured values.

    python -m unittest tests.test_characterization -v
"""
import contextlib
import csv
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import characterize_child as charchild  # noqa: E402
import characterize_pipeline as charpipe  # noqa: E402
import characterize_resolution as charres  # noqa: E402
from data.verify_stream import verify_stream  # noqa: E402

SMOKE_JPEG = REPO / "data" / "smoke" / "synthetic_scene.jpg"
# Obviously synthetic stage timings for the fake child evidence; no measured value is committed here.
FAKE_TIMINGS = {"n_img_tokens": 111, "prompt_tokens": 321, "prompt_n_processed": 321, "cache_n_reused": 0,
                "cached_tokens": 0, "prefill_incl_image_encode_s": 11.11, "encoder_s": 2.22,
                "image_token_prefill_s": 3.33, "text_prefill_s": 4.44, "decode_s": 5.55,
                "generated_tokens": 16, "prefill_tok_per_s": 29.0, "decode_tok_per_s": 2.9,
                "server_total_s": 16.66}


def tmpdir():
    """A resolved temporary folder: the scripts resolve their output paths, so tests compare resolved ones."""
    return Path(tempfile.mkdtemp()).resolve()


@contextlib.contextmanager
def quiet():
    """Capture a CLI's console output; these tests assert on the files it writes."""
    with contextlib.redirect_stdout(io.StringIO()) as output:
        yield output


def quadrant_image(path, width, height):
    """A 4-colour test frame: each quadrant must survive a no-crop transform."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)
    colours = [(220, 20, 20), (20, 200, 20), (20, 20, 220), (230, 230, 20)]
    for i, (x, y) in enumerate([(0, 0), (width // 2, 0), (0, height // 2), (width // 2, height // 2)]):
        draw.rectangle([x, y, x + width // 2 - 1, y + height // 2 - 1], fill=colours[i])
    img.save(path, format="JPEG", quality=95)
    return colours


def child_result(returncode=0, status="completed", detail=None, escalation=(), still_running=False):
    """What a child runner hands back; the same shape characterize_child.run_child returns."""
    return {"returncode": returncode, "status": status, "detail": detail,
            "escalation": list(escalation), "child_still_running": still_running, "wall_s": 0.1}


def write_smoke_child(results_dir, run_id, note, status="completed", with_verification=True,
                      telemetry=None, request_error=None, encoder_s=FAKE_TIMINGS["encoder_s"]):
    """The files a real `run.py smoke` child writes, with synthetic values."""
    run = Path(results_dir) / run_id
    (run / "requests").mkdir(parents=True)
    tag = "01_b0_people_frame"
    (run / "run_manifest.json").write_text(json.dumps({
        "run_id": run_id, "config_id": "S0_smoke", "note": note, "run_completion_status": status,
        "termination_reason": None if status == "completed" else "synthetic failure",
        "evidence_scope": "host_diagnostic_not_pi_evidence", "platform": "mac",
        "platform_runtime": {"backend": "cpu"}, "telemetry": "not collected" if telemetry is None else "telemetry.csv",
        "telemetry_summary": telemetry}))
    (run / "summary.json").write_text(json.dumps({
        "server_ready_after_s": 12.5, "max_tokens": 16,
        "requests": [{"tag": tag, "prompt_id": "b0_people", "image": "frame.jpg", "latency_s": 7.77,
                      "error": request_error, "finish_reason": "length"}]}))
    if with_verification:
        row = dict(FAKE_TIMINGS, tag=tag, error=request_error, finish_reason="length")
        row["encoder_s"] = encoder_s
        (run / "verification.json").write_text(json.dumps({
            "run": run_id, "requests_total": 1, "requests_completed": 1, "cache_off_verified": False,
            "cache_repeat_check_run": False, "cache_checks": {"identical_repeats_same_prompt_n": None},
            "latency": [row]}))
    return run


# ---- BASE-04: input validation ---------------------------------------------------------------

class TestResolutionInputs(unittest.TestCase):
    def test_resolution_list_errors(self):
        self.assertEqual(charres.parse_resolutions("320x240, 640x480"), [(320, 240), (640, 480)])
        for bad in ("", "640", "640*480x", "0x480", "640x0", "-1x10", "640x480,640x480", "abc"):
            with self.subTest(bad=bad):
                with self.assertRaises(charres.UsageError):
                    charres.parse_resolutions(bad)

    def test_pad_colour_errors(self):
        self.assertEqual(charres.parse_colour("0, 0 ,0"), (0, 0, 0))
        for bad in ("0,0", "0,0,0,0", "0,0,256", "-1,0,0", "a,b,c"):
            with self.subTest(bad=bad):
                with self.assertRaises(charres.UsageError):
                    charres.parse_colour(bad)

    def test_source_image_must_be_a_readable_image(self):
        tmp = tmpdir()
        (tmp / "empty.jpg").write_bytes(b"")
        (tmp / "text.jpg").write_text("this is not a JPEG")
        for bad, needle in [(tmp / "missing.jpg", "does not exist"), (tmp, "directory"),
                            (tmp / "empty.jpg", "empty"), (tmp / "text.jpg", "does not decode")]:
            with self.subTest(path=bad.name):
                with self.assertRaises(charres.UsageError) as caught:
                    charres.source_image_info(bad)
                self.assertIn(needle, str(caught.exception))

    def test_source_metadata_is_the_real_file(self):
        import hashlib
        info = charres.source_image_info(SMOKE_JPEG)
        self.assertEqual(info["sha256"], hashlib.sha256(SMOKE_JPEG.read_bytes()).hexdigest())
        self.assertEqual(info["bytes"], SMOKE_JPEG.stat().st_size)
        self.assertEqual((info["width"], info["height"]), (550, 368))

    def test_cli_rejects_bad_arguments_without_running_anything(self):
        calls = []
        for argv in (["--image", str(SMOKE_JPEG), "--repeats", "0"],
                     ["--image", str(SMOKE_JPEG), "--max-tokens", "0"],
                     ["--image", str(SMOKE_JPEG), "--jpeg-quality", "0"],
                     ["--image", str(SMOKE_JPEG), "--resolutions", "wide"],
                     ["--image", str(REPO / "nope.jpg")]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as caught, quiet():
                    charres.main(argv, runner=lambda *a: calls.append(a))
                self.assertNotEqual(caught.exception.code, 0)
        self.assertEqual(calls, [])


# ---- BASE-04: field of view --------------------------------------------------------------------

class TestFieldOfView(unittest.TestCase):
    def test_same_aspect_needs_no_padding(self):
        geom = charres.plan_geometry(800, 600, 320, 240)
        self.assertEqual(geom["policy"], "fit_and_pad")
        self.assertEqual((geom["scaled_width"], geom["scaled_height"]), (320, 240))
        self.assertEqual(geom["pad_pixels"], 0)
        self.assertTrue(geom["aspect_preserved"])
        self.assertFalse(geom["cropped"] or geom["stretched"])

    def test_different_aspect_pads_instead_of_cropping(self):
        geom = charres.plan_geometry(1280, 720, 640, 480)
        self.assertEqual((geom["scaled_width"], geom["scaled_height"]), (640, 360))
        self.assertEqual((geom["pad_top"], geom["pad_bottom"]), (60, 60))
        self.assertEqual((geom["pad_left"], geom["pad_right"]), (0, 0))
        self.assertFalse(geom["cropped"])

    def test_native_size_is_a_byte_copy(self):
        geom = charres.plan_geometry(640, 427, 640, 427)
        self.assertEqual(geom["policy"], "native_copy_exact_bytes")
        self.assertFalse(geom["reencoded"])

    def test_native_resolution_reuses_the_exact_original_bytes(self):
        tmp = tmpdir()
        source = charres.source_image_info(SMOKE_JPEG)
        geom = charres.plan_geometry(source["width"], source["height"], source["width"], source["height"])
        art = charres.prepare_image(source, geom, tmp / "native.jpg", source["width"], source["height"],
                                    "lanczos", 95, (0, 0, 0))
        self.assertTrue(art["identical_to_source"])
        self.assertEqual(art["sha256"], source["sha256"])
        self.assertEqual((tmp / "native.jpg").read_bytes(), SMOKE_JPEG.read_bytes())
        self.assertIsNone(art["encoding"]["jpeg_quality"])

    def test_whole_field_of_view_survives_fit_and_pad(self):
        from PIL import Image
        tmp = tmpdir()
        colours = quadrant_image(tmp / "quad.jpg", 1200, 600)
        source = charres.source_image_info(tmp / "quad.jpg")
        geom = charres.plan_geometry(1200, 600, 640, 480)
        art = charres.prepare_image(source, geom, tmp / "out.jpg", 640, 480, "lanczos", 95, (0, 0, 0))
        self.assertEqual((art["actual_width"], art["actual_height"]), (640, 480))
        self.assertTrue(art["dimensions_as_requested"])
        self.assertFalse(art["identical_to_source"])
        with Image.open(tmp / "out.jpg") as img:
            pixels = img.convert("RGB")
            top, bottom = geom["pad_top"], geom["pad_top"] + geom["scaled_height"]
            self.assertEqual(pixels.getpixel((320, top // 2)), (0, 0, 0))          # padding is the pad colour
            self.assertEqual(pixels.getpixel((320, bottom + 20)), (0, 0, 0))
            corners = [(80, top + 40), (560, top + 40), (80, bottom - 40), (560, bottom - 40)]
            for colour, point in zip(colours, corners):
                got = pixels.getpixel(point)
                self.assertTrue(all(abs(a - b) < 40 for a, b in zip(colour, got)),
                                f"quadrant colour {colour} lost at {point}: got {got}")

    def test_upscaling_is_flagged_not_hidden(self):
        geom = charres.plan_geometry(320, 240, 800, 600)
        self.assertTrue(geom["upscaled"])
        self.assertEqual((geom["scaled_width"], geom["scaled_height"]), (800, 600))


# ---- BASE-04: plan, gating and provenance ------------------------------------------------------

class TestResolutionPlan(unittest.TestCase):
    def plan(self, **kwargs):
        source = charres.source_image_info(SMOKE_JPEG)
        args = {"sizes": [(320, 240), (550, 368)], "repeats": 2, "max_tokens": 16,
                "out_dir": Path("/tmp/does_not_exist_plan"), "resampler": "lanczos", "quality": 95,
                "pad_colour": (0, 0, 0), "python_bin": "python3", "passthrough": []}
        args.update(kwargs)
        return charres.build_plan(source, **args)

    def test_plan_records_provenance_and_limits(self):
        plan = self.plan()
        self.assertEqual(plan["source_image"]["sha256"], charres.source_image_info(SMOKE_JPEG)["sha256"])
        self.assertTrue(plan["pillow_version"])
        self.assertEqual(len(plan["steps"]), 4)
        joined = " ".join(plan["limits_and_claims"])
        self.assertIn("max_tokens=16 caps decode", joined)
        self.assertIn("not the native-resolution B0 benchmark", joined)
        self.assertIn("six-check cache-off proof", joined)
        self.assertIn("no accuracy, recall", joined)

    def test_child_command_is_the_unchanged_smoke_cli(self):
        cmd = self.plan()["steps"][0]["command"]
        self.assertEqual(cmd[1:3], [str(REPO / "run.py"), "smoke"])
        self.assertIn("--no-cache-check", cmd)
        self.assertEqual(cmd[cmd.index("--max-tokens") + 1], "16")
        self.assertEqual(cmd[cmd.index("--describe-images") + 1], "--people-images")  # no describe image
        self.assertEqual(len([a for a in cmd if a.endswith(".jpg")]), 1)              # exactly one image
        for forbidden in ("--no-telemetry", "--ctx", "--request-timeout", "--threads"):
            self.assertNotIn(forbidden, cmd)

    def test_platform_overrides_are_passed_through_only_when_given(self):
        plan = self.plan(passthrough=[("--platform", "pi"), ("--backend", None), ("--port", 8099)])
        cmd = plan["steps"][0]["command"]
        self.assertEqual(cmd[cmd.index("--platform") + 1], "pi")
        self.assertEqual(cmd[cmd.index("--port") + 1], "8099")
        self.assertNotIn("--backend", cmd)

    def test_markers_are_unique_per_step(self):
        markers = [s["marker"] for s in self.plan()["steps"]]
        self.assertEqual(len(set(markers)), len(markers))

    def test_dry_run_writes_nothing_and_runs_nothing(self):
        tmp = tmpdir()
        out = tmp / "plan_only"
        calls = []
        with quiet():
            code = charres.main(["--image", str(SMOKE_JPEG), "--out-dir", str(out)],
                                runner=lambda *a: calls.append(a))
        self.assertEqual(code, 0)
        self.assertFalse(out.exists())
        self.assertEqual(calls, [])

    def test_out_dir_must_be_ignored_and_empty(self):
        with self.assertRaises(charres.UsageError):
            charres.check_out_dir(REPO / "docs" / "characterization_tmp")
        tmp = tmpdir()
        (tmp / "existing.txt").write_text("evidence from another run")
        with self.assertRaises(charres.UsageError):
            charres.check_out_dir(tmp)
        self.assertTrue((tmp / "existing.txt").exists())


# ---- BASE-04: reading real child evidence ------------------------------------------------------

class TestResolutionChildEvidence(unittest.TestCase):
    def test_metrics_come_from_the_child_files(self):
        tmp = tmpdir()
        run = write_smoke_child(tmp, "host_s0_1", "marker")
        m = charres.extract_metrics(run)
        self.assertEqual(m["child_status"], "completed")
        self.assertEqual(m["n_img_tokens"], 111)
        self.assertEqual(m["encoder_s"], 2.22)
        self.assertEqual(m["image_token_prefill_s"], 3.33)
        self.assertEqual(m["text_prefill_s"], 4.44)
        self.assertEqual(m["decode_s"], 5.55)
        self.assertEqual(m["generated_tokens"], 16)
        self.assertEqual(m["http_latency_s"], 7.77)
        self.assertEqual(m["server_ready_s"], 12.5)
        self.assertIs(m["cache_repeat_check_run"], False)

    def test_missing_verification_gives_nulls_with_reasons_not_zeros(self):
        tmp = tmpdir()
        run = write_smoke_child(tmp, "host_s0_2", "marker", with_verification=False)
        m = charres.extract_metrics(run)
        for field in ("n_img_tokens", "encoder_s", "decode_s", "generated_tokens"):
            self.assertIsNone(m.get(field))
            self.assertIn(field, m["unavailable_metrics_and_reasons"])
        self.assertIn("verification.json", m["unavailable_metrics_and_reasons"]["encoder_s"])

    def test_unpatched_build_reports_encoder_as_unavailable(self):
        tmp = tmpdir()
        run = write_smoke_child(tmp, "host_s0_3", "marker",
                                encoder_s="not reported separately (inside prefill)")
        m = charres.extract_metrics(run)
        self.assertIsNone(m["encoder_s"])
        self.assertIn("inside prefill", m["unavailable_metrics_and_reasons"]["encoder_s"])
        self.assertEqual(m["n_img_tokens"], 111)        # the rest of the row is still real

    def test_telemetry_absent_is_reported_with_its_reason(self):
        tmp = tmpdir()
        m = charres.extract_metrics(write_smoke_child(tmp, "host_s0_4", "marker"))
        self.assertIsNone(m["peak_server_rss_kb"])
        self.assertIsNone(m["max_temp_c"])
        self.assertIn("not collected", m["unavailable_metrics_and_reasons"]["max_temp_c"])
        pi = charres.extract_metrics(write_smoke_child(
            tmp, "s0_pi", "marker", telemetry={"peak_server_rss_kb": 4242, "max_temp_c": 66.6,
                                               "min_ext5v_v": 5.0, "throttle_or_undervoltage_detected": False}))
        self.assertEqual(pi["peak_server_rss_kb"], 4242)
        self.assertEqual(pi["max_temp_c"], 66.6)

    def test_zero_peak_rss_means_unobserved_not_zero_memory(self):
        """P3-10, read defensively: the sampler sums matched processes, so 0 kB means it saw none."""
        tmp = tmpdir()
        unseen = charres.extract_metrics(write_smoke_child(
            tmp, "s0_rss_zero", "marker",
            telemetry={"peak_server_rss_kb": 0, "max_temp_c": 61.2, "min_ext5v_v": 5.01,
                       "throttle_or_undervoltage_detected": False}))
        self.assertIsNone(unseen["peak_server_rss_kb"])
        self.assertIn("never matched the llama-server process",
                      unseen["unavailable_metrics_and_reasons"]["peak_server_rss_kb"])
        self.assertEqual(unseen["max_temp_c"], 61.2)        # the rest of the telemetry is real
        self.assertIs(unseen["throttled_or_undervoltage"], False)

        observed = charres.extract_metrics(write_smoke_child(
            tmp, "s0_rss_real", "marker",
            telemetry={"peak_server_rss_kb": 1, "max_temp_c": 61.2, "min_ext5v_v": 5.01,
                       "throttle_or_undervoltage_detected": False}))
        self.assertEqual(observed["peak_server_rss_kb"], 1)  # a positive measurement is never touched
        self.assertNotIn("peak_server_rss_kb", observed["unavailable_metrics_and_reasons"])

    def test_measured_zero_timings_are_kept_as_measurements(self):
        tmp = tmpdir()
        run = write_smoke_child(tmp, "s0_zero_timings", "marker")
        row = json.loads((run / "verification.json").read_text())
        row["latency"][0].update(decode_s=0.0, encoder_s=0.0, cache_n_reused=0, generated_tokens=0)
        (run / "verification.json").write_text(json.dumps(row))
        m = charres.extract_metrics(run)
        for field in ("decode_s", "encoder_s", "cache_n_reused", "generated_tokens"):
            self.assertEqual(m[field], 0, field)
            self.assertNotIn(field, m["unavailable_metrics_and_reasons"])

    def test_failed_request_keeps_its_elapsed_time_out_of_the_cost_column(self):
        tmp = tmpdir()
        run = write_smoke_child(tmp, "host_s0_5", "marker", request_error="URLError: refused")
        m = charres.extract_metrics(run)
        self.assertEqual(m["request_error"], "URLError: refused")
        self.assertIsNone(m["http_latency_s"])                    # not an HTTP cost
        self.assertEqual(m["http_elapsed_to_failure_s"], 7.77)    # kept, separately and labelled
        self.assertIn("elapsed time to failure", m["unavailable_metrics_and_reasons"]["http_latency_s"])

    def test_a_damaged_manifest_is_reported_without_losing_the_rest(self):
        tmp = tmpdir()
        for name, text in [("a_list", "[1, 2]"), ("truncated", '{"run_id"'), ("empty", "")]:
            with self.subTest(case=name):
                run = write_smoke_child(tmp, f"host_s0_manifest_{name}", "marker")
                (run / "run_manifest.json").write_text(text)
                m = charres.extract_metrics(run)            # must not raise
                self.assertIsNone(m["child_status"])
                self.assertEqual(m["child_run_id"], f"host_s0_manifest_{name}")   # falls back to the folder
                self.assertIn("child_run_manifest", m["unavailable_metrics_and_reasons"])
                self.assertTrue(m["artifact_problems"])
                self.assertEqual(m["decode_s"], 5.55)       # the verified timings are still usable

    def test_a_hard_killed_child_is_marked_unfinalized_not_finished(self):
        tmp = tmpdir()
        run = write_smoke_child(tmp, "host_s0_killed", "marker", status="running")
        m = charres.extract_metrics(run)
        self.assertIs(m["child_manifest_finalized"], False)
        self.assertIn("stopped before it could finalize",
                      m["unavailable_metrics_and_reasons"]["child_manifest_finalized"])
        finished = charres.extract_metrics(write_smoke_child(tmp, "host_s0_done", "marker"))
        self.assertIs(finished["child_manifest_finalized"], True)

    def test_unusable_artifact_shapes_are_reported_not_crashed_on(self):
        tmp = tmpdir()
        for name, writer in [
                ("requests_is_a_string", lambda run: (run / "summary.json").write_text(
                    json.dumps({"requests": "none"}))),
                ("request_rows_are_scalars", lambda run: (run / "summary.json").write_text(
                    json.dumps({"requests": [1, None, "x"]}))),
                ("latency_is_not_a_list", lambda run: (run / "verification.json").write_text(
                    json.dumps({"latency": {"tag": "01_b0_people_frame"}}))),
                ("latency_rows_are_scalars", lambda run: (run / "verification.json").write_text(
                    json.dumps({"latency": ["01_b0_people_frame"]}))),
                ("verification_is_empty", lambda run: (run / "verification.json").write_text("")),
        ]:
            with self.subTest(case=name):
                run = write_smoke_child(tmp, f"host_s0_{name}", "marker")
                writer(run)
                m = charres.extract_metrics(run)        # must not raise
                self.assertIsNone(m.get("decode_s"))
                self.assertIn("decode_s", m["unavailable_metrics_and_reasons"])

    def test_non_finite_numbers_are_not_measurements(self):
        tmp = tmpdir()
        run = write_smoke_child(tmp, "host_s0_nan", "marker")
        row = json.loads((run / "verification.json").read_text())
        row["latency"][0]["decode_s"] = float("nan")
        row["latency"][0]["prefill_incl_image_encode_s"] = float("inf")
        row["latency"][0]["n_img_tokens"] = True            # a boolean is not a token count
        (run / "verification.json").write_text(json.dumps(row))
        summary = json.loads((run / "summary.json").read_text())
        summary["requests"][0]["latency_s"] = "7.77 seconds"
        (run / "summary.json").write_text(json.dumps(summary))
        m = charres.extract_metrics(run)
        for field in ("decode_s", "prefill_incl_image_encode_s", "n_img_tokens", "http_latency_s"):
            self.assertIsNone(m[field], field)
            self.assertIn("not a finite number", m["unavailable_metrics_and_reasons"][field])
        self.assertEqual(m["encoder_s"], 2.22)              # the usable fields are still reported


class TestChildDiscovery(unittest.TestCase):
    def test_only_a_folder_carrying_our_marker_is_adopted(self):
        tmp = tmpdir()
        write_smoke_child(tmp, "stale_run", "someone else's run")
        before = sorted(charres.inventory(tmp))
        write_smoke_child(tmp, "ours", "BASE-04 characterization x step=1")
        run, error = charres.discover_child(tmp, before, "BASE-04 characterization x step=1")
        self.assertIsNone(error)
        self.assertEqual(run.name, "ours")

    def test_a_parallel_unrelated_run_is_refused_not_adopted(self):
        tmp = tmpdir()
        before = sorted(charres.inventory(tmp))
        write_smoke_child(tmp, "someone_elses_new_run", "another developer's note")
        run, error = charres.discover_child(tmp, before, "BASE-04 characterization x step=1")
        self.assertIsNone(run)
        self.assertIn("note marker", error)

    def test_no_new_folder_is_reported(self):
        tmp = tmpdir()
        run, error = charres.discover_child(tmp, sorted(charres.inventory(tmp)), "marker")
        self.assertIsNone(run)
        self.assertIn("no results folder", error)

    def test_two_marked_folders_are_refused(self):
        tmp = tmpdir()
        before = sorted(charres.inventory(tmp))
        write_smoke_child(tmp, "a", "marker m")
        write_smoke_child(tmp, "b", "marker m")
        run, error = charres.discover_child(tmp, before, "marker m")
        self.assertIsNone(run)
        self.assertIn("2 results folders", error)


class TestResolutionExecution(unittest.TestCase):
    def setUp(self):
        self.tmp = tmpdir()
        self.results = self.tmp / "results"
        self.results.mkdir()
        self.real_results = charres.RESULTS
        charres.RESULTS = self.results
        self.addCleanup(setattr, charres, "RESULTS", self.real_results)
        _cool = mock.patch.object(charres, "preflight_board_cool_enough",
                                  return_value={"ok": True, "temp_c": 40.0, "throttled_hex": "0x0"})
        _cool.start()
        self.addCleanup(_cool.stop)

    def runner_factory(self, fail_step=None, cancel_step=None):
        runs = []           # (step_id, timeout_s) actually handed to the runner

        def runner(command, log_path, timeout_s, thermal_guard=None):
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("fake child output\n")
            note = command[command.index("--note") + 1]
            step = note.split("step=")[-1]
            runs.append((step, timeout_s))
            if step == cancel_step:
                write_smoke_child(self.results, f"host_s0_{len(runs)}", note, status="terminated")
                return child_result(returncode=1, status="interrupted",
                                    detail="interrupted by the user; SIGINT was forwarded to the child",
                                    escalation=["SIGINT to the child's own process group 4242"])
            if step == fail_step:
                write_smoke_child(self.results, f"host_s0_{len(runs)}", note, status="terminated")
                return child_result(returncode=1)
            write_smoke_child(self.results, f"host_s0_{len(runs)}", note)
            return child_result()
        return runner, runs

    def test_full_sweep_writes_real_values_and_report(self):
        out = self.tmp / "charres"
        runner, runs = self.runner_factory()
        with quiet():
            code = charres.main(["--image", str(SMOKE_JPEG), "--resolutions", "320x240,550x368",
                                 "--repeats", "2", "--out-dir", str(out), "--run"], runner=runner)
        self.assertEqual(code, 0)
        self.assertEqual([step for step, _ in runs],
                         ["320x240_r1", "320x240_r2", "550x368_r1", "550x368_r2"])
        self.assertEqual({bound for _, bound in runs}, {charres.DEFAULT_CHILD_TIMEOUT_S})
        rows = list(csv.DictReader(io.StringIO((out / "results.csv").read_text())))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["status"] == "ok" for r in rows))
        self.assertTrue(all(r["n_img_tokens"] == "111" for r in rows))
        self.assertEqual({r["fov_policy"] for r in rows}, {"fit_and_pad", "native_copy_exact_bytes"})
        native = [r for r in rows if r["fov_policy"] == "native_copy_exact_bytes"][0]
        self.assertEqual(native["image_sha256"], charres.source_image_info(SMOKE_JPEG)["sha256"])
        report = (out / "report.md").read_text()
        for name in ("host_s0_1", "host_s0_4", "fit_and_pad", "Unavailable metrics"):
            self.assertIn(name, report)
        self.assertEqual(len(list((out / "images").glob("*.jpg"))), 2)
        self.assertTrue((out / "plan.json").exists())

    def test_a_failed_step_stops_the_sweep_and_leaves_no_fabricated_zeros(self):
        out = self.tmp / "charres_fail"
        runner, runs = self.runner_factory(fail_step="550x368_r1")
        with quiet():
            code = charres.main(["--image", str(SMOKE_JPEG), "--resolutions", "320x240,550x368",
                                 "--repeats", "2", "--out-dir", str(out), "--run"], runner=runner)
        self.assertEqual(code, 1)
        self.assertEqual([step for step, _ in runs],
                         ["320x240_r1", "320x240_r2", "550x368_r1"])   # no retry, no later step
        rows = list(csv.DictReader(io.StringIO((out / "results.csv").read_text())))
        statuses = [r["status"] for r in rows]
        self.assertEqual(statuses, ["ok", "ok", "failed", "not_run"])
        self.assertIn("child status terminated", rows[2]["failure"])
        self.assertEqual(rows[2]["child_status"], "terminated")   # the failed child's own evidence is kept
        for column in ("decode_s", "n_img_tokens", "child_run_id", "http_latency_s", "child_status"):
            self.assertEqual(rows[3][column], "", column)         # not run: empty, never 0
        self.assertTrue(rows[3]["image_sha256"])                  # the frame was prepared before the stop
        self.assertIn("not run: the sweep was stopped after 550x368_r1 failed", rows[3]["failure"])
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["status"], "stopped_on_failure")
        self.assertEqual(result["repetitions_with_a_result"], 2)
        self.assertIn("Canceled, failed and not-run points", (out / "report.md").read_text())

    def test_a_child_that_never_creates_a_folder_is_a_failure(self):
        out = self.tmp / "charres_nochild"

        def runner(command, log_path, timeout_s, thermal_guard=None):
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("Missing files: llama-server\n")
            return child_result(returncode=1)

        with quiet():
            code = charres.main(["--image", str(SMOKE_JPEG), "--resolutions", "320x240",
                                 "--out-dir", str(out), "--run"], runner=runner)
        self.assertEqual(code, 1)
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["status"], "stopped_on_failure")
        self.assertIn("no results folder", result["steps"][0]["failure"])

    def test_every_completed_point_is_checkpointed_before_the_next_one_starts(self):
        out = self.tmp / "charres_checkpoint"
        seen = []

        def runner(command, log_path, timeout_s, thermal_guard=None):
            # The checkpoint written after the previous point must already be on disk here.
            if (out / "results.csv").exists():
                rows = list(csv.DictReader(io.StringIO((out / "results.csv").read_text())))
                seen.append([r["status"] for r in rows])
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("fake child output\n")
            note = command[command.index("--note") + 1]
            write_smoke_child(self.results, f"host_s0_{len(seen)}", note)
            return child_result()

        with quiet():
            charres.main(["--image", str(SMOKE_JPEG), "--resolutions", "320x240,640x480",
                          "--out-dir", str(out), "--run"], runner=runner)
        self.assertEqual(seen, [["not_run", "not_run"], ["ok", "not_run"]])

    def test_an_interrupted_sweep_keeps_earlier_points_and_claims_no_completion(self):
        out = self.tmp / "charres_cancel"
        runner, runs = self.runner_factory(cancel_step="640x480_r1")
        with quiet():
            code = charres.main(["--image", str(SMOKE_JPEG), "--resolutions", "320x240,640x480,800x600",
                                 "--out-dir", str(out), "--run"], runner=runner)
        self.assertEqual(code, 1)
        self.assertEqual([step for step, _ in runs], ["320x240_r1", "640x480_r1"])
        rows = list(csv.DictReader(io.StringIO((out / "results.csv").read_text())))
        self.assertEqual([r["status"] for r in rows], ["ok", "canceled", "not_run"])
        self.assertEqual(rows[0]["n_img_tokens"], "111")          # the measured point survived
        self.assertIn("canceled:", rows[1]["failure"])
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["status"], "canceled_by_user")
        self.assertEqual(result["repetitions_with_a_result"], 1)
        report = (out / "report.md").read_text()
        self.assertIn("canceled_by_user", report)
        self.assertIn("1 of 3 planned repetitions produced a result", report)
        self.assertIn("SIGINT to the child's own process group", report)

    def test_a_parent_interrupt_between_children_is_terminal_and_preserved(self):
        out = self.tmp / "charres_parent_cancel"

        def runner(command, log_path, timeout_s, thermal_guard=None):
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("fake child output\n")
            note = command[command.index("--note") + 1]
            write_smoke_child(self.results, "host_s0_1", note)
            raise KeyboardInterrupt      # as if Ctrl-C landed in the parent, not in the child

        with quiet():
            code = charres.main(["--image", str(SMOKE_JPEG), "--resolutions", "320x240,640x480",
                                 "--out-dir", str(out), "--run"], runner=runner)
        self.assertEqual(code, 1)
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["status"], "canceled_by_user")
        self.assertEqual(result["repetitions_with_a_result"], 0)
        self.assertEqual(result["parent_error"]["error"], "KeyboardInterrupt")
        self.assertTrue((out / "parent_error.json").exists())
        self.assertEqual([r["status"] for r in result["steps"]], ["not_run", "not_run"])

    def test_a_timed_out_child_is_a_failure_with_the_stop_escalation_recorded(self):
        out = self.tmp / "charres_timeout"

        def runner(command, log_path, timeout_s, thermal_guard=None):
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("fake child output\n")
            note = command[command.index("--note") + 1]
            # A hard-killed child never rewrote its manifest: it is still at "running".
            write_smoke_child(self.results, "host_s0_1", note, status="running")
            return child_result(returncode=-9, status="timeout",
                                detail=f"the child exceeded the {timeout_s:g} s bound and was stopped",
                                escalation=["SIGINT to the child's own process group 99",
                                            "child still running 120 s after SIGINT; sending terminate"],
                                still_running=True)

        with quiet():
            code = charres.main(["--image", str(SMOKE_JPEG), "--resolutions", "320x240",
                                 "--child-timeout", "30", "--out-dir", str(out), "--run"], runner=runner)
        self.assertEqual(code, 1)
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["status"], "stopped_on_failure")
        self.assertIn("exceeded the 30 s bound", result["steps"][0]["failure"])
        self.assertIn("still running", result["steps"][0]["failure"])
        self.assertIs(result["steps"][0]["metrics"]["child_manifest_finalized"], False)
        self.assertEqual(result["steps"][0]["metrics"]["child_status"], "running")
        self.assertIn("stray `llama-server`", (out / "report.md").read_text())


# ---- BASE-05: inputs, manifest and gating ------------------------------------------------------

class TestPipelineInputs(unittest.TestCase):
    def test_cli_rejects_bad_arguments_without_running_anything(self):
        calls = []
        for argv in ([], ["--image", str(SMOKE_JPEG), "--duration", "0"],
                     ["--image", str(SMOKE_JPEG), "--fps", "-1"],
                     ["--image", str(SMOKE_JPEG), "--speed", "0"],
                     ["--image", str(SMOKE_JPEG), "--duration", "nan"],
                     ["--image", str(SMOKE_JPEG), "--mock-delay", "-1"],
                     ["--image", str(SMOKE_JPEG), "--timeout", "-5"],
                     ["--synthetic", "--synthetic-size", "0x600"],
                     ["--image", str(REPO / "nope.jpg")],
                     ["--image", str(SMOKE_JPEG), "--config", str(REPO / "nope.yaml")]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as caught, quiet():
                    charpipe.main(argv, child_runner=lambda *a: calls.append(a))
                self.assertNotEqual(caught.exception.code, 0)
        self.assertEqual(calls, [])

    def test_frozen_b0_config_is_read_and_valid(self):
        interval, facts = charpipe.load_b0_interval(REPO / "configs" / "b0_teacher.yaml")
        self.assertEqual(interval, 30.0)
        self.assertEqual(facts["config_id"], "B0_teacher")
        self.assertTrue(facts["b0_valid"])
        self.assertEqual(facts["sha256"], charpipe.sha256_file(REPO / "configs" / "b0_teacher.yaml"))

    def test_dry_run_writes_nothing_and_runs_nothing(self):
        tmp = tmpdir()
        out = tmp / "plan_only"
        calls = []
        with quiet():
            code = charpipe.main(["--image", str(SMOKE_JPEG), "--out-dir", str(out)],
                                 child_runner=lambda *a: calls.append(a))
        self.assertEqual(code, 0)
        self.assertFalse(out.exists())
        self.assertEqual(calls, [])

    def test_out_dir_is_never_overwritten(self):
        tmp = tmpdir()
        (tmp / "results.json").write_text("{}")
        with self.assertRaises(charpipe.UsageError):
            charpipe.check_out_dir(tmp)
        self.assertEqual((tmp / "results.json").read_text(), "{}")


class TestPipelineManifest(unittest.TestCase):
    def test_generated_manifest_passes_the_strict_stream_verification(self):
        tmp = tmpdir()
        frame = charpipe.image_info(SMOKE_JPEG)
        manifest = charpipe.build_stream_manifest(frame, "diagpipe_test", 30.0, 300, SMOKE_JPEG.name)
        self.assertTrue(manifest["purpose"].upper().startswith("DIAGNOSTIC"))
        self.assertEqual(manifest["manifest_version"], charpipe.MANIFEST_SCHEMA_VERSION)
        self.assertEqual(len(manifest["frames"]), 300)
        self.assertEqual(manifest["duration_s"], 10.0)
        self.assertEqual((manifest["width"], manifest["height"]), (550, 368))
        self.assertEqual({f["sha256"] for f in manifest["frames"]}, {frame["sha256"]})
        times = [f["t"] for f in manifest["frames"]]
        self.assertTrue(all(b > a for a, b in zip(times, times[1:])))
        problems, stats = verify_stream(manifest, SMOKE_JPEG.parent, check_hash=True, mode="official",
                                        check_images=True, strict_declared_inputs=True)
        self.assertEqual(problems, [])
        self.assertEqual(stats["unique_frame_files"], 1)
        self.assertEqual(stats["frames"], 300)
        (tmp / "manifest.json").write_text(json.dumps(manifest))

    def test_hash_in_the_manifest_is_the_real_file_hash(self):
        import hashlib
        frame = charpipe.image_info(SMOKE_JPEG)
        self.assertEqual(frame["sha256"], hashlib.sha256(SMOKE_JPEG.read_bytes()).hexdigest())
        manifest = charpipe.build_stream_manifest(frame, "s", 30.0, 3, "x.jpg")
        self.assertEqual(manifest["frames"][0]["sha256"], frame["sha256"])

    def test_default_plan_is_1800s_30fps_and_60_jobs(self):
        self.assertEqual(charpipe.expected_jobs(1799.9667, 30.0), 60)
        self.assertEqual(charpipe.expected_jobs(59.9667, 30.0), 2)
        _, facts = charpipe.load_b0_interval(REPO / "configs" / "b0_teacher.yaml")
        plan = charpipe.build_plan(charpipe.image_info(SMOKE_JPEG), "f.jpg", Path("/data"),
                                   Path("/tmp/plan_only"), 30.0, 1800.0, 1.0, 0.0, 30.0, facts,
                                   "python3", 2400.0)
        self.assertEqual(plan["stream"]["frames"], 54000)
        self.assertEqual(plan["stream"]["source_seconds"], 1800.0)
        self.assertEqual(plan["replay"]["expected_description_jobs"], 60)
        self.assertEqual(plan["base05_criterion"]["planned_status"], "fulfilled")
        self.assertIn("--mock-vlm", plan["command"])
        self.assertEqual(plan["command"][plan["command"].index("--speed") + 1], "1.0")

    def test_short_or_fast_runs_are_labelled_not_fulfilled(self):
        _, facts = charpipe.load_b0_interval(REPO / "configs" / "b0_teacher.yaml")
        frame = charpipe.image_info(SMOKE_JPEG)
        short = charpipe.build_plan(frame, "f.jpg", Path("/data"), Path("/tmp/p"), 30.0, 60.0, 1.0, 0.0,
                                    30.0, facts, "python3", 600.0)
        self.assertEqual(short["base05_criterion"]["planned_status"], "not_fulfilled")
        self.assertIn("shorter than the required 1800", " ".join(short["base05_criterion"]["shortfall"]))
        fast = charpipe.build_plan(frame, "f.jpg", Path("/data"), Path("/tmp/p"), 30.0, 1800.0, 4.0, 0.0,
                                   30.0, facts, "python3", 600.0)
        self.assertEqual(fast["base05_criterion"]["planned_status"], "not_fulfilled")
        self.assertIn("not the required 1x", " ".join(fast["base05_criterion"]["shortfall"]))
        self.assertEqual(fast["replay"]["speed_label"], "non_1x (4x)")


class TestSyntheticFrame(unittest.TestCase):
    def test_synthetic_frame_is_deterministic_and_decodable(self):
        tmp = tmpdir()
        a = charpipe.write_synthetic_frame(tmp / "a.jpg", 320, 240)
        b = charpipe.write_synthetic_frame(tmp / "b.jpg", 320, 240)
        self.assertEqual(a["sha256"], b["sha256"])
        self.assertEqual((a["width"], a["height"]), (320, 240))
        self.assertIn("synthetic", a["origin"].lower())
        problems, _ = verify_stream(charpipe.build_stream_manifest(a, "s", 30.0, 10, "a.jpg"), tmp,
                                    mode="official", strict_declared_inputs=True)
        self.assertEqual(problems, [])


# ---- BASE-05: execution against fake child evidence --------------------------------------------

def write_baseline_child(results_dir, run_id, note, n_jobs=60, status="completed", accounting_ok=True,
                         window=1800.0, pending=0, scope="diagnostic_mock_vlm", frames_declared=54000,
                         frames_emitted=None, busy_source_loss=0, capture_loss=0):
    """The files a real `run.py baseline --mock-vlm` child writes, with synthetic values."""
    run = Path(results_dir) / run_id
    run.mkdir(parents=True)
    emitted = frames_declared if frames_emitted is None else frames_emitted
    jobs = []
    for i in range(n_jobs):
        start = 100.0 + i * 30.0
        jobs.append({"job_id": f"j{i:05d}", "frame_id": f"s:{i:06d}", "source_id": "s",
                     "source_ts": i * 30.0, "capture_mono": start - 0.5, "enqueue_mono": start - 0.4,
                     "start_mono": start, "queue_wait_s": 0.4, "transport_s": 0.011,
                     "preprocess_s": 0.022, "t_send_mono": start + 0.044, "t_recv_mono": start + 0.055,
                     "end_mono": start + 0.077, "post_mono": start + 0.088,
                     "image_sha256": "SHA", "image_bytes": 44891, "parse_status": "ok", "n_people": 0})
    (run / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    (run / "run_manifest.json").write_text(json.dumps({
        "run_id": run_id, "config_id": "B0_teacher", "note": note, "evidence_scope": scope,
        "run_completion_status": status, "termination_reason": None if status == "completed" else "synthetic",
        "replay_speed": 1.0, "replay_speed_label": "1x", "observation_window_seconds": window,
        "run_wall_s": window + 1.0, "stream_end_reason": "stream_end", "drain_end_reason": "queue_empty",
        "source_stats": {"frames_emitted": emitted, "busy_source_loss": busy_source_loss,
                         "capture_loss": capture_loss},
        "job_frame_accounting": {"frames_seen": emitted, "sampling_skip": emitted - n_jobs,
                                 "offered": n_jobs, "accepted": n_jobs, "dropped_jobs": 0,
                                 "processed": n_jobs - pending, "failed": 0, "pending": pending},
        "accounting_checks": {"offered_eq_accepted_plus_dropped": accounting_ok},
        "accounting_ok": accounting_ok, "telemetry_summary": None,
        "stream_manifest_sha256": "MANIFESTSHA", "config_sha256": "CONFIGSHA",
        "preflight": {"mode": "diagnostic", "official": False, "ok": True}}))
    (run / "metrics_detail.json").write_text(json.dumps({
        "run_id": run_id, "jobs_total": n_jobs, "jobs_completed": n_jobs - pending,
        "records_posted": 0, "records_schema_valid": 0, "distributions": {}}))
    (run / "queue_trace.csv").write_text("mono,event,job_id,queue_len,in_flight,processed,failed\n")
    return run


class TestPipelineExecution(unittest.TestCase):
    def setUp(self):
        self.tmp = tmpdir()
        self.results = self.tmp / "results"
        self.results.mkdir()
        self.real_results = charpipe.RESULTS
        charpipe.RESULTS = self.results
        self.addCleanup(setattr, charpipe, "RESULTS", self.real_results)
        _cool = mock.patch.object(charpipe, "preflight_board_cool_enough",
                                  return_value={"ok": True, "temp_c": 40.0, "throttled_hex": "0x0"})
        _cool.start()
        self.addCleanup(_cool.stop)

    def runner_factory(self, **child):
        seen = {}

        def runner(command, env, log_path, timeout_s, log=print, thermal_guard=None):
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("fake child output\n")
            seen["command"], seen["env"], seen["timeout"] = command, env, timeout_s
            note = command[command.index("--note") + 1]
            stream = Path(command[command.index("--stream") + 1])
            seen["manifest"] = json.loads(stream.read_text())
            write_baseline_child(self.results, "diag_stream_1", note, **child)
            return child_result()
        return runner, seen

    def test_full_run_reports_counters_pace_and_honest_mock_labels(self):
        out = self.tmp / "charpipe"
        runner, seen = self.runner_factory()
        with quiet():
            code = charpipe.main(["--image", str(SMOKE_JPEG), "--out-dir", str(out), "--run"],
                                 child_runner=runner)
        self.assertEqual(code, 0)
        self.assertEqual(seen["env"]["EDGELOG_DATA_ROOT"], str(SMOKE_JPEG.parent.resolve()))
        self.assertEqual(len(seen["manifest"]["frames"]), 54000)
        result = json.loads((out / "results.json").read_text())
        summary = result["child_summary"]
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["base05_criterion"]["status"], "fulfilled")
        self.assertEqual(summary["evidence_scope"], "diagnostic_mock_vlm")
        counts = summary["counts"]
        self.assertEqual((counts["offered"], counts["accepted"], counts["processed"]), (60, 60, 60))
        self.assertEqual((counts["failed"], counts["pending"], counts["dropped_jobs"]), (0, 0, 0))
        self.assertIs(counts["offered_matches_expected"], True)
        self.assertEqual(summary["pace"]["frames_declared"], 54000)
        self.assertEqual(summary["pace"]["frames_not_emitted"], 0)
        stages = summary["stage_distributions"]
        self.assertAlmostEqual(stages["frame_read_s"]["p50"], 0.011)
        self.assertAlmostEqual(stages["record_write_s"]["p50"], 0.011, places=6)
        self.assertAlmostEqual(stages[charpipe.RESIDUAL_FIELD]["p50"], 0.033, places=6)
        self.assertAlmostEqual(stages["model_call_s"]["p50"], 0.011, places=6)
        self.assertEqual(stages["frame_read_s"]["n"], 60)
        report = (out / "report.md").read_text()
        self.assertIn("diagnostic_mock_vlm", report)
        self.assertIn("no timing here is VLM latency", report)
        self.assertIn("fulfilled", report)
        self.assertTrue((out / "stage_costs.csv").exists())
        self.assertTrue((out / "stream_manifest.json").exists())

    def test_heavy_source_loss_is_a_pace_outcome_not_a_protocol_failure(self):
        """P3-9: 24 000 of 54 000 frames lost - the protocol still completed, the pacing did not."""
        out = self.tmp / "charpipe_lossy"
        runner, _ = self.runner_factory(frames_emitted=30000, busy_source_loss=24000)
        with quiet():
            code = charpipe.main(["--image", str(SMOKE_JPEG), "--out-dir", str(out), "--run"],
                                 child_runner=runner)
        self.assertEqual(code, 0)       # a run that measured poor pacing is still a valid measurement
        result = json.loads((out / "results.json").read_text())
        criterion, summary = result["base05_criterion"], result["child_summary"]

        # 1. The protocol verdict is about the source clock and the accounting, and says so.
        self.assertEqual(criterion["status"], "fulfilled")
        self.assertIs(criterion["protocol_completed"], True)
        self.assertIn("source clock", criterion["means"])
        self.assertIn("that every declared frame was presented to the pipeline (see pace_outcome)",
                      criterion["does_not_mean"])

        # 2. The pacing outcome is separate, explicit and quantified.
        outcome = summary["pace_outcome"]
        self.assertEqual(outcome["status"], "source_loss_measured")
        self.assertEqual(criterion["pace_outcome_status"], "source_loss_measured")
        self.assertEqual((outcome["frames_emitted"], outcome["frames_declared"]), (30000, 54000))
        self.assertEqual(outcome["source_losses_total"], 24000)
        self.assertAlmostEqual(outcome["frames_emitted_fraction"], 30000 / 54000, places=6)
        self.assertAlmostEqual(outcome["source_loss_fraction"], 24000 / 54000, places=6)
        self.assertIn("30000 of 54000", outcome["statement"])
        self.assertIn("not a failure of the protocol", outcome["statement"])
        self.assertIsNone(outcome["declared_pace_tolerance"])
        self.assertIsNone(outcome["within_declared_pace_tolerance"])

        # 3. The frames still reconcile, which is the one pacing fact the protocol requires.
        pace = summary["pace"]
        self.assertIs(pace["frame_accounting_reconciles"], True)
        self.assertEqual((pace["frames_accounted"], pace["frames_unaccounted"]), (54000, 0))

        # 4. The report never implies the frames were all presented or that the pipeline kept pace.
        report = (out / "report.md").read_text()
        self.assertIn("BASE-05 protocol: fulfilled", report)
        self.assertIn("Source pace outcome: source_loss_measured", report)
        self.assertIn("It does **not** mean:", report)
        self.assertIn("that the pipeline kept pace with the source (see pace_outcome)", report)
        self.assertIn("No pace tolerance was declared, and none is required by the task", report)

    def test_unaccounted_frames_block_the_protocol(self):
        """Losses are fine; frames that are neither emitted nor counted as a loss are not."""
        out = self.tmp / "charpipe_unaccounted"
        runner, _ = self.runner_factory(frames_emitted=30000, busy_source_loss=1000)
        with quiet():
            code = charpipe.main(["--image", str(SMOKE_JPEG), "--out-dir", str(out), "--run"],
                                 child_runner=runner)
        self.assertEqual(code, 0)
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["base05_criterion"]["status"], "not_fulfilled")
        self.assertIs(result["base05_criterion"]["protocol_completed"], False)
        reasons = " ".join(result["base05_criterion"]["reasons"])
        self.assertIn("source frame accounting does not add up", reasons)
        self.assertIn("23000 unaccounted", reasons)
        pace = result["child_summary"]["pace"]
        self.assertIs(pace["frame_accounting_reconciles"], False)
        self.assertEqual(pace["frames_unaccounted"], 23000)
        # the pacing numbers are still reported, not suppressed by the protocol failure
        self.assertEqual(result["child_summary"]["pace_outcome"]["status"], "source_loss_measured")

    def test_a_declared_pace_tolerance_is_recorded_as_a_team_choice(self):
        out = self.tmp / "charpipe_tolerance"
        runner, _ = self.runner_factory(frames_emitted=30000, busy_source_loss=24000)
        with quiet():
            charpipe.main(["--image", str(SMOKE_JPEG), "--pace-tolerance", "0.1",
                           "--out-dir", str(out), "--run"], child_runner=runner)
        result = json.loads((out / "results.json").read_text())
        outcome = result["child_summary"]["pace_outcome"]
        self.assertEqual(outcome["declared_pace_tolerance"], 0.1)
        self.assertIs(outcome["within_declared_pace_tolerance"], False)
        self.assertEqual(result["base05_criterion"]["status"], "fulfilled")   # never changes the verdict
        self.assertIn("team reporting choice, not a spec-required minimum",
                      (out / "report.md").read_text())
        with self.assertRaises(SystemExit), quiet():
            charpipe.main(["--image", str(SMOKE_JPEG), "--pace-tolerance", "1.5"])

    def test_a_clean_run_reports_no_source_loss(self):
        out = self.tmp / "charpipe_clean"
        runner, _ = self.runner_factory()
        with quiet():
            charpipe.main(["--image", str(SMOKE_JPEG), "--out-dir", str(out), "--run"], child_runner=runner)
        outcome = json.loads((out / "results.json").read_text())["child_summary"]["pace_outcome"]
        self.assertEqual(outcome["status"], "no_source_loss")
        self.assertEqual(outcome["source_loss_fraction"], 0.0)
        self.assertEqual(outcome["frames_emitted_fraction"], 1.0)
        self.assertIn("no frame was dropped", outcome["statement"])

    def test_the_residual_is_named_and_described_for_what_it_contains(self):
        out = self.tmp / "charpipe_residual"
        runner, _ = self.runner_factory()
        with quiet():
            charpipe.main(["--image", str(SMOKE_JPEG), "--out-dir", str(out), "--run"], child_runner=runner)
        report = (out / "report.md").read_text()
        self.assertNotIn("hash_parse_residual_s", report)
        self.assertIn(charpipe.RESIDUAL_FIELD, report)
        for phrase in ("SHA-256 of the frame", "raw request and response files",
                       "parsing plus schema-checking", "not a measurement of hashing or parsing on its own"):
            self.assertIn(phrase, report)
        self.assertIn("neither base64-encodes the frame nor serialises and sends an HTTP request", report)
        stages = [row["stage"] for row in csv.DictReader(io.StringIO((out / "stage_costs.csv").read_text()))]
        self.assertIn(charpipe.RESIDUAL_FIELD, stages)

    def test_damaged_child_evidence_is_reported_not_crashed_on(self):
        out = self.tmp / "charpipe_damaged"

        def runner(command, env, log_path, timeout_s, log=print, thermal_guard=None):
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("fake child output\n")
            note = command[command.index("--note") + 1]
            run = write_baseline_child(self.results, "diag_stream_damaged", note, n_jobs=3, window=2.0)
            lines = (run / "jobs.jsonl").read_text().splitlines()
            lines[1] = '{"job_id": "j00001", "transport_s"'          # truncated by a hard stop
            lines.append('{"job_id": "j00002", "transport_s": "slow", "start_mono": 1, "end_mono": null}')
            (run / "jobs.jsonl").write_text("\n".join(lines) + "\n")
            manifest = json.loads((run / "run_manifest.json").read_text())
            manifest["observation_window_seconds"] = float("nan")
            manifest["source_stats"] = "lost"
            (run / "run_manifest.json").write_text(json.dumps(manifest))
            (run / "metrics_detail.json").write_text("[]")
            return child_result()

        with quiet():
            code = charpipe.main(["--image", str(SMOKE_JPEG), "--duration", "2", "--out-dir", str(out),
                                  "--run"], child_runner=runner)
        self.assertEqual(code, 0)                       # the child itself completed; the evidence is partial
        summary = json.loads((out / "results.json").read_text())["child_summary"]
        reasons = summary["unavailable_metrics_and_reasons"]
        self.assertIn("line 2", reasons["jobs_jsonl"])
        self.assertIn("not a finite number", reasons["observation_window_seconds"])
        self.assertIn("frames_emitted", reasons)
        self.assertIsNone(summary["pace"]["observation_window_seconds"])
        self.assertIsNone(summary["pace"]["effective_fps"])
        self.assertIn("not a JSON object", reasons["metrics_detail"])
        self.assertEqual(summary["stage_distributions"]["frame_read_s"]["n"], 2)   # the usable lines only
        self.assertEqual(json.loads((out / "results.json").read_text())["base05_criterion"]["status"],
                         "not_fulfilled")

    def test_unavailable_power_and_quality_metrics_keep_their_reasons(self):
        out = self.tmp / "charpipe_unavail"
        runner, _ = self.runner_factory()
        with quiet():
            charpipe.main(["--image", str(SMOKE_JPEG), "--out-dir", str(out), "--run"], child_runner=runner)
        result = json.loads((out / "results.json").read_text())
        reasons = result["child_summary"]["unavailable_metrics_and_reasons"]
        self.assertIn("telemetry.py", reasons["temperature_peak_c"])
        self.assertIn("telemetry.py", reasons["peak_memory_bytes"])
        self.assertIn("telemetry.py", reasons["average_pi_rail_power_w"])
        self.assertIn("mock VLM", reasons["vlm_duty_cycle"])
        self.assertIn("ground-truth", reasons["entry_recall"])
        self.assertIsNone(result["child_summary"]["telemetry_summary"])

    def test_short_smoke_run_is_not_a_completed_base05(self):
        out = self.tmp / "charpipe_short"
        runner, seen = self.runner_factory(n_jobs=1, window=2.0)
        with quiet():
            code = charpipe.main(["--image", str(SMOKE_JPEG), "--duration", "2", "--out-dir", str(out),
                                  "--run"], child_runner=runner)
        self.assertEqual(code, 0)                       # the run itself succeeded
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["base05_criterion"]["status"], "not_fulfilled")
        joined = " ".join(result["base05_criterion"]["reasons"])
        self.assertIn("shorter than the required 1800", joined)
        self.assertEqual(len(seen["manifest"]["frames"]), 60)

    def test_incomplete_child_is_reported_and_fails_the_criterion(self):
        out = self.tmp / "charpipe_bad"
        runner, _ = self.runner_factory(status="terminated", accounting_ok=False, pending=3)
        with quiet():
            code = charpipe.main(["--image", str(SMOKE_JPEG), "--out-dir", str(out), "--run"],
                                 child_runner=runner)
        self.assertEqual(code, 1)
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["status"], "child_incomplete")
        reasons = " ".join(result["base05_criterion"]["reasons"])
        self.assertIn("child run status is 'terminated'", reasons)
        self.assertIn("accounting checks did not all pass", reasons)
        self.assertIn("3 job(s) still pending", reasons)

    def test_a_stale_run_folder_is_never_adopted(self):
        out = self.tmp / "charpipe_stale"
        write_baseline_child(self.results, "diag_someone_else", "another developer's note")

        def runner(command, env, log_path, timeout_s, log=print, thermal_guard=None):
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("child exited before creating a folder\n")
            return child_result(returncode=1)

        with quiet():
            code = charpipe.main(["--image", str(SMOKE_JPEG), "--duration", "2", "--out-dir", str(out),
                                  "--run"], child_runner=runner)
        self.assertEqual(code, 1)
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["status"], "failed")
        self.assertIn("no results folder", result["failure"])
        self.assertIsNone(result["child_summary"])

    def test_an_interrupted_pipeline_run_is_canceled_not_completed(self):
        out = self.tmp / "charpipe_cancel"

        def runner(command, env, log_path, timeout_s, log=print, thermal_guard=None):
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("fake child output\n")
            note = command[command.index("--note") + 1]
            write_baseline_child(self.results, "diag_stream_cancel", note, n_jobs=1, window=2.0,
                                 status="running")      # hard-killed: run.py never finalized it
            return child_result(returncode=1, status="interrupted",
                                detail="interrupted by the user; SIGINT was forwarded to the child",
                                escalation=["SIGINT to the child's own process group 77"],
                                still_running=True)

        with quiet():
            code = charpipe.main(["--image", str(SMOKE_JPEG), "--duration", "2", "--out-dir", str(out),
                                  "--run"], child_runner=runner)
        self.assertEqual(code, 1)
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["status"], "canceled_by_user")
        self.assertIn("still running after the full stop escalation", result["failure"])
        self.assertEqual(result["base05_criterion"]["status"], "not_fulfilled")
        self.assertIs(result["child_summary"]["child_manifest_finalized"], False)
        self.assertIn("stopped before finalizing its run manifest",
                      " ".join(result["base05_criterion"]["reasons"]))
        report = (out / "report.md").read_text()
        self.assertIn("SIGINT to the child's own process group 77", report)
        self.assertIn("stray `run.py`", report)
        self.assertIn("Child run manifest finalized by run.py: **False**", report)

    def test_a_parent_interrupt_outside_the_child_is_terminal_and_preserved(self):
        out = self.tmp / "charpipe_parent_cancel"

        def runner(command, env, log_path, timeout_s, log=print, thermal_guard=None):
            raise KeyboardInterrupt

        with quiet():
            code = charpipe.main(["--image", str(SMOKE_JPEG), "--duration", "2", "--out-dir", str(out),
                                  "--run"], child_runner=runner)
        self.assertEqual(code, 1)
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["status"], "canceled_by_user")
        self.assertEqual(result["parent_error"]["error"], "KeyboardInterrupt")
        self.assertTrue((out / "parent_error.json").exists())
        self.assertTrue((out / "stream_manifest.json").exists())    # what was written is kept
        self.assertIsNone(result["child_summary"])

    def test_synthetic_frame_run_uses_the_generated_image(self):
        out = self.tmp / "charpipe_syn"
        runner, seen = self.runner_factory(n_jobs=1, window=2.0)
        with quiet():
            charpipe.main(["--synthetic", "--duration", "2", "--out-dir", str(out), "--run"],
                          child_runner=runner)
        generated = out / "frames" / "synthetic_pattern.jpg"
        self.assertTrue(generated.exists())
        self.assertEqual(seen["env"]["EDGELOG_DATA_ROOT"], str(out))
        self.assertEqual(seen["manifest"]["frames"][0]["sha256"], charpipe.sha256_file(generated))
        problems, _ = verify_stream(seen["manifest"], out, mode="official", strict_declared_inputs=True)
        self.assertEqual(problems, [])


# ---- owned-child control (short real subprocesses, no model and no network) --------------------

SLEEPER = ("import os, sys, time\n"
           "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
           "time.sleep(60)\n")
SLEEPER_WITH_DESCENDANT = ("import os, subprocess, sys, time\n"
                           "kid = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                           "open(sys.argv[1], 'w').write(f'{os.getpid()} {kid.pid}')\n"
                           "time.sleep(60)\n")
STUBBORN = ("import os, signal, sys, time\n"
            "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
            "time.sleep(60)\n")
# The reviewer's case: the direct child dies on the first SIGINT, but the grandchild it started
# ignores SIGINT and SIGTERM. Stopping must not finish just because the direct child is gone.
# The grandchild reports readiness only once its handlers are installed, and the direct child waits
# for that before publishing its pid file, so the test never races the interpreter's start-up.
_STUBBORN_GRANDCHILD = ("import signal, sys, time; "
                        "signal.signal(signal.SIGINT, signal.SIG_IGN); "
                        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                        "open(sys.argv[1], 'w').write('ready'); "
                        "time.sleep(60)")
_SPAWN_STUBBORN = (
    "ready = sys.argv[1] + '.ready'\n"
    f"kid = subprocess.Popen([sys.executable, '-c', {_STUBBORN_GRANDCHILD!r}, ready])\n"
    "while not os.path.exists(ready):\n"
    "    time.sleep(0.01)\n"
    "open(sys.argv[1], 'w').write(f'{os.getpid()} {kid.pid}')\n")
SLEEPER_WITH_STUBBORN_DESCENDANT = ("import os, subprocess, sys, time\n" + _SPAWN_STUBBORN
                                    + "time.sleep(60)\n")
# The same stray, but the direct child finishes on its own instead of waiting to be stopped.
EXITS_WITH_STUBBORN_DESCENDANT = "import os, subprocess, sys, time\n" + _SPAWN_STUBBORN
# A grandchild that exits immediately becomes a zombie until its parent dies and init reaps it;
# that transient must not be reported as a surviving process.
SLEEPER_WITH_SHORT_DESCENDANT = (
    "import os, subprocess, sys, time\n"
    "kid = subprocess.Popen([sys.executable, '-c', 'pass'])\n"
    "time.sleep(0.3)\n"
    "open(sys.argv[1], 'w').write(f'{os.getpid()} {kid.pid}')\n"
    "time.sleep(60)\n")


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_gone(pid, timeout=10.0):
    """An orphaned descendant is reaped by init a moment after it dies."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and alive(pid):
        time.sleep(0.05)
    return not alive(pid)


def interrupt_this_process_when(path, timeout=20.0):
    """Send SIGINT to the test process itself once the child has reported its PID."""
    def wait():
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not Path(path).exists():
            time.sleep(0.02)
        time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGINT)
    thread = threading.Thread(target=wait, daemon=True)
    thread.start()
    return thread


@unittest.skipUnless(hasattr(os, "setsid"), "owned-session control needs POSIX sessions")
class TestOwnedChildControl(unittest.TestCase):
    """The reviewer's case: Ctrl-C in the parent must not leave the child running."""

    def setUp(self):
        self.tmp = tmpdir()

    def start(self, source, name="child.pid"):
        pid_file = self.tmp / name
        proc = subprocess.Popen([sys.executable, "-c", source, str(pid_file)],
                                start_new_session=True, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: proc.kill() if proc.poll() is None else None)
        return proc, pid_file

    def test_resolution_default_runner_stops_its_child_on_a_parent_interrupt(self):
        pid_file = self.tmp / "child.pid"
        command = [sys.executable, "-c", SLEEPER, str(pid_file)]
        interrupt_this_process_when(pid_file)
        started = time.monotonic()
        with quiet():
            result = charres.default_runner(command, self.tmp / "child.log", timeout_s=60)
        self.assertEqual(result["status"], "interrupted")
        self.assertFalse(result["child_still_running"], result)
        self.assertLess(time.monotonic() - started, 30.0)
        self.assertFalse(alive(int(pid_file.read_text())))      # the child is gone, not orphaned
        self.assertTrue(any("SIGINT" in step for step in result["escalation"]), result["escalation"])
        self.assertIn("python", (self.tmp / "child.log").read_text().lower())

    def test_pipeline_child_runner_stops_its_child_on_a_parent_interrupt(self):
        pid_file = self.tmp / "child.pid"
        command = [sys.executable, "-c", SLEEPER, str(pid_file)]
        interrupt_this_process_when(pid_file)
        result = charpipe.default_child_runner(command, dict(os.environ), self.tmp / "child.log",
                                               60, log=lambda *a: None)
        self.assertEqual(result["status"], "interrupted")
        self.assertFalse(result["child_still_running"], result)
        self.assertFalse(alive(int(pid_file.read_text())))

    def test_a_descendant_of_our_child_is_stopped_too(self):
        proc, pid_file = self.start(SLEEPER_WITH_DESCENDANT)
        while not pid_file.exists():
            time.sleep(0.02)
        child_pid, grandchild_pid = (int(part) for part in pid_file.read_text().split())
        self.assertTrue(alive(grandchild_pid))
        escalation = charchild.stop_child(proc, grace_s=10.0, kill_wait_s=5.0)
        self.assertIsNotNone(proc.poll())
        self.assertTrue(wait_gone(child_pid), "the child survived the stop")
        self.assertTrue(wait_gone(grandchild_pid), "the descendant survived the stop")
        self.assertTrue(any("process group" in step for step in escalation), escalation)

    def test_a_grandchild_that_ignores_sigint_and_sigterm_is_still_killed(self):
        """The direct child dies on SIGINT (-2); the grandchild must not be left behind."""
        proc, pid_file = self.start(SLEEPER_WITH_STUBBORN_DESCENDANT)
        while not pid_file.exists():
            time.sleep(0.02)
        child_pid, grandchild_pid = (int(part) for part in pid_file.read_text().split())
        self.addCleanup(lambda: alive(grandchild_pid) and os.kill(grandchild_pid, signal.SIGKILL))
        self.assertTrue(alive(grandchild_pid))
        group = charchild.owned_group(proc)
        self.assertEqual(group, proc.pid)                 # the session we created, nothing else
        escalation = charchild.stop_child(proc, grace_s=0.2, kill_wait_s=0.2, group=group)
        self.assertEqual(proc.returncode, -signal.SIGINT)  # the direct child did die on SIGINT
        self.assertTrue(wait_gone(child_pid), "the direct child survived")
        self.assertTrue(wait_gone(grandchild_pid),
                        f"the signal-ignoring grandchild survived the stop: {escalation}")
        joined = " ".join(escalation)
        self.assertIn("process group", joined)
        self.assertIn("still holds at least one member", joined)
        self.assertIn("kill to the child's own process group", joined)
        direct, members, _ = charchild.survivors(proc, group)
        self.assertFalse(direct)
        self.assertFalse(members)

    def test_run_child_does_not_leak_a_descendant_when_the_child_exits_normally(self):
        """A child that finishes on its own can still leave a stray in the session we created."""
        pid_file = self.tmp / "child.pid"
        result = charchild.run_child([sys.executable, "-c", EXITS_WITH_STUBBORN_DESCENDANT,
                                      str(pid_file)],
                                     self.tmp / "child.log", timeout_s=30, progress_s=0.2,
                                     log=lambda *a: None, leak_grace_s=0.2, leak_kill_wait_s=0.2)
        grandchild_pid = int(pid_file.read_text().split()[1])
        self.addCleanup(lambda: alive(grandchild_pid) and os.kill(grandchild_pid, signal.SIGKILL))
        self.assertEqual((result["status"], result["returncode"]), ("completed", 0))
        self.assertFalse(result["child_still_running"])
        self.assertFalse(result["descendants_still_running"], result["escalation"])
        self.assertTrue(wait_gone(grandchild_pid), f"stray left behind: {result['escalation']}")
        joined = " ".join(result["escalation"])
        self.assertIn("still has members", joined)
        self.assertIn("kill to the child's own process group", joined)

    def test_a_descendant_that_is_merely_waiting_to_be_reaped_is_not_a_survivor(self):
        """A zombie grandchild must not raise a false stray alarm."""
        proc, pid_file = self.start(SLEEPER_WITH_SHORT_DESCENDANT)
        while not pid_file.exists():
            time.sleep(0.02)
        escalation = charchild.stop_child(proc, grace_s=5.0, kill_wait_s=5.0)
        self.assertIsNotNone(proc.poll())
        joined = " ".join(escalation)
        self.assertIn("SIGINT to the child's own process group", joined)
        self.assertNotIn("escalating", joined)            # one step was enough
        self.assertNotIn("still holds at least one member", joined)
        direct, members, _ = charchild.survivors(proc, charchild.owned_group(proc))
        self.assertFalse(direct or members)

    def test_group_probing_refuses_a_group_we_did_not_create(self):
        shared = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
        self.addCleanup(lambda: shared.kill() if shared.poll() is None else None)
        self.assertIsNone(charchild.owned_group(shared))   # same group as the test process
        self.assertEqual(charchild.group_members_remain(None), (False, None))
        shared.kill()
        shared.wait(timeout=10)
        self.assertIsNone(charchild.owned_group(shared))   # reaped: no group to read

    def test_a_child_that_ignores_signals_is_escalated_to_kill(self):
        proc, pid_file = self.start(STUBBORN)
        while not pid_file.exists():
            time.sleep(0.02)
        escalation = charchild.stop_child(proc, grace_s=0.5, kill_wait_s=0.5)
        self.assertIsNotNone(proc.poll())
        self.assertTrue(wait_gone(int(pid_file.read_text())))
        self.assertTrue(any("terminate" in step for step in escalation), escalation)
        self.assertTrue(any("kill" in step for step in escalation), escalation)

    def test_a_child_over_its_bound_is_stopped_and_reported_as_a_timeout(self):
        pid_file = self.tmp / "child.pid"
        command = [sys.executable, "-c", SLEEPER, str(pid_file)]
        result = charchild.run_child(command, self.tmp / "child.log", timeout_s=0.5,
                                     progress_s=0.2, log=lambda *a: None)
        self.assertEqual(result["status"], "timeout")
        self.assertIn("0.5 s bound", result["detail"])
        self.assertFalse(result["child_still_running"])
        self.assertTrue(wait_gone(int(pid_file.read_text())))

    def test_a_child_that_finishes_on_its_own_is_completed(self):
        result = charchild.run_child([sys.executable, "-c", "print('done')"], self.tmp / "ok.log",
                                     timeout_s=30, progress_s=0.2, log=lambda *a: None)
        self.assertEqual((result["status"], result["returncode"]), ("completed", 0))
        self.assertFalse(result["child_still_running"])
        self.assertIn("done", (self.tmp / "ok.log").read_text())

    def test_stop_child_on_an_exited_child_is_a_no_op(self):
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait(timeout=30)
        self.assertEqual(charchild.stop_child(proc), ["child had already exited"])


class TestArtifactLoaders(unittest.TestCase):
    def test_jsonl_lines_that_are_broken_are_skipped_and_reported(self):
        tmp = tmpdir()
        path = tmp / "jobs.jsonl"
        path.write_text('{"job_id": "j0"}\nnot json\n[1,2]\n\n{"job_id": "j1"}\n')
        rows, problems = charchild.read_jsonl_objects(path)
        self.assertEqual([r["job_id"] for r in rows], ["j0", "j1"])
        self.assertEqual(len(problems), 2)
        self.assertIn("line 2", problems[0])
        self.assertIn("line 3", problems[1])
        self.assertEqual(charchild.read_jsonl_objects(tmp / "missing.jsonl")[0], [])

    def test_finite_rejects_what_is_not_a_measurement(self):
        for bad in (None, True, False, "1.0", float("nan"), float("inf"), float("-inf"), [1]):
            self.assertIsNone(charchild.finite(bad), bad)
        self.assertEqual(charchild.finite(0), 0.0)        # a measured zero is a measurement
        self.assertEqual(charchild.finite(-1.5), -1.5)

    def test_json_object_loader_reports_shape_and_damage(self):
        tmp = tmpdir()
        (tmp / "list.json").write_text("[1]")
        (tmp / "broken.json").write_text("{")
        self.assertEqual(charchild.read_json_object(tmp / "list.json")[0], {})
        self.assertIn("not a JSON object", charchild.read_json_object(tmp / "list.json")[1])
        self.assertIn("not valid JSON", charchild.read_json_object(tmp / "broken.json")[1])
        self.assertIn("cannot be read", charchild.read_json_object(tmp / "gone.json")[1])


if __name__ == "__main__":
    unittest.main()
