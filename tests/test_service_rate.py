"""Focused checks for the BASE-06 service-rate wrapper (scripts/characterize_service_rate.py).

No real model runs here. The cadence claim is pinned with the **real** `BaselineScheduler` over a
`FakeClock`, the verdict logic is pinned with fake child evidence whose numbers are obviously
synthetic, and one short driver smoke runs the **real** `run.py baseline` with `--mock-vlm` to prove
that the manifests this wrapper generates pass the trusted CLI's own preflight. A mock child can never
become a result: the wrapper refuses it as evidence, which is itself asserted below.

    python -m unittest tests.test_service_rate -v
"""
import contextlib
import csv
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import characterize_child as charchild  # noqa: E402
import characterize_pipeline as charpipe  # noqa: E402
import characterize_service_rate as charsvc  # noqa: E402
import config as b0config  # noqa: E402
from baseline_scheduler import BaselineScheduler  # noqa: E402
from data.verify_stream import verify_stream  # noqa: E402
from frame_source import FakeClock, ReplaySource  # noqa: E402
from record_sink import RecordSink  # noqa: E402
from vlm_client import MockVLM  # noqa: E402

FRAME = REPO / "data" / "smoke" / "synthetic_scene.jpg"
B0_CONFIG = REPO / "configs" / "b0_teacher.yaml"
# Obviously synthetic service/wait values for the fake child evidence.
SERVICES = (500.0, 600.0, 700.0)
# The real contract values a child records, so the protocol proof is exercised against the actual
# frozen B0 chain rather than against dummy placeholders.
B0_FACTS = b0config.load_config(B0_CONFIG)
REAL_CONFIG_SHA = charchild.sha256_file(B0_CONFIG)
REAL_ARTIFACT_SHAS = sorted({B0_FACTS["model"]["language_artifact_sha256"],
                             B0_FACTS["model"]["vision_artifact_sha256"]})
REAL_RUNTIME_COMMIT = B0_FACTS["runtime"]["commit"]
REAL_MAX_TOKENS = B0_FACTS["run_limits"]["max_tokens"]


def tmpdir():
    return Path(tempfile.mkdtemp()).resolve()


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()) as output:
        yield output


def child_result(returncode=0, status="completed", detail=None, escalation=(), still_running=False):
    return {"returncode": returncode, "status": status, "detail": detail,
            "escalation": list(escalation), "child_still_running": still_running,
            "descendants_still_running": False, "process_group": None, "wall_s": 0.1}


def plan_for(tmp, intervals="400,900", offers=3, out=None, jitter=1.0):
    """The wrapper's own plan, built the way main() builds it (no files written)."""
    interval_s, facts = charsvc.b0_config_facts(B0_CONFIG)
    frame = charpipe.image_info(FRAME)
    out_dir = out or (tmp / "session")
    return charsvc.build_plan(frame, Path(frame["path"]).name, Path(frame["path"]).parent, out_dir,
                              charsvc.parse_intervals(intervals, interval_s), offers, facts,
                              "python3", [], jitter)


def write_service_child(results_dir, run_id, note, offer_interval_s=400.0, offers=3,
                        waits=(0.0, 0.0, 0.0), services=SERVICES, pending=0, failed=0, stopped=0,
                        status="completed", scope="diagnostic_pi_device_evidence", real_launch=True,
                        sampling_skip=0, telemetry=None, offered=None, finish_reasons=None,
                        gap_overrides=None, config_sha=REAL_CONFIG_SHA,
                        artifact_shas=tuple(REAL_ARTIFACT_SHAS),
                        runtime_commit=REAL_RUNTIME_COMMIT, max_tokens=REAL_MAX_TOKENS,
                        sampling_verified=True, cache_observed_verified=True, preflight_ok=True,
                        config_id="B0_teacher", speed=1.0, speed_label="1x", extra_lines=(),
                        cache_checks=None, full_cache_proof=False, repeat_check_run=False):
    """The files a real `run.py baseline` child writes for one BASE-06 point, with synthetic values.

    The protocol fields are the **real** frozen-B0 contract values (config SHA-256, artifact hashes,
    pinned llama.cpp commit, 4096-token budget) so the proof is exercised against the actual chain.
    """
    run = Path(results_dir) / run_id
    (run / "requests").mkdir(parents=True)
    offered = offers if offered is None else offered
    jobs, t = [], 1000.0
    gaps = list(gap_overrides or [offer_interval_s] * max(0, len(waits) - 1))
    enqueue = t
    for i in range(len(waits)):
        if i:
            enqueue += gaps[i - 1]
        start = enqueue + waits[i]
        service = services[i % len(services)]
        outcome = "ok"
        if failed and i >= len(waits) - failed:
            outcome = "request_error"
        elif stopped and i >= len(waits) - failed - stopped:
            outcome = "stopped_in_flight"
        finish = (finish_reasons[i] if finish_reasons and i < len(finish_reasons)
                  else ("stop" if outcome == "ok" else None))
        if finish == "length" and outcome == "ok":
            outcome = "truncated"
        jobs.append({
            "job_id": f"j{i:05d}", "frame_id": f"s:{i:06d}", "source_id": "s",
            "source_ts": i * offer_interval_s, "capture_mono": enqueue - 0.01,
            "enqueue_mono": enqueue, "start_mono": start, "queue_wait_s": waits[i],
            "transport_s": 0.0001, "preprocess_s": 0.0005, "t_send_mono": start + 0.001,
            "t_recv_mono": start + service, "end_mono": start + service,
            "post_mono": start + service + 0.001, "image_sha256": "SHA", "image_bytes": 44891,
            "parse_status": outcome, "finish_reason": finish, "schema_violations": [],
            "error": None if outcome != "request_error" else "request_error: synthetic",
            "n_people": 0 if outcome == "ok" else None,
            "timings": ({"t_img_encode_ms": 18000.0, "t_img_decode_ms": 320000.0,
                         "prompt_ms": 446000.0, "predicted_ms": 54000.0, "predicted_n": 99,
                         "n_img_tokens": 475} if outcome in ("ok", "truncated") else {}),
        })
    lines = [json.dumps(j) for j in jobs] + list(extra_lines)
    (run / "jobs.jsonl").write_text("".join(line + "\n" for line in lines))
    processed = sum(1 for j in jobs if j["parse_status"] in ("ok", "truncated"))
    (run / "run_manifest.json").write_text(json.dumps({
        "run_id": run_id, "config_id": config_id, "note": note, "evidence_scope": scope,
        "run_completion_status": status, "termination_reason": None if status == "completed" else "synthetic",
        "replay_speed": speed, "replay_speed_label": speed_label,
        "observation_window_seconds": offers * offer_interval_s,
        "run_wall_s": offers * offer_interval_s + 100.0, "cold_load_s": 6.0,
        "stream_end_reason": "stream_end", "drain_end_reason": "queue_empty",
        "source_stats": {"frames_emitted": offered, "busy_source_loss": 0, "capture_loss": 0},
        "job_frame_accounting": {"frames_seen": offered, "sampling_skip": sampling_skip,
                                 "offered": offered, "accepted": offered, "dropped_jobs": 0,
                                 "processed": processed, "failed": failed, "pending": pending},
        "accounting_checks": {"offered_eq_accepted_plus_dropped": True},
        "accounting_ok": True, "telemetry_summary": telemetry,
        "sampling_verified": sampling_verified, "sampling_effective": {"temperature": 0.6},
        # The shape an unmodified B0 run really has: the observed per-request proof is available, the
        # strict six-check proof is not, because B0 never sends the two repeat requests.
        "baseline_cache_observed_requests_verified": cache_observed_verified,
        "baseline_cache_disabled_verified": full_cache_proof,
        "cache_repeat_check_run": repeat_check_run,
        "cache_checks": (dict.fromkeys(charsvc.OBSERVED_CACHE_CHECKS, True)
                         | {charsvc.REPEAT_CACHE_CHECK: None}) if cache_checks is None else cache_checks,
        "generator_limits_and_watchdog": {"max_tokens": max_tokens, "request_timeout_seconds": 7200},
        "runtime_launch_command": (["llama-server", "-m", "qwen3.5-2b-bf16.gguf"] if real_launch
                                   else "mock_vlm (no server)"),
        "model_artifacts": [{"path": f"artifact{i}.gguf", "sha256": sha}
                            for i, sha in enumerate(artifact_shas)],
        "llama_cpp_commit": runtime_commit, "code_commit": "deadbeef",
        "stream_manifest_sha256": "MANIFESTSHA", "config_sha256": config_sha,
        "preflight": {"mode": "diagnostic", "official": False, "ok": preflight_ok}}))
    (run / "metrics_detail.json").write_text(json.dumps(
        {"run_id": run_id, "jobs_total": len(jobs), "records_posted": processed,
         "records_schema_valid": processed, "distributions": {}}))
    rows = ["mono,event,job_id,queue_len,in_flight,processed,failed"]
    for i, job in enumerate(jobs):
        rows.append(f"{job['enqueue_mono']:.3f},enqueue,{job['job_id']},{i + 1},0,0,0")
        rows.append(f"{job['start_mono']:.3f},start,{job['job_id']},{len(jobs) - i - 1},1,{i},0")
        rows.append(f"{job['end_mono']:.3f},finish,{job['job_id']},{len(jobs) - i - 1},0,{i + 1},0")
    rows.append(f"{jobs[0]['enqueue_mono']:.3f},sample,,1,1,0,0")       # sparse heartbeat, 400 s apart
    rows.append(f"{jobs[0]['enqueue_mono'] + 400:.3f},sample,,1,1,0,0")
    rows.append(f"{jobs[-1]['post_mono']:.3f},end,,0,0,{processed},{failed}")
    (run / "queue_trace.csv").write_text("\n".join(rows) + "\n")
    return run


def summarize(tmp, **child):
    """(summary, assessment) for one fake point, planned at the interval the child was written at."""
    interval = child.get("offer_interval_s", 400.0)
    offers = child.setdefault("offers", len(child.get("waits", (0.0, 0.0, 0.0))))
    plan = plan_for(tmp, intervals=f"{interval:g}", offers=offers)
    point = plan["points"][0]
    results = tmp / "results"
    results.mkdir(exist_ok=True)
    run = write_service_child(results, f"diag_{len(list(results.iterdir()))}", point["marker"], **child)
    summary = charsvc.summarize_point(run, point, plan)
    return summary, charsvc.assess_point(summary, point, plan["jitter_tolerance_s"])


# ---- the cadence claim, pinned with the real scheduler ----------------------------------------

class TestCadence(unittest.TestCase):
    def offer_once(self, offer_interval_s, offers):
        """Run the real BaselineScheduler over a generated manifest on one shared fake clock."""
        tmp = tmpdir()
        shutil.copyfile(FRAME, tmp / FRAME.name)
        frame = charpipe.image_info(tmp / FRAME.name)
        manifest = charpipe.build_stream_manifest(frame, "diagbase06_test", 1.0 / offer_interval_s,
                                                  offers, FRAME.name)
        clock = FakeClock()
        sink = RecordSink(tmp / "run", "t", "B0_teacher", {}, clock=clock)
        source = ReplaySource(manifest, tmp, speed=1.0, clock=clock)
        result = BaselineScheduler(source, MockVLM(delay_s=0.0, clock=clock), sink, interval_s=30.0,
                                   clock=clock, log=lambda m: None).run()
        sink.close()
        jobs = [json.loads(line) for line in (tmp / "run" / "jobs.jsonl").read_text().splitlines()]
        return manifest, result, jobs

    def test_frame_spacing_is_the_offer_interval_and_nothing_is_skipped(self):
        for interval in (30.0, 400.0, 900.0):
            with self.subTest(offer_interval_s=interval):
                manifest, result, jobs = self.offer_once(interval, 3)
                acct = result["accounting"]
                self.assertEqual(acct["offered"], 3)
                self.assertEqual(acct["sampling_skip"], 0)       # every frame clears the next tick
                self.assertEqual(acct["frames_seen"], 3)
                self.assertTrue(result["accounting_ok"])
                self.assertEqual([round(j["source_ts"], 3) for j in jobs],
                                 [0.0, interval, 2 * interval])
                gaps = [round(b["enqueue_mono"] - a["enqueue_mono"], 3)
                        for a, b in zip(jobs, jobs[1:])]
                self.assertEqual(gaps, [interval, interval])     # offers land on the grid
                # The frozen 30 s tick grid is untouched; the frames simply arrive past each tick.
                self.assertEqual([round(j["tick_ts"], 3) for j in jobs], [0.0, 30.0, 60.0])
                self.assertEqual([round(j["tick_slip_s"], 3) for j in jobs],
                                 [0.0, interval - 30.0, 2 * interval - 60.0])

    def test_generated_manifest_passes_the_strict_stream_contract(self):
        tmp = tmpdir()
        shutil.copyfile(FRAME, tmp / FRAME.name)
        frame = charpipe.image_info(tmp / FRAME.name)
        manifest = charpipe.build_stream_manifest(frame, "diagbase06_test", 1.0 / 900.0, 3, FRAME.name)
        problems, stats = verify_stream(manifest, tmp, mode="official", strict_declared_inputs=True)
        self.assertEqual(problems, [])
        self.assertEqual(stats["frames"], 3)
        self.assertEqual([f["t"] for f in manifest["frames"]], [0.0, 900.0, 1800.0])
        self.assertEqual({f["sha256"] for f in manifest["frames"]}, {frame["sha256"]})

    def test_declared_duration_is_one_interval_longer_than_the_observed_span(self):
        manifest, _, jobs = self.offer_once(900.0, 3)
        self.assertEqual(manifest["duration_s"], 2700.0)                 # last t + one period
        observed = jobs[-1]["enqueue_mono"] - jobs[0]["enqueue_mono"]
        self.assertEqual(round(observed, 3), 1800.0)                     # ReplaySource stops at the last frame
        plan = plan_for(tmpdir(), intervals="900")
        point = plan["points"][0]
        self.assertEqual(point["declared_duration_s"], 2700.0)
        self.assertEqual(point["expected_enqueue_span_s"], 1800.0)

    def test_the_summary_separates_declared_from_observed(self):
        tmp = tmpdir()
        summary, _ = summarize(tmp)
        cadence = summary["cadence"]
        self.assertEqual(cadence["observed_enqueue_span_s"], 800.0)      # 2 x 400 s
        self.assertEqual(cadence["declared_duration_s"], 1200.0)         # 3 x 400 s
        self.assertEqual(cadence["observed_enqueue_intervals_s"], [400.0, 400.0])
        self.assertIn("does not wait out that final period", cadence["declared_vs_observed_note"])
        self.assertIs(cadence["sampling_skip_is_zero"], True)


# ---- frozen config and the guard ---------------------------------------------------------------

class TestFrozenConfigAndGuards(unittest.TestCase):
    def test_the_frozen_b0_config_is_used_unchanged(self):
        interval_s, facts = charsvc.b0_config_facts(B0_CONFIG)
        self.assertEqual(interval_s, 30.0)
        self.assertEqual(facts["config_id"], "B0_teacher")
        self.assertTrue(facts["b0_valid"])
        self.assertEqual(facts["max_tokens"], 4096)
        self.assertEqual(facts["sha256"], charchild.sha256_file(B0_CONFIG))
        self.assertEqual(b0config.validate_b0(b0config.load_config(B0_CONFIG)), [])

    def test_the_command_is_the_trusted_cli_at_1x_with_no_mock_and_no_output_cap(self):
        plan = plan_for(tmpdir())
        for point in plan["points"]:
            cmd = point["command"]
            self.assertEqual(cmd[1:3], [str(REPO / "run.py"), "baseline"])
            self.assertEqual(cmd[cmd.index("--config") + 1], str(B0_CONFIG))
            self.assertEqual(cmd[cmd.index("--speed") + 1], "1.0")
            self.assertIn("--wall-limit", cmd)
            for forbidden in ("--mock-vlm", "--max-tokens", "--camera", "--consent-confirmed"):
                self.assertNotIn(forbidden, cmd)

    def test_platform_overrides_are_forwarded_only_when_given(self):
        interval_s, facts = charsvc.b0_config_facts(B0_CONFIG)
        frame = charpipe.image_info(FRAME)
        plan = charsvc.build_plan(frame, FRAME.name, FRAME.parent, tmpdir() / "s", [400.0], 3, facts,
                                  "python3", [("--platform", "pi"), ("--backend", None),
                                              ("--server-bin", "/opt/llama-server"),
                                              ("--model-dir", "/home/annotator_a/models"), ("--port", 8099)])
        cmd = plan["points"][0]["command"]
        self.assertEqual(cmd[cmd.index("--platform") + 1], "pi")
        self.assertEqual(cmd[cmd.index("--server-bin") + 1], "/opt/llama-server")
        self.assertEqual(cmd[cmd.index("--model-dir") + 1], "/home/annotator_a/models")
        self.assertEqual(cmd[cmd.index("--port") + 1], "8099")
        self.assertNotIn("--backend", cmd)

    def test_a_non_b0_config_id_is_refused_because_the_guard_would_not_run(self):
        tmp = tmpdir()
        text = B0_CONFIG.read_text().replace("config_id: B0_teacher", "config_id: DIAG_faster")
        forged = tmp / "diag.yaml"
        forged.write_text(text)
        self.assertEqual(b0config.validate_b0(b0config.load_config(forged)), [])   # guard is skipped!
        with self.assertRaises(charsvc.UsageError) as caught:
            charsvc.b0_config_facts(forged)
        self.assertIn("does not start with 'B0'", str(caught.exception))
        self.assertIn("no baseline guard at all", str(caught.exception))

    def test_a_relaxed_output_cap_is_refused(self):
        tmp = tmpdir()
        forged = tmp / "short.yaml"
        forged.write_text(B0_CONFIG.read_text().replace("max_tokens: 4096", "max_tokens: 16"))
        with self.assertRaises((charsvc.UsageError, charpipe.UsageError)) as caught:
            charsvc.b0_config_facts(forged)
        self.assertIn("4096", str(caught.exception))

    def test_intervals_below_the_frozen_sampling_interval_are_refused(self):
        self.assertEqual(charsvc.parse_intervals("400, 900", 30.0), [400.0, 900.0])
        for bad in ("20", "0", "-5", "abc", "", "400,400", "nan"):
            with self.subTest(bad=bad):
                with self.assertRaises(charsvc.UsageError):
                    charsvc.parse_intervals(bad, 30.0)
        with self.assertRaises(charsvc.UsageError) as caught:
            charsvc.parse_intervals("20", 30.0)
        self.assertIn("cadence claim", str(caught.exception))

    def test_cli_rejects_bad_arguments_without_running_anything(self):
        calls = []
        for argv in ([], ["--image", str(FRAME), "--offers", "0"],
                     ["--image", str(FRAME), "--offer-intervals", "10"],
                     ["--image", str(FRAME), "--jitter-tolerance-s", "-1"],
                     ["--image", str(REPO / "nope.jpg")],
                     ["--image", str(FRAME), "--config", str(REPO / "nope.yaml")]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as caught, quiet():
                    charsvc.main(argv, child_runner=lambda *a: calls.append(a))
                self.assertNotEqual(caught.exception.code, 0)
        self.assertEqual(calls, [])

    def test_dry_run_writes_nothing_and_runs_nothing(self):
        tmp = tmpdir()
        out = tmp / "plan_only"
        calls = []
        with quiet():
            code = charsvc.main(["--image", str(FRAME), "--out-dir", str(out)],
                                child_runner=lambda *a: calls.append(a))
        self.assertEqual(code, 0)
        self.assertFalse(out.exists())
        self.assertEqual(calls, [])

    def test_out_dir_is_never_overwritten(self):
        tmp = tmpdir()
        (tmp / "points.csv").write_text("old evidence")
        with self.assertRaises(charsvc.UsageError):
            charsvc.check_out_dir(tmp)
        self.assertEqual((tmp / "points.csv").read_text(), "old evidence")


# ---- verdicts ----------------------------------------------------------------------------------

class TestReviewProbeRegressions(unittest.TestCase):
    """The five false positives root reproduced against 03b97a4, each pinned here."""

    def test_probe1a_incomplete_child_cannot_earn_a_quiet_verdict(self):
        summary, verdict = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 0.1, 0.2),
                                     status="incomplete")
        self.assertNotEqual(verdict["verdict"], "no_backlog_observed")
        self.assertEqual(verdict["verdict"], "inconclusive")
        self.assertIs(verdict["no_backlog_conditions"]["child_run_completed"], False)
        self.assertIs(summary["cohort"]["cohort_complete"], False)
        self.assertIn("ended as 'incomplete'", " ".join(summary["cohort"]["censored_reasons"]))

    def test_probe1b_a_short_cohort_cannot_earn_a_quiet_verdict(self):
        """Planned 5 offers, only 3 arrived: offered_matches_planned was ignored before."""
        tmp = tmpdir()
        plan = plan_for(tmp, intervals="900", offers=5)
        point = plan["points"][0]
        results = tmp / "results"
        results.mkdir()
        run = write_service_child(results, "diag_short", point["marker"], offer_interval_s=900.0,
                                  offers=5, offered=3, waits=(0.0, 0.1, 0.2))
        summary = charsvc.summarize_point(run, point, plan, plan["cadence_tolerance_s"])
        verdict = charsvc.assess_point(summary, point, plan["jitter_tolerance_s"])
        self.assertIs(summary["cadence"]["offered_matches_planned"], False)
        self.assertNotEqual(verdict["verdict"], "no_backlog_observed")
        self.assertIs(verdict["no_backlog_conditions"]["full_planned_cohort_offered"], False)
        self.assertIn("only 3 of 5 planned offers", " ".join(summary["cohort"]["censored_reasons"]))

    def test_probe2_a_malformed_job_line_blocks_every_verdict(self):
        summary, verdict = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 0.1, 0.2),
                                     extra_lines=('{"job_id": "j00003", "start_mono"',))
        self.assertEqual(verdict["verdict"], "inconclusive")
        self.assertTrue(summary["loader_problems"])
        self.assertIs(summary["reconciliation"]["no_job_line_was_skipped"], False)
        self.assertIs(summary["reconciliation_ok"], False)
        joined = " ".join(verdict["reasons"])
        self.assertIn("did not load cleanly", joined)
        # The scalar evidence that did load is still reported, with its reason recorded.
        self.assertEqual(summary["service"]["n"], 3)
        self.assertIn("evidence_integrity", summary["unavailable_metrics_and_reasons"])

    def test_probe2b_counters_are_recomputed_not_taken_on_trust(self):
        summary, verdict = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 0.1, 0.2),
                                     pending=2)
        # accounting_ok is True in the fixture, but accepted != processed + failed + pending.
        self.assertIs(summary["accounting_ok"], True)
        self.assertIs(summary["reconciliation"]["accepted_equals_processed_failed_pending"], False)
        self.assertIs(summary["reconciliation_ok"], False)
        self.assertEqual(verdict["verdict"], "inconclusive")
        self.assertIn("do not reconcile", " ".join(verdict["reasons"]))

    def test_probe3_arrival_gaps_are_validated_against_the_declared_interval(self):
        """A suspended source produced gaps that were only displayed, never checked."""
        summary, verdict = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 0.1, 0.2),
                                     gap_overrides=(900.0, 1500.0))
        cadence = summary["cadence"]
        self.assertEqual(cadence["observed_enqueue_intervals_s"], [900.0, 1500.0])
        self.assertEqual(cadence["observed_gap_deviations_s"], [0.0, 600.0])
        self.assertEqual(cadence["max_abs_gap_deviation_s"], 600.0)
        self.assertIs(cadence["observed_gaps_match_declared_interval"], False)
        self.assertEqual(verdict["verdict"], "inconclusive")
        joined = " ".join(verdict["reasons"])
        self.assertIn("do not match the declared 900 s interval", joined)
        self.assertIn("no rate claim is made", joined)

    def test_probe3b_matching_gaps_pass_the_cadence_check(self):
        summary, verdict = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 0.1, 0.2),
                                     gap_overrides=(900.2, 899.9))
        self.assertIs(summary["cadence"]["observed_gaps_match_declared_interval"], True)
        self.assertEqual(verdict["verdict"], "no_backlog_observed")

    def test_probe4_a_truncated_answer_is_not_a_complete_answer(self):
        summary, verdict = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 0.1, 0.2),
                                     finish_reasons=("stop", "stop", "length"))
        counts = summary["counts"]
        self.assertEqual(counts["complete_answer_observations"], 2)
        self.assertEqual(counts["truncated_observations"], 1)
        self.assertEqual(counts["ran_observations"], 3)
        self.assertEqual(counts["finish_reason_counts"], {"length": 1, "stop": 2})
        self.assertEqual(summary["service"]["n"], 2)                 # the truncation is not service
        self.assertEqual(summary["elapsed_to_truncation"]["n"], 1)   # kept under its own label
        self.assertEqual(summary["elapsed_to_truncation"]["p50"], 700.0)
        self.assertEqual(counts["configured_max_tokens"], REAL_MAX_TOKENS)
        self.assertNotEqual(verdict["verdict"], "no_backlog_observed")
        self.assertIs(verdict["no_backlog_conditions"]["no_truncated_or_unknown_termination"], False)
        self.assertIn("budget, not a guarantee", counts["answer_completeness_note"])

    def test_probe4b_an_unknown_termination_is_not_a_complete_answer(self):
        summary, verdict = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 0.1, 0.2),
                                     finish_reasons=("stop", "stop", None))
        self.assertEqual(summary["counts"]["unknown_termination_jobs"], 1)
        self.assertEqual(summary["counts"]["complete_answer_observations"], 2)
        self.assertEqual(summary["counts"]["outcome_counts"].get("unknown_termination"), 1)
        self.assertNotEqual(verdict["verdict"], "no_backlog_observed")

    def test_probe4c_a_schema_violation_on_a_complete_answer_stays_raw_data(self):
        tmp = tmpdir()
        plan = plan_for(tmp, intervals="900")
        point = plan["points"][0]
        results = tmp / "results"
        results.mkdir()
        run = write_service_child(results, "diag_viol", point["marker"], offer_interval_s=900.0,
                                  waits=(0.0, 0.1, 0.2))
        lines = [json.loads(line) for line in (run / "jobs.jsonl").read_text().splitlines()]
        lines[1]["parse_status"] = "ok_schema_violation"
        lines[1]["schema_violations"] = ["lower_colour: 'black, white'"]
        (run / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in lines))
        summary = charsvc.summarize_point(run, point, plan, plan["cadence_tolerance_s"])
        verdict = charsvc.assess_point(summary, point, plan["jitter_tolerance_s"])
        self.assertEqual(summary["counts"]["complete_answer_observations"], 3)  # still a full answer
        self.assertEqual(summary["counts"]["schema_violation_answers"], 1)
        self.assertEqual(verdict["verdict"], "no_backlog_observed")
        self.assertIn("never repaired", summary["counts"]["answer_completeness_note"])

    def test_probe5_a_crossing_matrix_is_inconsistent_not_bracketed(self):
        """Quiet at 400 s but growing at 900 s cannot bracket anything."""
        matrix = charsvc.assess_matrix([
            {"point_id": "offer_400s", "offer_interval_s": 400, "verdict": "no_backlog_observed"},
            {"point_id": "offer_900s", "offer_interval_s": 900, "verdict": "backlog_growing"}], 6, True)
        self.assertEqual(matrix["transition"], "inconsistent")
        self.assertIsNone(matrix["fastest_offer_interval_with_no_backlog_observed_s"])
        self.assertIsNone(matrix["slowest_offer_interval_with_backlog_growing_s"])
        self.assertIs(matrix["full_matrix_completion"], False)
        statement = matrix["statement"]
        self.assertIn("contradict each other", statement)
        self.assertIn("no boundary is claimed", statement)
        self.assertIn("Re-run offer_400s, offer_900s", statement)

    def test_probe6_the_protocol_proof_is_assessed_not_just_recorded(self):
        for field, value, expected_check in (
                ("config_sha", "0" * 64, "config_sha256_matches_plan"),
                ("config_id", "DIAG_fast", "config_id_is_b0"),
                ("speed", 4.0, "replay_speed_is_1x"),
                ("speed_label", "non_1x (4x)", "replay_speed_is_1x"),
                ("max_tokens", 16, "max_tokens_is_the_b0_budget"),
                ("sampling_verified", False, "sampling_verified_by_child"),
                ("cache_observed_verified", False, "cache_off_observed_per_request"),
                ("artifact_shas", ("deadbeef",), "model_artifacts_match_the_config"),
                ("runtime_commit", "0123456789", "runtime_commit_matches_the_config"),
                ("preflight_ok", None, "input_preflight_passed")):
            with self.subTest(broken=field):
                summary, verdict = summarize(tmpdir(), offer_interval_s=900.0,
                                             waits=(0.0, 0.1, 0.2), **{field: value})
                checks = summary["guards"]["protocol_checks"]
                self.assertIs(checks[expected_check], False, checks)
                self.assertIs(summary["guards"]["protocol_ok"], False)
                self.assertEqual(verdict["verdict"], "inconclusive")
                self.assertIn("protocol proof did not pass", " ".join(verdict["reasons"]))
                self.assertIn(expected_check, " ".join(verdict["reasons"]))
                # The raw numbers survive the refusal.
                self.assertEqual(summary["service"]["n"], 3)
                self.assertEqual(summary["service"]["mean_s"], 600.0)

    def test_probe6d_cache_proof_is_the_observed_per_request_scope_not_the_six_check_one(self):
        """An unmodified B0 run has no repeat control, so the six-check proof must not be demanded."""
        summary, verdict = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 0.1, 0.2))
        guards = summary["guards"]
        self.assertIs(guards["cache_off_observed_requests_verified"], True)
        self.assertIs(guards["cache_off_full_six_check_proof"], False)   # absent by design in B0
        self.assertIs(guards["cache_repeat_check_run"], False)
        self.assertIs(guards["protocol_ok"], True)                      # and it still passes
        self.assertEqual(verdict["verdict"], "no_backlog_observed")
        self.assertIn("baseline_cache_observed_requests_verified is true",
                      guards["cache_off_observed_basis"])
        self.assertIn("unmodified B0 run does not send", guards["cache_scope_note"])

    def test_probe6e_the_legacy_five_checks_are_accepted_with_a_note(self):
        tmp = tmpdir()
        plan = plan_for(tmp, intervals="900")
        point = plan["points"][0]
        results = tmp / "results"
        results.mkdir()
        run = write_service_child(results, "diag_legacy", point["marker"], offer_interval_s=900.0,
                                  waits=(0.0, 0.1, 0.2))
        manifest = json.loads((run / "run_manifest.json").read_text())
        del manifest["baseline_cache_observed_requests_verified"]       # an older child
        (run / "run_manifest.json").write_text(json.dumps(manifest))
        summary = charsvc.summarize_point(run, point, plan, plan["cadence_tolerance_s"])
        self.assertIs(summary["guards"]["cache_off_observed_requests_verified"], True)
        self.assertIn("legacy fallback", summary["guards"]["cache_off_observed_basis"])
        self.assertEqual(charsvc.assess_point(summary, point, 1.0)["verdict"], "no_backlog_observed")

    def test_probe6f_a_missing_or_partial_cache_proof_is_never_true(self):
        for name, kwargs in (
                ("no flag and no checks", {"cache_observed_verified": None, "cache_checks": {}}),
                ("no flag, one check not true",
                 {"cache_observed_verified": None,
                  "cache_checks": dict.fromkeys(charsvc.OBSERVED_CACHE_CHECKS, True)
                  | {"cache_n_zero_all": None}}),
                ("flag explicitly false", {"cache_observed_verified": False}),
                ("only the repeat control is true",
                 {"cache_observed_verified": None,
                  "cache_checks": {charsvc.REPEAT_CACHE_CHECK: True}}),
        ):
            with self.subTest(case=name):
                summary, verdict = summarize(tmpdir(), offer_interval_s=900.0,
                                             waits=(0.0, 0.1, 0.2), **kwargs)
                self.assertIs(summary["guards"]["cache_off_observed_requests_verified"], False)
                self.assertIs(summary["guards"]["protocol_checks"]["cache_off_observed_per_request"],
                              False)
                self.assertEqual(verdict["verdict"], "inconclusive")
                self.assertIn("cache_off_observed_per_request", " ".join(verdict["reasons"]))
                basis = summary["guards"]["cache_off_observed_basis"]
                self.assertTrue("never treated as true" in basis or "is false" in basis, basis)

    def test_probe6b_a_clean_protocol_passes_every_check(self):
        summary, verdict = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 0.1, 0.2))
        self.assertIs(summary["guards"]["protocol_ok"], True)
        self.assertTrue(all(summary["guards"]["protocol_checks"].values()))
        self.assertIs(summary["guards"]["pi_device_evidence"], True)
        self.assertEqual(verdict["verdict"], "no_backlog_observed")
        self.assertIs(verdict["preconditions_met"], True)

    def test_probe6c_a_host_diagnostic_with_the_same_pinned_chain_is_valid(self):
        summary, verdict = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 0.1, 0.2),
                                     scope="host_quality_only")
        self.assertIs(summary["guards"]["protocol_ok"], True)
        self.assertIs(summary["guards"]["pi_device_evidence"], False)
        self.assertEqual(verdict["verdict"], "no_backlog_observed")
        self.assertIn("never official Pi evidence", summary["guards"]["provenance_note"])


class TestVerdicts(unittest.TestCase):
    def test_growing_queue_waits_are_backlog_growth(self):
        summary, verdict = summarize(tmpdir(), waits=(0.0, 170.0, 340.0))
        self.assertEqual(verdict["verdict"], "backlog_growing")
        self.assertTrue(all(verdict["backlog_conditions"].values()))
        self.assertEqual(summary["queue_wait_increments_s"], [170.0, 170.0])
        self.assertGreater(verdict["load"]["rho_from_mean"], 1.0)
        self.assertIn("rose on 3 consecutive jobs that reached the server",
                      " ".join(verdict["reasons"]))

    def test_pending_alone_is_not_backlog_growth(self):
        """A healthy in-flight last job leaves pending > 0 and proves nothing about growth."""
        summary, verdict = summarize(tmpdir(), waits=(0.0, 0.0), pending=1, offers=3)
        self.assertNotEqual(verdict["verdict"], "backlog_growing")
        self.assertEqual(verdict["verdict"], "inconclusive")
        self.assertEqual(verdict["pending_total"], 1)
        joined = " ".join(verdict["reasons"])
        self.assertIn("pending alone is not", joined)
        self.assertIn("complete_answers_at_least_3", joined)
        self.assertIn("is not by itself", summary["counts"]["pending_note"])
        self.assertEqual(summary["counts"]["pending_never_started"], 1)

    def test_quiet_queue_with_every_rule_met_is_no_backlog_observed(self):
        summary, verdict = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 0.1, 0.2))
        self.assertEqual(verdict["verdict"], "no_backlog_observed")
        self.assertTrue(all(verdict["no_backlog_conditions"].values()))
        self.assertLess(verdict["load"]["rho_from_p95"], 1.0)
        self.assertEqual(summary["service"]["p95_s"], 700.0)

    def test_waits_below_one_service_time_are_not_no_backlog(self):
        """Correction: 'every wait < one service time' does NOT mean no backlog."""
        summary, verdict = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 50.0, 60.0))
        self.assertTrue(all(w < min(SERVICES) for w in summary["queue_waits_in_offer_order_s"]))
        self.assertNotEqual(verdict["verdict"], "no_backlog_observed")
        self.assertIs(verdict["no_backlog_conditions"]["every_wait_within_jitter_tolerance"], False)
        # Rising waits are accumulation, and the claim is limited to what was measured.
        self.assertEqual(verdict["verdict"], "backlog_growing")
        self.assertIn("not an unbounded-growth proof", " ".join(verdict["reasons"]))

    def test_too_few_completed_jobs_is_inconclusive_either_way(self):
        _, verdict = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 50.0))
        self.assertEqual(verdict["verdict"], "inconclusive")
        self.assertEqual(verdict["complete_answer_observations"], 2)
        joined = " ".join(verdict["reasons"])
        self.assertIn("backlog rule not met: ran_observations_at_least_3", joined)
        self.assertIn("no-backlog rule not met: complete_answers_at_least_3", joined)

    def test_service_p95_at_or_above_the_interval_blocks_no_backlog(self):
        _, verdict = summarize(tmpdir(), offer_interval_s=400.0, waits=(0.0, 0.1, 0.2))
        self.assertEqual(verdict["verdict"], "inconclusive")
        self.assertIs(verdict["no_backlog_conditions"]["service_p95_below_offer_interval"], False)

    def test_a_hard_killed_or_failed_point_is_inconclusive(self):
        _, killed = summarize(tmpdir(), status="running", waits=(0.0, 0.1, 0.2))
        self.assertEqual(killed["verdict"], "inconclusive")
        self.assertIn("stopped before finalizing", " ".join(killed["reasons"]))
        _, failed = summarize(tmpdir(), offer_interval_s=900.0, waits=(0.0, 0.1, 0.2), failed=1)
        self.assertEqual(failed["verdict"], "inconclusive")
        self.assertEqual(failed["failed_jobs"], 1)
        self.assertEqual(failed["complete_answer_observations"], 2)

    def test_growth_still_counts_when_a_later_job_failed(self):
        _, verdict = summarize(tmpdir(), waits=(0.0, 170.0, 340.0, 510.0), failed=1)
        self.assertEqual(verdict["verdict"], "backlog_growing")
        self.assertEqual(verdict["failed_jobs"], 1)
        self.assertEqual(verdict["complete_answer_observations"], 3)

    def test_a_mock_child_is_never_evidence(self):
        summary, verdict = summarize(tmpdir(), real_launch=False, scope="diagnostic_mock_vlm",
                                     waits=(0.0, 0.1, 0.2), offer_interval_s=900.0)
        self.assertIs(summary["guards"]["real_model_run"], False)
        self.assertEqual(verdict["verdict"], "inconclusive")
        self.assertIn("did not run a real model", " ".join(verdict["reasons"]))
        self.assertIn("not service times", summary["unavailable_metrics_and_reasons"]["service_times"])

    def test_a_skipped_frame_invalidates_the_cadence_for_that_point(self):
        _, verdict = summarize(tmpdir(), sampling_skip=2, waits=(0.0, 170.0, 340.0))
        self.assertEqual(verdict["verdict"], "inconclusive")
        self.assertIn("did not equal the offer interval", " ".join(verdict["reasons"]))

    def test_capacity_uses_the_mean_and_reports_the_spread_separately(self):
        summary, _ = summarize(tmpdir(), waits=(0.0, 0.0, 0.0))
        service = summary["service"]
        self.assertEqual(service["n"], 3)
        self.assertEqual(service["mean_s"], 600.0)
        self.assertEqual(service["p50_s"], 600.0)
        self.assertEqual(service["p95_s"], 700.0)
        self.assertEqual((service["min_s"], service["max_s"]), (500.0, 700.0))
        self.assertEqual(service["service_rate_jobs_per_hour_from_mean"], 6.0)   # 3600 / 600
        self.assertIn("1/median is not a stable rate", service["basis_note"])

    def test_no_quality_value_is_produced(self):
        summary, _ = summarize(tmpdir())
        reasons = summary["unavailable_metrics_and_reasons"]
        for field in ("attribute_accuracy", "hallucination_rate", "entry_recall",
                      "duplicate_records", "false_records"):
            self.assertIn("BASE-08", reasons[field])
        self.assertIn("ok", summary["counts"]["parse_status_counts"])

    def test_stage_times_come_from_the_child_timings(self):
        summary, _ = summarize(tmpdir())
        self.assertEqual(summary["stages"]["encoder_s"]["p50"], 18.0)
        self.assertEqual(summary["stages"]["image_prefill_s"]["p50"], 320.0)
        self.assertEqual(summary["stages"]["text_prefill_s"]["p50"], 108.0)   # 446 - 18 - 320
        self.assertEqual(summary["stages"]["decode_s"]["p50"], 54.0)
        self.assertEqual(summary["image_tokens_seen"], [475])


class TestQueueSeries(unittest.TestCase):
    def test_the_series_is_event_driven_and_the_heartbeat_is_only_reported(self):
        tmp = tmpdir()
        summary, _ = summarize(tmp)
        facts = summary["queue_trace"]
        self.assertEqual(facts["event_kinds"], ["end", "enqueue", "finish", "start"])
        self.assertEqual(facts["event_rows_used"], 10)              # 3 jobs x 3 events + end
        self.assertEqual(facts["periodic_sample_rows"], 2)
        self.assertEqual(facts["periodic_sample_gap_p50_s"], 400.0)  # sparse, not 1 Hz
        self.assertIn("nothing is interpolated", facts["sampling_note"])
        series = summary["queue_series_rows"]
        self.assertEqual(series[0]["t_rel_s"], 0.0)
        self.assertTrue(all("sample" != row["event"] for row in series))
        self.assertEqual(facts["max_queue_len"], 3)

    def test_a_missing_trace_is_reported_not_crashed_on(self):
        tmp = tmpdir()
        series, facts = charsvc.queue_series(tmp)
        self.assertEqual(series, [])
        self.assertIn("does not exist", facts["problem"])


class TestMatrix(unittest.TestCase):
    @staticmethod
    def verdict(interval, kind):
        return {"point_id": f"offer_{interval:g}s", "offer_interval_s": interval, "verdict": kind}

    def test_two_sided_result_is_a_bracket_not_a_maximum(self):
        matrix = charsvc.assess_matrix([self.verdict(400, "backlog_growing"),
                                        self.verdict(900, "no_backlog_observed")], 6, True)
        self.assertEqual(matrix["transition"], "bracketed")
        self.assertEqual(matrix["fastest_offer_interval_with_no_backlog_observed_s"], 900)
        self.assertEqual(matrix["slowest_offer_interval_with_backlog_growing_s"], 400)
        self.assertIn("lies between them and was not measured directly", matrix["statement"])
        joined = " ".join(matrix["claim_limits"])
        self.assertIn("not a maximum stable offer rate", joined)
        self.assertIn("cannot establish long-run stability", joined)

    def test_one_sided_and_unknown_results_say_so(self):
        quiet_only = charsvc.assess_matrix([self.verdict(900, "no_backlog_observed")], 3, True)
        self.assertEqual(quiet_only["transition"], "lower_bound_only")
        self.assertIn("not bracketed", quiet_only["statement"])
        busy_only = charsvc.assess_matrix([self.verdict(400, "backlog_growing")], 3, True)
        self.assertEqual(busy_only["transition"], "upper_bound_only")
        nothing = charsvc.assess_matrix([self.verdict(400, "inconclusive")], 0, False)
        self.assertEqual(nothing["transition"], "unknown")
        self.assertEqual(nothing["inconclusive_points"], ["offer_400s"])
        self.assertIn("unknown", nothing["statement"])


# ---- session execution against fake child evidence ---------------------------------------------

class TestSession(unittest.TestCase):
    def setUp(self):
        self.tmp = tmpdir()
        self.results = self.tmp / "results"
        self.results.mkdir()
        self.real_results = charsvc.RESULTS
        charsvc.RESULTS = self.results
        self.addCleanup(setattr, charsvc, "RESULTS", self.real_results)
        _cool = mock.patch.object(charsvc, "preflight_board_cool_enough",
                                  return_value={"ok": True, "temp_c": 40.0, "throttled_hex": "0x0"})
        _cool.start()
        self.addCleanup(_cool.stop)

    def runner_factory(self, fail_point=None, cancel_point=None, **child):
        seen = []

        def runner(command, env, log_path, timeout_s, log=print, thermal_guard=None):
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("fake child output\n")
            note = command[command.index("--note") + 1]
            point_id = note.split("point=")[-1]
            interval = float(point_id.split("_")[1].rstrip("s"))
            stream = Path(command[command.index("--stream") + 1])
            seen.append({"point_id": point_id, "env": env, "timeout_s": timeout_s,
                         "manifest": json.loads(stream.read_text()), "command": command})
            if point_id == cancel_point:
                return child_result(returncode=1, status="interrupted",
                                    detail="interrupted by the user",
                                    escalation=["SIGINT to the child's own process group 7"])
            if point_id == fail_point:
                return child_result(returncode=1)
            waits = (0.0, 170.0, 340.0) if interval < 600 else (0.0, 0.1, 0.2)
            write_service_child(self.results, f"diag_{point_id}", note, offer_interval_s=interval,
                                waits=waits, **child)
            return child_result()
        return runner, seen

    def test_a_full_session_brackets_the_transition_and_writes_scalar_evidence(self):
        out = self.tmp / "session"
        runner, seen = self.runner_factory()
        with quiet():
            code = charsvc.main(["--image", str(FRAME), "--out-dir", str(out), "--run"],
                                child_runner=runner)
        self.assertEqual(code, 0)
        self.assertEqual([s["point_id"] for s in seen], ["offer_400s", "offer_900s"])
        self.assertEqual(seen[0]["env"]["EDGELOG_DATA_ROOT"], str(FRAME.parent))
        self.assertEqual([f["t"] for f in seen[1]["manifest"]["frames"]], [0.0, 900.0, 1800.0])
        self.assertTrue(seen[1]["manifest"]["purpose"].upper().startswith("DIAGNOSTIC"))
        self.assertIn("BASE-06", seen[1]["manifest"]["purpose"])

        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["matrix"]["transition"], "bracketed")
        self.assertEqual([p["assessment"]["verdict"] for p in result["points"]],
                         ["backlog_growing", "no_backlog_observed"])
        points = list(csv.DictReader(io.StringIO((out / "points.csv").read_text())))
        self.assertEqual([r["verdict"] for r in points], ["backlog_growing", "no_backlog_observed"])
        self.assertEqual(points[0]["service_mean_s"], "600.0")
        self.assertEqual(points[0]["observed_enqueue_span_s"], "800.0")
        self.assertEqual(points[0]["declared_duration_s"], "1200.0")
        jobs = list(csv.DictReader(io.StringIO((out / "jobs.csv").read_text())))
        self.assertEqual(len(jobs), 6)
        self.assertEqual(jobs[1]["queue_wait_s"], "170.0")
        self.assertTrue((out / "queue_series_offer_400s.csv").exists())
        self.assertTrue((out / "queue_series_offer_900s.csv").exists())
        report = (out / "report.md").read_text()
        self.assertIn("no backlog observed at one job per 900 s", report)
        self.assertIn("backlog growing at one job per 400 s", report)
        self.assertIn("not a maximum stable offer rate", report)
        self.assertIn("pending > 0", report)
        self.assertNotIn("Gate B signoff", report)

    def test_every_point_is_checkpointed_before_the_next_one_starts(self):
        out = self.tmp / "session_ckpt"
        seen = []

        def runner(command, env, log_path, timeout_s, log=print, thermal_guard=None):
            if (out / "points.csv").exists():
                rows = list(csv.DictReader(io.StringIO((out / "points.csv").read_text())))
                seen.append([r["status"] for r in rows])
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("fake child output\n")
            note = command[command.index("--note") + 1]
            write_service_child(self.results, f"diag_{len(seen)}", note, waits=(0.0, 0.1, 0.2),
                                offer_interval_s=900.0)
            return child_result()

        with quiet():
            charsvc.main(["--image", str(FRAME), "--out-dir", str(out), "--run"], child_runner=runner)
        self.assertEqual(seen, [["not_run", "not_run"], ["ok", "not_run"]])

    def test_a_canceled_session_keeps_the_point_already_measured(self):
        out = self.tmp / "session_cancel"
        runner, seen = self.runner_factory(cancel_point="offer_900s")
        with quiet():
            code = charsvc.main(["--image", str(FRAME), "--offer-intervals", "400,900,1600",
                                 "--out-dir", str(out), "--run"], child_runner=runner)
        self.assertEqual(code, 1)
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["status"], "canceled_by_user")
        self.assertEqual([p["status"] for p in result["points"]], ["ok", "canceled", "not_run"])
        self.assertEqual(result["points"][0]["assessment"]["verdict"], "backlog_growing")
        self.assertEqual(result["points_with_evidence"], 1)
        rows = list(csv.DictReader(io.StringIO((out / "points.csv").read_text())))
        self.assertEqual(rows[0]["service_mean_s"], "600.0")        # the measured point survived
        for column in ("service_mean_s", "verdict", "child_run_id"):
            self.assertEqual(rows[2][column], "", column)           # not run: empty, never 0

    def test_a_child_that_never_creates_a_folder_stops_the_session(self):
        out = self.tmp / "session_nochild"
        runner, _ = self.runner_factory(fail_point="offer_400s")
        with quiet():
            code = charsvc.main(["--image", str(FRAME), "--out-dir", str(out), "--run"],
                                child_runner=runner)
        self.assertEqual(code, 1)
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["status"], "stopped_on_failure")
        self.assertIn("no results folder", result["points"][0]["failure"])
        self.assertIsNone(result["points"][0]["assessment"])
        self.assertEqual(result["matrix"]["transition"], "unknown")

    def test_a_parent_interrupt_between_points_is_terminal_and_preserved(self):
        out = self.tmp / "session_parent_cancel"

        def runner(command, env, log_path, timeout_s, log=print, thermal_guard=None):
            raise KeyboardInterrupt

        with quiet():
            code = charsvc.main(["--image", str(FRAME), "--out-dir", str(out), "--run"],
                                child_runner=runner)
        self.assertEqual(code, 1)
        result = json.loads((out / "results.json").read_text())
        self.assertEqual(result["status"], "canceled_by_user")
        self.assertEqual(result["parent_error"]["error"], "KeyboardInterrupt")
        self.assertTrue((out / "parent_error.json").exists())
        self.assertTrue((out / "report.md").exists())


# ---- one short driver smoke against the real CLI (mock VLM, never a result) ---------------------

class TestRealCliDriverSmoke(unittest.TestCase):
    """Proves our generated manifest and flags pass the trusted `run.py baseline` preflight.

    It drives the real CLI with `--mock-vlm` for about a second. The wrapper itself has no mock path:
    the mock flag is appended here, in the test, and the wrapper's own assessment must refuse the
    resulting child as evidence.
    """

    def test_the_trusted_cli_accepts_our_manifest_and_the_mock_child_is_not_evidence(self):
        tmp = tmpdir()
        frame_dir = tmp / "frames"
        frame_dir.mkdir()
        shutil.copyfile(FRAME, frame_dir / FRAME.name)
        frame = charpipe.image_info(frame_dir / FRAME.name)
        interval_s, facts = charsvc.b0_config_facts(B0_CONFIG)
        out = tmp / "session"
        plan = charsvc.build_plan(frame, FRAME.name, frame_dir, out, [400.0], 1, facts,
                                  sys.executable, [])
        point = plan["points"][0]
        out.mkdir(parents=True)
        manifest = charpipe.build_stream_manifest(frame, point["stream_id"], point["fps"],
                                                  point["offers"], plan["frame_path"])
        manifest["purpose"] = "DIAGNOSTIC BASE-06 driver smoke (mock VLM): not a measurement"
        Path(point["manifest_path"]).write_text(json.dumps(manifest))

        before = sorted(charchild.inventory(charsvc.RESULTS))
        command = point["command"] + ["--mock-vlm", "0"]
        env = dict(os.environ)
        env.update(point["env"])
        child = charchild.run_child(command, out / "child.log", timeout_s=120, cwd=REPO, env=env,
                                    log=lambda *a: None)
        run_dir, problem = charchild.discover_child(charsvc.RESULTS, before, point["marker"])
        if run_dir is not None and run_dir.name.startswith("diag_"):
            self.addCleanup(shutil.rmtree, run_dir, ignore_errors=True)
        self.assertIsNone(problem, (out / "child.log").read_text())
        self.assertEqual(child["status"], "completed")
        self.assertEqual(child["returncode"], 0, (out / "child.log").read_text())

        summary = charsvc.summarize_point(run_dir, point, plan)
        self.assertEqual(summary["child_status"], "completed")
        self.assertEqual(summary["counts"]["offered"], 1)
        self.assertEqual(summary["counts"]["sampling_skip"], 0)
        self.assertIs(summary["cadence"]["sampling_skip_is_zero"], True)
        self.assertTrue(summary["queue_trace"]["event_rows_used"] >= 3)
        self.assertEqual(summary["guards"]["replay_speed"], 1.0)
        self.assertEqual(summary["guards"]["replay_speed_label"], "1x")
        self.assertEqual(summary["guards"]["config_id"], "B0_teacher")

        verdict = charsvc.assess_point(summary, point, plan["jitter_tolerance_s"])
        self.assertIs(summary["guards"]["real_model_run"], False)   # mock: refused as evidence
        self.assertEqual(verdict["verdict"], "inconclusive")
        self.assertIn("did not run a real model", " ".join(verdict["reasons"]))


if __name__ == "__main__":
    unittest.main()
