"""Run-level performance metrics from a results folder (spec section 8).

summarize(run_dir) reads run_manifest.json, jobs.jsonl, records.jsonl, telemetry.csv and writes:
  metrics_summary.csv   one row in the exact templates/metrics_summary.header.csv format
  metrics_detail.json   distributions, windows, denominators and the reason for every empty column

Unmeasured values stay empty, never 0. Quality metrics (recall, duplicates, false records, attribute
accuracy, hallucination, entry-to-post delay) need ground-truth annotations and come from the evaluator
(`src/evaluation/`, CLI `python -m evaluation score`). They are merged additively: a quality report is used
only when it is present for this run, and a metric the evaluator reports as null stays an empty cell with
the evaluator's reason. Nothing here computes or invents a quality score.
"""
import csv
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HEADER = (REPO / "templates" / "metrics_summary.header.csv").read_text().strip().split(",")


def number(value):
    """The value when it is a finite real number, else None. Booleans are not measurements."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def usable(values):
    """(finite measurements, count of unusable samples) from one distribution's raw samples.

    A sample the server reported as a string, NaN or infinity is not a measurement: it is dropped and
    counted, so the column can say why it is empty instead of publishing a bad value or inventing a 0.
    """
    kept = [number(v) for v in values]
    return [v for v in kept if v is not None], sum(1 for raw, v in zip(values, kept)
                                                   if raw is not None and v is None)


def nested_mapping(job, key, problems):
    """A job's nested metadata object; a malformed one is recorded and treated as no measurements."""
    raw = job.get(key)
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    problems.append({"job_id": job.get("job_id"), "field": key,
                     "reason": f"{key} is a {type(raw).__name__}, not an object, so this job reported no "
                               "usable measurements (the raw response is kept in responses/)"})
    return {}


def pct(values, q):
    """Nearest-rank percentile: sorted value at 1-based rank ceil(q·n/100); None when empty.

    The previous formula `int(round(q/100*n + 0.5)) - 1` used Python's round-half-to-even and returned
    the next value whenever q·n/100 was an odd integer (p50 of [1.0, 5.0] was 5.0). Same true
    nearest-rank rule as `evaluation.scoring.distribution` (EVAL-01 follow-up).
    """
    values = sorted(v for v in values if number(v) is not None)
    if not values:
        return None
    k = max(0, min(len(values) - 1, math.ceil(q * len(values) / 100) - 1))
    return values[k]


def blank(value):
    """Empty cell only when the value is missing (a measured 0 stays 0)."""
    return "" if value is None else value


def union_length(intervals, lo, hi):
    """Total length of the union of [a, b] intervals clipped to [lo, hi]."""
    clipped = sorted((max(a, lo), min(b, hi)) for a, b in intervals if b > lo and a < hi)
    total, cur_a, cur_b = 0.0, None, None
    for a, b in clipped:
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                total += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        total += cur_b - cur_a
    return total


def energy_j(samples, lo, hi):
    """Trapezoid integral of PMIC rail power (W) over [lo, hi] (monotonic seconds)."""
    pts = [(t, p) for t, p in samples if lo <= t <= hi]
    return sum((t2 - t1) * (p1 + p2) / 2 for (t1, p1), (t2, p2) in zip(pts, pts[1:])), pts


def energy_window_audit(samples, lo, hi):
    """Energy over [lo, hi] with duration, sample count and power variability (EVAL-05).

    Returns None when the window is missing or has fewer than two samples inside it (trapezoid needs
    at least one interval). Sparse sampling on a short window can under-integrate; the sample count
    and duration make that visible instead of inventing a number.
    """
    if lo is None or hi is None or hi <= lo:
        return None
    energy, pts = energy_j(samples, lo, hi)
    if len(pts) < 2:
        return None
    duration_s = pts[-1][0] - pts[0][0]
    if duration_s <= 0:
        return None
    powers = [p for _, p in pts]
    mean_p = sum(powers) / len(powers)
    variance = sum((p - mean_p) ** 2 for p in powers) / len(powers)
    return {
        "energy_j": round(energy, 1),
        "avg_power_w": round(energy / duration_s, 3),
        "samples": len(pts),
        "duration_s": round(duration_s, 3),
        "power_mean_w": round(mean_p, 3),
        "power_stdev_w": round(math.sqrt(variance), 3),
        "power_min_w": round(min(powers), 3),
        "power_max_w": round(max(powers), 3),
        "window_lo_mono": lo,
        "window_hi_mono": hi,
    }


# Stage catalogue for EVAL-04: every timing field names its origin so a reader can tell a direct
# measurement from a subtraction. Summary CSV columns are unchanged; this lives in metrics_detail.
STAGE_CATALOG = {
    "capture_to_enqueue_ms": {
        "origin": "direct", "unit": "ms",
        "definition": "enqueue_mono − capture_mono (handoff from source into the scheduler)",
    },
    "transport_ms": {
        "origin": "direct", "unit": "ms",
        "definition": "time to read frame bytes into the worker (job.transport_s)",
    },
    "preprocess_ms": {
        "origin": "direct", "unit": "ms",
        "definition": "base64 + request build (job.preprocess_s)",
    },
    "queue_wait_ms": {
        "origin": "direct", "unit": "ms",
        "definition": "start_mono − enqueue_mono",
    },
    "encoder_ms": {
        "origin": "direct", "unit": "ms",
        "definition": "vision encoder + projector (timings.t_img_encode_ms, patch D9)",
    },
    "image_prefill_ms": {
        "origin": "direct", "unit": "ms",
        "definition": "LLM prefill over image tokens (timings.t_img_decode_ms, patch D9)",
    },
    "prefill_ms": {
        "origin": "direct", "unit": "ms",
        "definition": "server prompt_ms (encoder + all prefill)",
    },
    "text_prefill_ms": {
        "origin": "derived", "unit": "ms",
        "definition": "prompt_ms − t_img_encode_ms − t_img_decode_ms",
    },
    "decode_ms": {
        "origin": "direct", "unit": "ms",
        "definition": "server predicted_ms (thinking + answer tokens)",
    },
    "server_overhead_ms": {
        "origin": "derived", "unit": "ms",
        "definition": "(t_recv_mono − t_send_mono)·1000 − prompt_ms − predicted_ms",
    },
    "post_ms": {
        "origin": "derived", "unit": "ms",
        "definition": "post_mono − end_mono (records and job line written and fsync'd)",
    },
    "service_s": {
        "origin": "derived", "unit": "s",
        "definition": "end_mono − start_mono (one job on the worker)",
    },
    "capture_to_post_s": {
        "origin": "derived", "unit": "s",
        "definition": "post_mono − capture_mono",
    },
}

MEMORY_ACCOUNTING_NOTE = (
    "peak_memory_bytes in the summary CSV is the peak sum of watched-process RSS (typically "
    "llama-server / llama-mtmd-cli). RSS sums double-count pages shared between processes; they are "
    "not PSS. System pressure without double-counting is min_mem_available_kb (and peak_swap_used_kb) "
    "from the same telemetry.csv. The Python harness, ffmpeg/source and the telemetry collector are "
    "not in the default --watch list; include them explicitly for a whole-pipeline RSS sum, or rely "
    "on MemAvailable/swap for system-level accounting. PSS via smaps is not collected in this revision."
)

INSTRUMENTATION_NOTE = (
    "Stage timings are host monotonic deltas or server-reported timings; the telemetry sampler interval "
    "(default 1 s; often 0.5 s on Pi) is not subtracted from them. Non-model pipeline overhead is "
    "characterised by BASE-05 (mock VLM, no model loaded). Short energy windows with sparse PMIC "
    "samples can under-integrate — see energy.*.samples and duration_s."
)


def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


QUALITY_REPORT_NAME = "quality_report.json"
#: distribution -> the summary column that reports its p50, so an unusable sample set can explain itself
P50_COLUMNS = {"encoder_ms": "encoder_p50_ms", "prefill_ms": "prefill_p50_ms", "decode_ms": "decode_p50_ms",
               "transport_ms": "transport_p50_ms", "preprocess_ms": "preprocess_p50_ms",
               "queue_wait_ms": "queue_wait_p50_ms", "post_ms": "post_p50_ms"}
#: the distributions that come from the server's `timings` object, so a malformed one explains them
TIMINGS_DISTRIBUTIONS = frozenset({"encoder_ms", "image_prefill_ms", "prefill_ms", "text_prefill_ms",
                                   "decode_ms", "generated_tokens", "n_img_tokens"})
QUALITY_COLUMNS = ("entry_recall", "entry_hits", "entry_targets", "duplicate_records",
                   "duplicate_records_per_hour", "false_records", "false_records_per_hour",
                   "time_to_post_p50_ms", "time_to_post_p95_ms", "attribute_accuracy", "hallucination_rate")


def load_quality(run_dir, quality=None):
    """A quality report for this run, or None. Accepts a dict, a path, or the run folder's default file."""
    if isinstance(quality, dict):
        return quality
    path = Path(quality) if quality else Path(run_dir) / QUALITY_REPORT_NAME
    if not path.is_file():
        return None
    report = json.loads(path.read_text())
    report.setdefault("report_path", str(path))
    return report


def source_footage(manifest, source_stats, report):
    """Observed **source** footage for the summary row, with its basis (never the wall-clock window).

    The per-hour columns of the same row are per *footage* hour, so this denominator has to be footage
    too: at 2x replay, 300 s of wall clock is 600 s of footage, and dividing by the wall window doubles
    every rate. Order of evidence: the evaluator's exposure, then the source's own observed progress,
    then the declared duration of a run that really reached the end of its stream. A run that ended
    early and recorded no source progress reports nothing here, because its nominal duration is not
    something it observed.
    """
    exposure = (report or {}).get("exposure") or {}
    if exposure.get("source_coverage_seconds") is not None:
        return exposure["source_coverage_seconds"], {
            "basis": f"quality report exposure: {exposure.get('basis')}",
            "partial": exposure.get("partial"), "source": "quality_report"}
    window, speed = manifest.get("observation_window_seconds"), manifest.get("replay_speed")
    declared = source_stats.get("declared_duration_s")
    if declared is None and isinstance(window, (int, float)) and isinstance(speed, (int, float)) and speed:
        declared = round(window * speed, 3)       # the wall window covers duration/speed of footage
    last = source_stats.get("last_source_ts")
    status, stream_end = manifest.get("run_completion_status"), manifest.get("stream_end_reason")
    if declared is not None and status == "completed" and stream_end in (None, "stream_end"):
        return declared, {"basis": "declared source duration (the run completed and the source reached "
                                   "the end of the stream)", "partial": False, "source": "manifest"}
    if isinstance(last, (int, float)):
        return round(last, 3), {"basis": "last source timestamp the source actually presented "
                                         "(source_stats.last_source_ts)", "partial": True,
                                "source": "source_stats"}
    return None, {"basis": None, "partial": True, "source": None,
                  "reason": f"source coverage unknown: run_completion_status={status}, "
                            f"stream_end_reason={stream_end} and this run recorded no source progress; "
                            "the requested duration is not footage this run observed"}


def quality_block(report):
    """The evaluator fields this module may write, with the reason for every value it leaves empty."""
    fields = report.get("quality_summary_fields") or {}
    reasons = dict(report.get("quality_summary_reasons") or {})
    values = {}
    for col in QUALITY_COLUMNS:
        value = fields.get(col)
        if value is None:
            reasons.setdefault(col, "evaluator reported no value for this metric (see the quality report)")
        else:
            values[col] = value
    return values, reasons


def summarize(run_dir, quality=None):
    run = Path(run_dir)
    m = json.loads((run / "run_manifest.json").read_text())
    jobs = read_jsonl(run / "jobs.jsonl")
    records = read_jsonl(run / "records.jsonl")
    acct = m.get("job_frame_accounting") or {}
    src = m.get("source_stats") or {}
    win = m.get("windows_mono") or {}
    empty_reasons = {}

    def ms(seconds):
        seconds = number(seconds)
        return None if seconds is None else round(seconds * 1000, 1)

    def elapsed_ms(job, end, start):
        """Difference of two monotonic stamps, or None when either is not a finite number."""
        hi, lo = number(job.get(end)), number(job.get(start))
        return None if None in (hi, lo) else ms(hi - lo)

    def elapsed_s(job, end, start):
        hi, lo = number(job.get(end)), number(job.get(start))
        return None if None in (hi, lo) else hi - lo

    def staged_text_prefill(t):
        prompt, encode, image = (number(t.get(k)) for k in
                                 ("prompt_ms", "t_img_encode_ms", "t_img_decode_ms"))
        return None if None in (prompt, encode, image) else prompt - encode - image

    done = [j for j in jobs if j.get("parse_status") not in ("request_error", "watchdog_cancelled", "stopped_in_flight")]
    # Malformed server metadata is evidence of a bad answer, not a reason to crash the parent run: a
    # `timings`/`usage` value that is not an object contributes no measurements and is reported below.
    metadata_problems = []
    timings = [nested_mapping(j, "timings", metadata_problems) for j in done]
    for job in done:
        nested_mapping(job, "usage", metadata_problems)
    def server_overhead_ms(job, timing):
        send, recv = number(job.get("t_send_mono")), number(job.get("t_recv_mono"))
        prompt, predicted = number(timing.get("prompt_ms")), number(timing.get("predicted_ms"))
        if None in (send, recv, prompt, predicted):
            return None
        return round((recv - send) * 1000.0 - prompt - predicted, 1)

    stage = {
        "capture_to_enqueue_ms": [elapsed_ms(j, "enqueue_mono", "capture_mono") for j in jobs],
        "encoder_ms": [t.get("t_img_encode_ms") for t in timings],
        "image_prefill_ms": [t.get("t_img_decode_ms") for t in timings],
        "prefill_ms": [t.get("prompt_ms") for t in timings],
        "text_prefill_ms": [staged_text_prefill(t) for t in timings],
        "decode_ms": [t.get("predicted_ms") for t in timings],
        "generated_tokens": [t.get("predicted_n") for t in timings],
        "server_overhead_ms": [server_overhead_ms(j, t) for j, t in zip(done, timings)],
        "transport_ms": [ms(j.get("transport_s")) for j in jobs],
        "preprocess_ms": [ms(j.get("preprocess_s")) for j in jobs],
        "queue_wait_ms": [ms(j.get("queue_wait_s")) for j in jobs],
        "post_ms": [elapsed_ms(j, "post_mono", "end_mono") for j in jobs],
        "service_s": [elapsed_s(j, "end_mono", "start_mono") for j in done],
        "capture_to_post_s": [elapsed_s(j, "post_mono", "capture_mono") for j in done],
    }
    stage_samples = {name: usable(values) for name, values in stage.items()}
    image_tokens, image_tokens_unusable = usable([t.get("n_img_tokens") for t in timings])
    image_tokens = [v for v in image_tokens if v]

    # Windows: stream (source running) and full run (including the drain).
    t0, t_stream, t_end = win.get("t_run0_mono"), win.get("t_stream_end_mono"), win.get("t_end_mono")
    if t0 is None and jobs:  # runs recorded before windows_mono existed: first enqueue .. last post
        t0 = min(j["enqueue_mono"] for j in jobs if "enqueue_mono" in j)
        t_end = max((j["post_mono"] for j in jobs if "post_mono" in j), default=None)
        empty_reasons["vlm_duty_cycle"] = "stream window not recorded (older run); full-run value in detail"
    busy = [(j["t_send_mono"], j["t_recv_mono"]) for j in jobs if "t_send_mono" in j and "t_recv_mono" in j]
    duty = {}
    if t0 is not None:
        for name, hi in (("stream_window", t_stream), ("full_run", t_end)):
            if hi and hi > t0:
                duty[name] = round(union_length(busy, t0, hi) / (hi - t0), 4)

    power, temps, rss, mem_available, swap_used, throttled = [], [], [], [], [], set()
    rss_rows = 0
    tel = run / "telemetry.csv"
    if tel.exists():
        with open(tel, newline="", errors="replace") as f:
            for row in csv.DictReader(f):
                try:
                    power.append((float(row["monotonic_s"]), float(row["pmic_power_w"])))
                    temps.append(float(row["temp_c"]))
                    rss_rows += 1
                    watched = int(row["watched_rss_kb"])
                    # An empty watched-process list measured no process: that is unknown, not 0 KB.
                    if watched > 0 or (row.get("watched_pids") or "").strip():
                        rss.append(watched)
                except (KeyError, TypeError, ValueError):
                    continue
                try:
                    if row.get("mem_available_kb") not in (None, ""):
                        mem_available.append(int(row["mem_available_kb"]))
                    if row.get("swap_used_kb") not in (None, ""):
                        swap_used.append(int(row["swap_used_kb"]))
                except (TypeError, ValueError):
                    pass
                if row.get("throttled_hex") not in (None, "", "0x0"):
                    throttled.add(row["throttled_hex"])
    energy = {}
    energy_unavailable = None
    energy_window_basis = None
    if not power:
        energy_unavailable = "no Pi telemetry power samples (host or mock run, or empty telemetry.csv)"
    else:
        # Baseline writes windows_mono. Smoke / interrupted runs often do not: fall back to the
        # telemetry observation span so PMIC energy is still auditable (labelled, not invented).
        if t0 is not None and t_end:
            energy_window_basis = "windows_mono"
            window_specs = (("stream_window", t0, t_stream),
                            ("full_run", t0, t_end),
                            ("drain_window", t_stream, t_end))
        else:
            energy_window_basis = "telemetry_observation"
            tel_lo, tel_hi = power[0][0], power[-1][0]
            window_specs = (("full_run", tel_lo, tel_hi),)
            if t0 is None or not t_end:
                # Keep summary throughput undefined unless we have a real scheduler window.
                pass
        for name, lo, hi in window_specs:
            audited = energy_window_audit(power, lo, hi)
            if audited:
                audited["window_basis"] = energy_window_basis
                energy[name] = audited
        if not energy:
            energy_unavailable = (
                f"telemetry had {len(power)} power sample(s) but fewer than two fell inside the run "
                "window(s); sparse sampling can leave a short window with no integrable interval")
        elif energy_window_basis == "telemetry_observation":
            # Not a failure: stream/drain cannot be separated without windows_mono.
            pass
    valid_records = sum(1 for r in records if r.get("schema_valid"))
    all_records = len(records)
    run_minutes = (t_end - t0) / 60 if t0 is not None and t_end else None

    # The quality report is needed before the row is built, because the footage denominator of the
    # per-hour columns comes from the evaluator's exposure when a report exists.
    report = load_quality(run, quality)
    quality_detail = None
    scored_run = ((report or {}).get("inputs") or {}).get("run", {}).get("run_id")
    if report is not None and report.get("report_status") == "blocked":
        # Evidence that failed the evaluator's input validation never fills a metric column.
        quality_detail = {"report_path": report.get("report_path"),
                          "ignored": "quality report is blocked: the evaluator could not score the inputs",
                          "blocking_codes": (report.get("blocked") or {}).get("blocking_codes")}
        report = None
    elif report is not None and scored_run not in (None, m["run_id"]):
        # A report for a different run is never merged into this row.
        quality_detail = {"report_path": report.get("report_path"), "scored_run_id": scored_run,
                          "ignored": f"quality report scores run {scored_run!r}, not {m['run_id']!r}"}
        report = None
    footage_s, footage_basis = source_footage(m, src, report)

    row = dict.fromkeys(HEADER, "")
    row.update({
        "run_id": m["run_id"], "config_id": m.get("config_id"), "completion_status": m.get("run_completion_status"),
        "replay_speed": m.get("replay_speed"), "footage_seconds": blank(footage_s),
        "dropped_source_frames": (src.get("busy_source_loss", 0) + src.get("capture_loss", 0)) if src else "",
        "dropped_description_jobs": acct.get("dropped_jobs", ""), "pending_description_jobs": acct.get("pending", ""),
        "vlm_duty_cycle": duty.get("stream_window", ""),
        "peak_memory_bytes": max(rss) * 1024 if rss else "",     # "" = never observed, never 0 bytes
        "average_pi_rail_power_w": energy.get("full_run", {}).get("avg_power_w", ""),
        "total_pi_rail_energy_j": energy.get("full_run", {}).get("energy_j", ""),
        "temperature_peak_c": max(temps) if temps else "",
        "throttled_or_undervoltage": (bool(throttled) if temps else ""),
        "completed_descriptions_per_min": round(len(done) / run_minutes, 4) if run_minutes else "",
        "image_tokens": blank(pct(image_tokens, 50)),
        "encoder_p50_ms": blank(pct(stage["encoder_ms"], 50)),
        "prefill_p50_ms": blank(pct(stage["prefill_ms"], 50)),
        "decode_p50_ms": blank(pct(stage["decode_ms"], 50)),
        "transport_p50_ms": blank(pct(stage["transport_ms"], 50)),
        "preprocess_p50_ms": blank(pct(stage["preprocess_ms"], 50)),
        "queue_wait_p50_ms": blank(pct(stage["queue_wait_ms"], 50)),
        "post_p50_ms": blank(pct(stage["post_ms"], 50)),
    })
    energy_denominators = {
        "schema_valid_posted_person_records": valid_records,
        "all_posted_records": all_records,
        "note": ("summary energy_per_record_j uses schema-valid posted person records over full-run "
                 "energy; metrics_detail.energy also shows per all-posted and stream-window variants. "
                 "Correct-record denominators need a quality report and are not invented here."),
    }
    if energy.get("full_run"):
        full_e = energy["full_run"]["energy_j"]
        if valid_records:
            row["energy_per_record_j"] = round(full_e / valid_records, 1)
            row["energy_record_denominator"] = (
                f"{valid_records} schema-valid posted person records (full-run energy)")
            energy_denominators["energy_per_schema_valid_record_j"] = round(full_e / valid_records, 1)
        else:
            energy_denominators["energy_per_schema_valid_record_j"] = None
            energy_denominators["schema_valid_unavailable"] = "no schema-valid posted person records"
        energy_denominators["energy_per_all_posted_record_j"] = (
            round(full_e / all_records, 1) if all_records else None)
    if energy.get("stream_window") and valid_records:
        energy_denominators["stream_window_energy_per_schema_valid_record_j"] = round(
            energy["stream_window"]["energy_j"] / valid_records, 1)
    if footage_s is None:
        empty_reasons["footage_seconds"] = footage_basis.get("reason")
    if report is None:
        for col in ("entry_recall", "entry_hits", "entry_targets", "duplicate_records", "duplicate_records_per_hour",
                    "false_records", "false_records_per_hour", "attribute_accuracy", "hallucination_rate"):
            empty_reasons[col] = "needs ground-truth annotation (quality evaluator report absent)"
        for col in ("time_to_post_p50_ms", "time_to_post_p95_ms"):
            empty_reasons[col] = "entry-to-post needs annotated entry times; capture-to-post is in metrics_detail.json"
    else:
        values, reasons = quality_block(report)
        row.update(values)
        empty_reasons.update(reasons)
        quality_detail = {
            "report_path": report.get("report_path"), "policy": report.get("policy", {}).get("policy_version"),
            "policy_status": report.get("policy", {}).get("policy_status"),
            "official_status": report.get("official_status"),
            "stream_class": (report.get("stream_class") or {}).get("value"),
            "scored_run_id": (report.get("inputs") or {}).get("run", {}).get("run_id"),
            "stream": (report.get("inputs") or {}).get("stream", {}).get("stream_id"),
            "attribute_labels": (report.get("inputs") or {}).get("attribute_labels"),
            "summary_fields": report.get("quality_summary_fields"),
            # the summary CSV has one recall column; both definitions stay visible here
            "novelty_target_recall": (report.get("recall") or {}).get("novelty_target_recall"),
            "passage_entry_recall": (report.get("recall") or {}).get("passage_entry_recall"),
            "ambiguity": (report.get("recall") or {}).get("ambiguity"),
            "exposure": report.get("exposure"), "thresholds": report.get("thresholds"),
            "official_use": report.get("official_use"),
            "crowded_diagnostic": {k: v for k, v in (report.get("crowded_diagnostic") or {}).items()
                                   if k != "detail"},
            "null_reasons": reasons, "limitations": report.get("limitations"),
        }
    if not temps:
        for col in ("peak_memory_bytes", "average_pi_rail_power_w", "total_pi_rail_energy_j", "temperature_peak_c",
                    "throttled_or_undervoltage", "energy_per_record_j"):
            empty_reasons[col] = "no Pi telemetry (host or mock run)"
    elif not rss:
        empty_reasons["peak_memory_bytes"] = (
            f"telemetry took {rss_rows} sample(s) but never saw the watched process (no matching process "
            "while telemetry ran): peak RSS is unknown, not 0 bytes")
    # A column whose samples existed but were unusable says so, instead of "not measured".
    malformed_timings = [str(p["job_id"]) for p in metadata_problems if p["field"] == "timings"]
    unusable_reason = (f"{len(malformed_timings)} job(s) reported malformed timings metadata "
                       f"({', '.join(malformed_timings)}): no usable measurement, and the raw response is "
                       "kept as it was returned") if malformed_timings else None
    for name, column in list(P50_COLUMNS.items()) + [("n_img_tokens", "image_tokens")]:
        kept, unusable_count = ((image_tokens, image_tokens_unusable) if name == "n_img_tokens"
                                else stage_samples[name])
        if kept:
            continue
        if unusable_count:
            empty_reasons[column] = (
                f"{unusable_count} sample(s) were not finite numbers (malformed server metadata); the raw "
                "responses are kept and metrics_detail.json lists the problems")
        elif unusable_reason and name in TIMINGS_DISTRIBUTIONS:
            empty_reasons[column] = unusable_reason
    empty_reasons.update({c: "not measured in this run" for c, v in row.items() if v in ("", None) and c not in empty_reasons
                          and c not in ("parent_accepted_run_id", "kept_or_discarded", "notes")})
    row["notes"] = (("quality metrics pending annotation" if report is None else
                     f"quality from {quality_detail['report_path'] or 'supplied report'} "
                     f"policy {quality_detail['policy']} "
                     f"({quality_detail['policy_status']}), stream_class={quality_detail['stream_class']}")
                    + ("" if report is None else
                       f", official use blocked={quality_detail['official_use']['blocked']}")
                    + "; peak_memory = watched-process RSS sum (shared pages double-counted; see "
                    "metrics_detail.memory); system pressure = MemAvailable/swap; energy = PMIC rail "
                    "estimate, not wall power; stream vs full-run vs drain windows in detail; "
                    f"vlm_duty_cycle over the stream window; scope={m.get('evidence_scope')}")

    with open(run / "metrics_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerow(row)
    detail = {
        "run_id": m["run_id"], "evidence_scope": m.get("evidence_scope"),
        "jobs_total": len(jobs), "jobs_completed": len(done), "records_posted": len(records),
        "records_schema_valid": valid_records, "accounting": acct, "source_stats": src,
        "footage": {"source_footage_seconds": footage_s, **footage_basis,
                    "wall_observation_window_seconds": m.get("observation_window_seconds"),
                    "replay_speed": m.get("replay_speed"),
                    "note": "footage_seconds in the summary row is observed source footage, because the "
                            "per-hour columns are per footage hour; the wall-clock window of the run is "
                            "the separate value above"},
        "memory": {
            "peak_watched_rss_kb": max(rss) if rss else None,
            "peak_watched_rss_bytes": (max(rss) * 1024) if rss else None,
            "rss_samples_with_watched_process": len(rss), "rss_samples_total": rss_rows,
            "min_mem_available_kb": min(mem_available) if mem_available else None,
            "peak_swap_used_kb": max(swap_used) if swap_used else None,
            "mem_available_samples": len(mem_available),
            "swap_samples": len(swap_used),
            "unit_rss": "kB sum of VmRSS over watched PIDs (default watch: llama-server, llama-mtmd-cli)",
            "unit_system": "kB from /proc/meminfo MemAvailable and SwapTotal−SwapFree",
            "shared_pages": "RSS sums double-count shared pages; prefer MemAvailable/swap for system pressure",
            "processes_default_watched": ["llama-server", "llama-mtmd-cli"],
            "processes_not_in_default_watch": ["python harness", "ffmpeg/source", "telemetry collector"],
            "pss_status": "not collected (smaps PSS planned; not in this revision)",
            "accounting_note": MEMORY_ACCOUNTING_NOTE,
            "reason": empty_reasons.get("peak_memory_bytes"),
        },
        "timing_stages": STAGE_CATALOG,
        "instrumentation": {
            "note": INSTRUMENTATION_NOTE,
            "pipeline_overhead_tool": "scripts/characterize_pipeline.py (BASE-05, mock VLM)",
            "percentile_rule": "nearest rank: sorted value at 1-based rank ceil(p·n/100)",
        },
        "duty_cycle": duty,
        "energy": {
            "unit": "joules from trapezoid integral of PMIC rail power (board-rail estimate, not wall socket)",
            "windows": energy,
            "window_basis": energy_window_basis,
            "record_denominators": energy_denominators,
            "unavailable": energy_unavailable,
            "note": ("stream_window = source running; full_run = including queue drain; "
                     "drain_window = t_stream_end_mono .. t_end_mono only. Do not treat drain energy as "
                     "footage energy. When windows_mono is missing (smoke / interrupted), full_run uses "
                     "the telemetry observation span and window_basis=telemetry_observation."),
        },
        "throttle_values_seen": sorted(throttled),
        "distributions": {name: {"n": len(kept), "unusable_samples": unusable_count,
                                 "p50": pct(kept, 50), "p95": pct(kept, 95),
                                 "min": min(kept, default=None), "max": max(kept, default=None),
                                 **({"origin": STAGE_CATALOG[name]["origin"],
                                     "definition": STAGE_CATALOG[name]["definition"]}
                                    if name in STAGE_CATALOG else {})}
                          for name, (kept, unusable_count) in stage_samples.items()},
        "image_tokens": image_tokens, "image_tokens_unusable_samples": image_tokens_unusable,
        # Malformed nested metadata from the server: recorded here, never repaired and never measured.
        "metadata_problems": metadata_problems,
        "empty_columns": empty_reasons, "quality": quality_detail,
    }
    (run / "metrics_detail.json").write_text(json.dumps(detail, indent=2))
    return row, detail
