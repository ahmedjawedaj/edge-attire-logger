#!/usr/bin/env python3
"""BASE-05 diagnostic: what the non-model pipeline costs, with no model running.

    python scripts/characterize_pipeline.py --image <frame.jpg>          # plan only (default)
    python scripts/characterize_pipeline.py --synthetic                  # plan with a generated frame
    python scripts/characterize_pipeline.py --image <frame.jpg> --run    # generate and measure

It builds a versioned DIAGNOSTIC replay manifest locally (one real JPEG repeated as every frame, with
that file's actual SHA-256, its actual pixel size, the declared FPS and an honest source duration),
then runs the existing CLI:

    python run.py baseline --config configs/b0_teacher.yaml --stream <manifest> --mock-vlm <delay>

and reports what that child run recorded: frame pace and losses, offered/accepted/processed/failed/
pending accounting, per-stage non-model cost (frame read, request build, queue wait, record write, the
model call, and the residual that holds the frame hash, the raw request/response writes and parsing),
and the reconciliation checks.

Honesty rules this script enforces:
  * `--mock-vlm` means no model is loaded. Every timing here is pipeline overhead; none of it is VLM
    throughput, service rate, time-to-post or any quality number, and the run is labelled
    `diagnostic_mock_vlm` by run.py itself.
  * The frozen configs/b0_teacher.yaml is used unchanged; no config, prompt, schema or model file is
    modified, and no data label or quality score is produced.
  * The BASE-05 protocol is a full 1800 s of **source clock** replayed at 1x, run to completion with
    reconciled counters. `fulfilled` means exactly that and nothing more: it does not say that every
    declared frame was presented or that the pipeline kept pace. How the source actually paced -
    frames emitted, busy/capture losses, the loss fraction and the effective FPS - is reported
    separately as `pace_outcome`. Heavy losses are a valid measurement of this machine, which is what
    BASE-05 is run to discover, not a reason to reject the run; the only pacing fact the protocol
    requires is that the declared frames add up (emitted + losses = declared). No loss tolerance is
    required by the task; `--pace-tolerance` records a team-declared one for reporting if you want it.
    A shorter `--duration` is a smoke check and is reported as `not_fulfilled`.
  * run.py starts the telemetry sampler only when it launches a real server, so a mock run collects no
    power, temperature or process memory. Those stay unavailable with that reason; this script does not
    add a power collector or invent GPU/energy values.

Nothing is written or run without `--run`. The manifest, the generated frame and the child evidence
stay under an ignored results/ folder.
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import re
import shlex
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from characterize_child import (CHAR_THERMAL_DEFAULTS, discover_child, finite, inventory,  # noqa: E402
                                preflight_board_cool_enough, read_json_object, read_jsonl_objects,
                                run_child, sha256_file)

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
DEFAULT_CONFIG = REPO / "configs" / "b0_teacher.yaml"
BASE05_DURATION_S = 1800.0        # the full 30 minutes the task requires
BASE05_SPEED = 1.0
DEFAULT_FPS = 30.0
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")
MANIFEST_SCHEMA_VERSION = "diag_pipeline_stream_v1"
PURPOSE = ("DIAGNOSTIC BASE-05 non-model pipeline overhead replay (mock VLM, no model loaded); "
           "one frame repeated on a fixed grid; never evaluation data, quality or VLM evidence")
MOCK_CAVEAT = ("mock VLM: no model was loaded, so no timing here is VLM latency, service rate or "
               "throughput, and no record is a quality result")
MOCK_PREPROCESS_LIMIT = ("the mock client neither base64-encodes the frame nor serialises and sends an "
                         "HTTP request, so request_build_s and model_call_s are near zero here and do "
                         "not represent the real preprocessing or transport cost of a run with a model")
# BASE-05 is a characterization protocol, not a pass mark for pacing. "fulfilled" is a statement about
# the source clock and the accounting, and nothing else; how many frames the source actually managed to
# present is a separate, equally reportable outcome (pace_outcome). A run that measured heavy losses is
# a valid BASE-05 run that found something.
PROTOCOL_NAME = ("BASE-05 protocol: the full 1800 s of source clock replayed at 1x with a mock model, "
                 "run to completion with reconciled counters")
PROTOCOL_MEANS = ("the declared 1800 s of source clock was replayed end to end at 1x with the mock "
                  "client, the run finished, and every description job and every declared frame is "
                  "accounted for (emitted, or counted as a source loss)")
PROTOCOL_DOES_NOT_MEAN = [
    "that every declared frame was presented to the pipeline (see pace_outcome)",
    "that the pipeline kept pace with the source (see pace_outcome)",
    "anything about VLM latency, throughput, duty cycle or record quality",
]
PROTOCOL_VS_PACE = ("a fulfilled protocol means the full source clock was replayed at 1x and every "
                    "frame and job is accounted for; it never means every frame was presented or that "
                    "the pipeline kept pace, which pace_outcome reports separately")
# The scheduler times the frame read, the request build and the model call. Everything else inside the
# service window is one residual, and it is named for everything it really contains.
RESIDUAL_FIELD = "hash_exchange_write_parse_residual_s"
RESIDUAL_NOTE = (f"`{RESIDUAL_FIELD}` is what is left of the measured service window after the frame "
                 f"read, the request build and the model call. It contains the SHA-256 of the frame "
                 f"bytes and its comparison with the manifest, writing the job's raw request and "
                 f"response files, and parsing plus schema-checking the answer. It is a residual of "
                 f"real timestamps, not a measurement of hashing or parsing on its own.")


class UsageError(Exception):
    """Bad input from the command line; reported as a plain message, never a traceback."""


# ---- small helpers ---------------------------------------------------------------------------

def git_commit(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def pct(values, q):
    """Nearest-rank percentile (same convention as src/metrics_collector.py); None when empty.

    True nearest rank: sorted value at 1-based rank ceil(q·n/100). The old
    `int(round(q/100*n + 0.5)) - 1` form used round-half-to-even and returned the next sample
    whenever q·n/100 was an odd integer (p50 of two values was the larger one).
    """
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    k = max(0, min(len(values) - 1, math.ceil(q * len(values) / 100) - 1))
    return values[k]


def distribution(values):
    clean = [v for v in values if v is not None]
    return {"n": len(clean), "p50": pct(clean, 50), "p95": pct(clean, 95),
            "min": min(clean, default=None), "max": max(clean, default=None)}


def positive(name, value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise UsageError(f"{name} must be a finite positive number, got {value!r}")
    return number


def image_info(path):
    """Verified facts about the frame the manifest will declare: real bytes, real pixel size."""
    path = Path(path).expanduser()
    if not path.exists():
        raise UsageError(f"--image {path} does not exist")
    if path.is_dir():
        raise UsageError(f"--image {path} is a directory, not an image file")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise UsageError(f"--image {path} cannot be read ({type(exc).__name__}: {exc})") from exc
    if not data:
        raise UsageError(f"--image {path} is empty")
    try:
        from PIL import Image
    except ImportError as exc:
        raise UsageError(f"Pillow is required to read the frame size ({exc}); "
                         f"install requirements-host.txt (Pillow==11.1.0)") from exc
    try:
        with Image.open(path) as img:
            img.load()                      # a truncated or corrupt JPEG must fail here, not in the run
            size, fmt = img.size, img.format
    except Exception as exc:                # untrusted bytes: Pillow raises several unrelated types
        raise UsageError(f"--image {path} does not decode as an image ({type(exc).__name__}: {exc})") from exc
    return {"path": str(path.resolve()), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "width": size[0], "height": size[1], "format": fmt,
            "origin": "user-supplied existing image"}


def write_synthetic_frame(target, width=800, height=600, quality=85):
    """A deterministic, obviously synthetic JPEG: a test pattern, never a scene and never a label."""
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise UsageError(f"Pillow is required to generate a synthetic frame ({exc}); "
                         f"install requirements-host.txt (Pillow==11.1.0)") from exc
    frame = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(frame)
    for x in range(width):                                   # fixed horizontal gradient, no randomness
        draw.line([(x, 0), (x, height)], fill=(x * 255 // max(1, width - 1), 64, 160))
    step = max(8, width // 16)
    for i, x in enumerate(range(0, width, step)):            # fixed checker band for JPEG detail
        if i % 2 == 0:
            draw.rectangle([x, height // 3, x + step - 1, 2 * height // 3], fill=(20, 20, 20))
    draw.text((10, 10), "SYNTHETIC DIAGNOSTIC TEST PATTERN", fill=(255, 255, 255))
    draw.text((10, 24), "no scene, no person, not evaluation data", fill=(255, 255, 255))
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    frame.save(target, format="JPEG", quality=quality, optimize=False, progressive=False)
    info = image_info(target)
    info["origin"] = (f"synthetic test pattern generated by characterize_pipeline.py "
                      f"(deterministic, JPEG q{quality}; no scene, no person, not evaluation data)")
    return info


# ---- stream manifest -------------------------------------------------------------------------

def build_stream_manifest(frame, stream_id, fps, n_frames, frame_path):
    """A valid versioned DIAGNOSTIC replay manifest: the real hash and size, an honest source clock.

    Every frame entry points at the same file, so 54 000 frames cost one file on disk; the recorded
    SHA-256 is the hash of those actual bytes, so the run's integrity checks are real checks.
    """
    times = [round(i / fps, 4) for i in range(n_frames)]
    return {
        "manifest_version": MANIFEST_SCHEMA_VERSION,
        "stream_id": stream_id,
        "purpose": PURPOSE,
        "generated_by": "scripts/characterize_pipeline.py",
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": f"{frame['origin']}: {frame['path']} ({frame['bytes']} bytes)",
        "frame_repetition_note": "every frame entry references the same image file; the source clock, "
                                 "FPS and duration are honest, the scene content is constant by design",
        "fps": fps,
        "width": frame["width"],
        "height": frame["height"],
        "duration_s": round(n_frames / fps, 3),
        "frames": [{"t": t, "path": frame_path, "sha256": frame["sha256"]} for t in times],
    }


def expected_jobs(last_frame_t, interval_s):
    """Fixed-interval ticks the B0 scheduler will offer over this stream (first frame is tick 0)."""
    if last_frame_t is None or interval_s <= 0:
        return None
    return int(last_frame_t // interval_s) + 1


def load_b0_interval(config_path):
    """(interval_s, config_facts) from the frozen B0 config, which is read and never modified."""
    sys.path.insert(0, str(REPO / "src"))
    try:
        import config as b0_config
    except ImportError as exc:
        raise UsageError(f"cannot import src/config.py ({exc}); install requirements-host.txt (PyYAML)") from exc
    try:
        cfg = b0_config.load_config(config_path)
    except b0_config.ConfigError as exc:
        raise UsageError(f"--config {config_path} is not loadable: {exc}") from exc
    reasons = b0_config.validate_b0(cfg)
    facts = {"path": str(config_path), "sha256": sha256_file(config_path), "config_id": cfg.get("config_id"),
             "b0_valid": not reasons, "b0_problems": reasons,
             "description_interval_seconds": cfg["source"]["description_interval_seconds"],
             "max_tokens": cfg["run_limits"]["max_tokens"]}
    if reasons:
        raise UsageError(f"--config {config_path} is not a valid B0 baseline: {'; '.join(reasons)}")
    return float(facts["description_interval_seconds"]), facts


# ---- plan ------------------------------------------------------------------------------------

def baseline_command(python_bin, config_path, manifest_path, mock_delay, speed, marker,
                     thermal_c=None, thermal_hold_s=None):
    cmd = [str(python_bin), str(REPO / "run.py"), "baseline",
           "--config", str(config_path), "--stream", str(manifest_path),
           "--mock-vlm", str(mock_delay), "--speed", str(speed), "--note", marker]
    # Mock runs skip llama-server telemetry FaultMonitor; flags still record intent and matter if
    # someone later swaps to a real-model child. Parent thermal_guard remains the primary abort.
    if thermal_c is not None:
        cmd += ["--fault-thermal-c", str(thermal_c)]
    if thermal_hold_s is not None:
        cmd += ["--fault-thermal-hold-s", str(thermal_hold_s)]
    return cmd


def build_plan(frame, frame_path, data_root, out_dir, fps, duration_s, speed, mock_delay, interval_s,
               config_facts, python_bin, timeout_s, note=None, pace_tolerance=None,
               thermal_c=None, thermal_hold_s=None):
    n_frames = int(round(duration_s * fps))
    if n_frames < 1:
        raise UsageError(f"--duration {duration_s} s at {fps} FPS yields no frames")
    if round(1.0 / fps, 4) <= 0:
        raise UsageError(f"--fps {fps} is too high for the 4-decimal source clock the stream manifests "
                         f"use: consecutive frame timestamps would not increase")
    source_seconds = n_frames / fps
    last_t = round((n_frames - 1) / fps, 4)
    stream_id = SAFE_NAME.sub("_", f"diagpipe_{Path(frame['path']).stem}_{int(round(source_seconds))}s"
                                   f"_{fps:g}fps")[:64]
    manifest_path = out_dir / "stream_manifest.json"
    marker = f"BASE-05 pipeline overhead {out_dir.name} stream={stream_id}"
    jobs = expected_jobs(last_t, interval_s)
    full_30min = abs(source_seconds - BASE05_DURATION_S) < 1e-6 and abs(speed - BASE05_SPEED) < 1e-9
    shortfall = []
    if source_seconds < BASE05_DURATION_S:
        shortfall.append(f"source duration {source_seconds:g} s is shorter than the required "
                         f"{BASE05_DURATION_S:g} s")
    if abs(speed - BASE05_SPEED) >= 1e-9:
        shortfall.append(f"replay speed {speed:g}x is not the required 1x "
                         f"(latency and drops are not reportable at other speeds)")
    return {
        "tool": "scripts/characterize_pipeline.py",
        "task": "BASE-05 non-model pipeline overhead (diagnostic, mock VLM)",
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": note,
        "code_commit": git_commit(REPO),
        "host": {"hostname": platform.node(), "machine": platform.machine(),
                 "os": f"{platform.system()} {platform.release()}", "python": platform.python_version()},
        "frame": frame,
        "stream": {"stream_id": stream_id, "manifest_path": str(manifest_path),
                   "manifest_version": MANIFEST_SCHEMA_VERSION, "purpose": PURPOSE,
                   "fps": fps, "frames": n_frames, "last_frame_t": last_t,
                   "source_seconds": round(source_seconds, 3), "width": frame["width"],
                   "height": frame["height"], "frame_path": frame_path, "data_root": str(data_root),
                   "frame_sha256": frame["sha256"]},
        "replay": {"speed": speed, "speed_label": "1x" if speed == 1.0 else f"non_1x ({speed:g}x)",
                   "wall_seconds_expected": round(source_seconds / speed, 3),
                   "mock_vlm_delay_s": mock_delay,
                   "description_interval_seconds": interval_s,
                   "expected_description_jobs": jobs},
        "config": config_facts,
        "out_dir": str(out_dir),
        "python": str(python_bin),
        "child_timeout_s": timeout_s,
        "marker": marker,
        "command": baseline_command(python_bin, config_facts["path"], manifest_path, mock_delay, speed,
                                    marker, thermal_c=thermal_c, thermal_hold_s=thermal_hold_s),
        "env": {"EDGELOG_DATA_ROOT": str(data_root)},
        "pace_tolerance": pace_tolerance,
        "base05_criterion": {
            "name": PROTOCOL_NAME,
            "means": PROTOCOL_MEANS,
            "does_not_mean": list(PROTOCOL_DOES_NOT_MEAN),
            "required_source_seconds": BASE05_DURATION_S, "required_speed": BASE05_SPEED,
            "planned_source_seconds": round(source_seconds, 3), "planned_speed": speed,
            "planned_status": "fulfilled" if full_30min else "not_fulfilled",
            "shortfall": shortfall or ["none at plan time; the run must also complete and reconcile"],
        },
        "limits_and_claims": [
            MOCK_CAVEAT,
            MOCK_PREPROCESS_LIMIT,
            PROTOCOL_VS_PACE,
            "the run is a diagnostic: run.py labels it evidence_scope=diagnostic_mock_vlm",
            "power, temperature and process memory are not collected: run.py starts scripts/telemetry.py "
            "only when it launches a real llama-server, which --mock-vlm does not",
            "a shorter --duration or a speed other than 1x is a smoke check, not a completed BASE-05",
            "only the Raspberry Pi 5 produces official pipeline overhead evidence; a host run is a "
            "host diagnostic",
        ],
    }


# ---- child process ---------------------------------------------------------------------------

# inventory(), discover_child(), stop_child() and run_child() live in scripts/characterize_child.py:
# both wrappers must identify and stop their own child in exactly the same way.

def default_child_runner(command, env, log_path, timeout_s, log=print, thermal_guard=None):
    """Run the one `run.py baseline` child of this measurement, in its own session and with a bound."""
    bound = "none" if timeout_s is None else f"{timeout_s:g} s"
    return run_child(command, log_path, timeout_s=timeout_s, cwd=REPO, env=env, log=log,
                     header=[f"env EDGELOG_DATA_ROOT={env.get('EDGELOG_DATA_ROOT')}", f"bound: {bound}"],
                     thermal_guard=thermal_guard)


# ---- child evidence --------------------------------------------------------------------------

def unavailable(reasons, field, why):
    reasons[field] = why
    return None


def count_or_none(value):
    """A non-negative integer counter from an untrusted artifact, or None (booleans are not counts)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def fraction(part, whole):
    return None if part is None or not whole else round(part / whole, 6)


def assess_pace(pace, tolerance=None):
    """How the source actually paced, reported separately from whether the protocol was completed.

    Losing frames is a measurement, not a protocol failure: BASE-05 exists to find out whether the
    non-model path keeps up. This block says what the source managed to present and what it dropped,
    and never upgrades or downgrades the protocol verdict.
    """
    declared, emitted = pace["frames_declared"], pace["frames_emitted"]
    losses, loss_fraction = pace["source_losses_total"], pace["source_loss_fraction"]
    outcome = {
        "frames_declared": declared, "frames_emitted": emitted,
        "frames_not_emitted": pace["frames_not_emitted"],
        "busy_source_loss": pace["busy_source_loss"], "capture_loss": pace["capture_loss"],
        "source_losses_total": losses,
        "frames_emitted_fraction": pace["frames_emitted_fraction"],
        "source_loss_fraction": loss_fraction,
        "declared_fps": pace["declared_fps"], "effective_fps": pace["effective_fps"],
        "frame_accounting_reconciles": pace["frame_accounting_reconciles"],
        "declared_pace_tolerance": tolerance,
        "within_declared_pace_tolerance": None,
    }
    if emitted is None or losses is None:
        outcome["status"] = "unknown"
        outcome["statement"] = ("the child did not record usable source counters, so how the source "
                                "paced cannot be stated")
    elif losses == 0 and emitted == declared:
        outcome["status"] = "no_source_loss"
        outcome["statement"] = (f"the source presented all {declared} declared frames at "
                                f"{pace['effective_fps']} FPS; no frame was dropped")
    else:
        outcome["status"] = "source_loss_measured"
        outcome["statement"] = (
            f"the source presented {emitted} of {declared} declared frames "
            f"({(pace['frames_emitted_fraction'] or 0) * 100:.1f}%), dropping {losses} "
            f"({(loss_fraction or 0) * 100:.1f}%): {pace['busy_source_loss']} busy_source_loss and "
            f"{pace['capture_loss']} capture_loss, an effective {pace['effective_fps']} FPS against "
            f"{pace['declared_fps']:g} declared. This is a measured pacing result of this machine, "
            f"not a failure of the protocol")
    if tolerance is not None and loss_fraction is not None:
        outcome["within_declared_pace_tolerance"] = loss_fraction <= tolerance
    return outcome


def stage_values(jobs, *fields, combine=None):
    """Finite per-job values for one stage; a job with a missing or unusable field is simply absent.

    `combine` turns several job fields into one value (for example an interval from two timestamps).
    Anything that is not a finite number is dropped rather than silently becoming 0 or NaN.
    """
    values = []
    for job in jobs:
        parts = [finite(job.get(field)) for field in fields]
        if any(part is None for part in parts):
            continue
        values.append(combine(*parts) if combine else parts[0])
    return values


def summarize_child(run_dir, plan):
    """Everything this report says about the run, read from the child's own saved evidence.

    None of the child's files is trusted to have the expected shape: a non-object manifest, a
    truncated jobs.jsonl line or a non-finite timestamp is reported as a problem and leaves the
    affected value null, instead of crashing or producing a number that looks measured.
    """
    run_dir = Path(run_dir)
    reasons = {}
    manifest, manifest_problem = read_json_object(run_dir / "run_manifest.json")
    detail, detail_problem = read_json_object(run_dir / "metrics_detail.json")
    if manifest_problem:
        reasons["child_run_manifest"] = manifest_problem
    if detail_problem:
        reasons["metrics_detail"] = f"{detail_problem} (run.py writes it once jobs.jsonl exists)"

    jobs, job_problems = read_jsonl_objects(run_dir / "jobs.jsonl")
    if job_problems:
        reasons["jobs_jsonl"] = "; ".join(job_problems)
    acct = manifest.get("job_frame_accounting") if isinstance(
        manifest.get("job_frame_accounting"), dict) else {}
    src = manifest.get("source_stats") if isinstance(manifest.get("source_stats"), dict) else {}
    stream = plan["stream"]
    window = finite(manifest.get("observation_window_seconds"))
    run_wall = finite(manifest.get("run_wall_s"))

    # Per-job non-model stages, from the child's own job lines.
    interval = (lambda a, b: b - a)
    stages = {
        "frame_read_s": stage_values(jobs, "transport_s"),
        "request_build_s": stage_values(jobs, "preprocess_s"),
        "queue_wait_s": stage_values(jobs, "queue_wait_s"),
        "record_write_s": stage_values(jobs, "end_mono", "post_mono", combine=interval),
        "model_call_s": stage_values(jobs, "t_send_mono", "t_recv_mono", combine=interval),
        "service_s": stage_values(jobs, "start_mono", "end_mono", combine=interval),
        "capture_to_post_s": stage_values(jobs, "capture_mono", "post_mono", combine=interval),
    }
    # What is left of the service window after the three stages the scheduler does time. It is NOT
    # pure hashing or pure parsing: it also contains writing the raw request/response files and the
    # schema check, so it is named and described for what it actually is.
    stages[RESIDUAL_FIELD] = stage_values(
        jobs, "start_mono", "end_mono", "transport_s", "preprocess_s", "t_send_mono", "t_recv_mono",
        combine=lambda start, end, read, build, send, recv: (end - start) - read - build - (recv - send))
    if not stages[RESIDUAL_FIELD]:
        unavailable(reasons, RESIDUAL_FIELD,
                    "no job line carried all the timestamps needed to derive the residual")

    hashes = {j.get("image_sha256") for j in jobs if isinstance(j.get("image_sha256"), str)}
    integrity = {
        "jobs_with_image_hash": len(
            [j for j in jobs if isinstance(j.get("image_sha256"), str)]),
        "distinct_image_hashes": sorted(hashes),
        "all_jobs_match_declared_frame": bool(hashes) and hashes == {stream["frame_sha256"]},
        "preflight": manifest.get("preflight"),
        "stream_manifest_sha256_recorded_by_child": manifest.get("stream_manifest_sha256"),
        "config_sha256_recorded_by_child": manifest.get("config_sha256"),
    }

    frames_expected = stream["frames"]
    frames_emitted = count_or_none(src.get("frames_emitted"))
    busy_loss = count_or_none(src.get("busy_source_loss"))
    capture_loss = count_or_none(src.get("capture_loss"))
    expected_wall = plan["replay"]["wall_seconds_expected"]
    losses = None if busy_loss is None or capture_loss is None else busy_loss + capture_loss
    accounted = None if frames_emitted is None or losses is None else frames_emitted + losses
    pace = {
        "frames_declared": frames_expected,
        "frames_emitted": frames_emitted,
        "frames_not_emitted": (frames_expected - frames_emitted) if frames_emitted is not None else None,
        "busy_source_loss": busy_loss,
        "capture_loss": capture_loss,
        "source_losses_total": losses,
        # Every declared frame must end up either emitted or counted as a loss before the protocol
        # can be called complete; an unexplained gap means the source accounting is not trustworthy.
        "frames_accounted": accounted,
        "frames_unaccounted": None if accounted is None else frames_expected - accounted,
        "frame_accounting_reconciles": None if accounted is None else accounted == frames_expected,
        "frames_emitted_fraction": fraction(frames_emitted, frames_expected),
        "source_loss_fraction": fraction(losses, frames_expected),
        "declared_fps": plan["stream"]["fps"],
        "observation_window_seconds": window,
        "run_wall_s": run_wall,
        "expected_wall_s": expected_wall,
        "wall_overrun_s": round(run_wall - expected_wall, 3) if run_wall is not None else None,
        "effective_fps": round(frames_emitted / window, 3) if frames_emitted and window else None,
    }
    if frames_emitted is None:
        unavailable(reasons, "frames_emitted",
                    "the child run recorded no usable source_stats.frames_emitted (it stopped early)")
    if losses is None:
        unavailable(reasons, "source_losses_total",
                    "the child run recorded no usable busy_source_loss/capture_loss counters")
    if window is None:
        unavailable(reasons, "observation_window_seconds",
                    f"the child recorded {manifest.get('observation_window_seconds')!r}, "
                    f"not a finite number of seconds")
    pace_outcome = assess_pace(pace, plan.get("pace_tolerance"))

    jobs_expected = plan["replay"]["expected_description_jobs"]
    counts = {
        "expected_description_jobs": jobs_expected,
        "frames_seen": acct.get("frames_seen"), "sampling_skip": acct.get("sampling_skip"),
        "offered": acct.get("offered"), "accepted": acct.get("accepted"),
        "dropped_jobs": acct.get("dropped_jobs"), "processed": acct.get("processed"),
        "failed": acct.get("failed"), "pending": acct.get("pending"),
        "records_posted": detail.get("records_posted"),
        "records_schema_valid": detail.get("records_schema_valid"),
        "offered_matches_expected": (acct.get("offered") == jobs_expected
                                     if acct.get("offered") is not None and jobs_expected else None),
    }
    if not acct:
        unavailable(reasons, "job_frame_accounting",
                    "the child run recorded no accounting (it stopped before the scheduler finished)")

    telemetry = manifest.get("telemetry_summary")
    telemetry_reason = ("run.py starts scripts/telemetry.py only with a real llama-server; a --mock-vlm "
                        "run collects no power, temperature, throttle or process-memory samples")
    if not isinstance(telemetry, dict):
        for field in ("peak_memory_bytes", "average_pi_rail_power_w", "total_pi_rail_energy_j",
                      "temperature_peak_c", "throttled_or_undervoltage"):
            unavailable(reasons, field, telemetry_reason)
    for field in ("entry_recall", "duplicate_records", "false_records", "attribute_accuracy",
                  "hallucination_rate", "time_to_post"):
        unavailable(reasons, field,
                    "needs ground-truth annotation and a real model; a mock run produces no quality value")
    for field in ("vlm_service_rate", "vlm_duty_cycle", "encoder_ms", "prefill_ms", "decode_ms",
                  "image_tokens"):
        unavailable(reasons, field, MOCK_CAVEAT)

    # run.py writes "running" when it creates the folder and overwrites it when it finishes. Still
    # "running" means the child never got to finalize: report that, never read it as a completed run.
    child_status = manifest.get("run_completion_status")
    finalized = child_status not in (None, "running")
    if not finalized:
        unavailable(reasons, "child_manifest_finalized",
                    f"the child's run_manifest.json was left at {child_status!r}: it was stopped "
                    f"before it could finalize, so its accounting and windows are partial")
    return {
        "child_run_id": manifest.get("run_id") or run_dir.name,
        "child_run_dir": str(run_dir),
        "evidence_scope": manifest.get("evidence_scope"),
        "evidence_scope_expected": "diagnostic_mock_vlm",
        "mock_vlm_delay_s": plan["replay"]["mock_vlm_delay_s"],
        "child_status": child_status,
        "child_manifest_finalized": finalized,
        "termination_reason": manifest.get("termination_reason"),
        "replay_speed": manifest.get("replay_speed"),
        "replay_speed_label": manifest.get("replay_speed_label"),
        "stream_end_reason": manifest.get("stream_end_reason"),
        "drain_end_reason": manifest.get("drain_end_reason"),
        "accounting_checks": manifest.get("accounting_checks"),
        "accounting_ok": manifest.get("accounting_ok"),
        "counts": counts,
        "pace": pace,
        "pace_outcome": pace_outcome,
        "input_integrity": integrity,
        "stage_distributions": {name: distribution(values) for name, values in stages.items()},
        "child_metrics_detail_distributions": detail.get("distributions"),
        "telemetry_summary": telemetry if isinstance(telemetry, dict) else None,
        "unavailable_metrics_and_reasons": reasons,
        "child_artifacts": sorted(p.name for p in run_dir.iterdir()) if run_dir.exists() else [],
    }


def assess_criterion(plan, summary, child_result):
    """fulfilled/not_fulfilled for the BASE-05 protocol: the full source clock at 1x, run and reconciled.

    This verdict is about the protocol only. Frames the source could not present are a measured result
    of the run and are reported in pace_outcome; they never turn a completed protocol into a failure,
    and a completed protocol never implies the pipeline kept pace. The one pacing fact the protocol
    does require is that the declared frames add up: emitted + busy_source_loss + capture_loss must
    equal the frames the manifest declared, or the source accounting is not trustworthy.
    """
    reasons = list(plan["base05_criterion"]["shortfall"])
    reasons = [r for r in reasons if r != "none at plan time; the run must also complete and reconcile"]
    if child_result.get("status") != "completed":
        reasons.append(f"the parent stopped the child: {child_result.get('status')} "
                       f"({child_result.get('detail')})")
    if summary.get("child_manifest_finalized") is False:
        reasons.append(f"the child was stopped before finalizing its run manifest (still "
                       f"{summary.get('child_status')!r}); its evidence is partial")
    elif summary.get("child_status") != "completed":
        reasons.append(f"child run status is {summary.get('child_status')!r} "
                       f"({summary.get('termination_reason')})")
    if summary.get("accounting_ok") is not True:
        reasons.append(f"the child's accounting checks did not all pass: {summary.get('accounting_checks')}")
    counts = summary.get("counts") or {}
    if counts.get("pending"):
        reasons.append(f"{counts['pending']} job(s) still pending at the end")
    if counts.get("offered_matches_expected") is False:
        reasons.append(f"offered {counts.get('offered')} description jobs, expected "
                       f"{counts.get('expected_description_jobs')}")
    pace = summary.get("pace") or {}
    window = pace.get("observation_window_seconds")
    if window is None or window + 1e-3 < BASE05_DURATION_S:
        reasons.append(f"the observed source window {window} s is less than the required "
                       f"{BASE05_DURATION_S:g} s of source clock")
    # Frames the source could not present are a result, not a protocol failure - but they must be
    # counted. An unexplained gap means we cannot say the declared footage was accounted for.
    if pace.get("frame_accounting_reconciles") is False:
        reasons.append(
            f"the source frame accounting does not add up: {pace.get('frames_emitted')} emitted + "
            f"{pace.get('busy_source_loss')} busy_source_loss + {pace.get('capture_loss')} capture_loss "
            f"= {pace.get('frames_accounted')}, but the manifest declares {pace.get('frames_declared')} "
            f"({pace.get('frames_unaccounted')} unaccounted)")
    elif pace.get("frame_accounting_reconciles") is None:
        reasons.append("the source frame accounting cannot be checked: the child recorded no usable "
                       "frames_emitted/busy_source_loss/capture_loss counters")
    completed = not reasons
    outcome = summary.get("pace_outcome") or {}
    return {
        "name": plan["base05_criterion"]["name"],
        "status": "fulfilled" if completed else "not_fulfilled",
        "protocol_completed": completed,
        "means": PROTOCOL_MEANS,
        "does_not_mean": list(PROTOCOL_DOES_NOT_MEAN),
        "pace_outcome_status": outcome.get("status"),
        "pace_outcome_statement": outcome.get("statement"),
        "reasons": reasons or [
            f"the full {BASE05_DURATION_S:g} s of source clock was replayed at 1x, the run completed, "
            f"and every job and declared frame is accounted for"],
    }


# ---- reporting -------------------------------------------------------------------------------

def write_outputs(out_dir, plan, result):
    (out_dir / "results.json").write_text(json.dumps(result, indent=2))
    summary = result.get("child_summary") or {}
    stages = summary.get("stage_distributions") or {}
    with open(out_dir / "stage_costs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "jobs", "p50_ms", "p95_ms", "min_ms", "max_ms"])
        for name, dist in stages.items():
            writer.writerow([name, dist["n"]] + [("" if dist[k] is None else round(dist[k] * 1000, 3))
                                                 for k in ("p50", "p95", "min", "max")])
    write_report(out_dir, plan, result)


def write_report(out_dir, plan, result):
    summary = result.get("child_summary") or {}
    criterion = result.get("base05_criterion") or {}
    counts, pace = summary.get("counts") or {}, summary.get("pace") or {}
    lines = ["# BASE-05 non-model pipeline overhead (diagnostic, mock VLM)", "",
             f"Generated {plan['generated_at']} by `{plan['tool']}`. "
             f"Parent status: **{result.get('status')}**.", "",
             f"* Evidence scope recorded by the child run: **{summary.get('evidence_scope')}** "
             f"(expected `{summary.get('evidence_scope_expected')}`)",
             f"* Mock VLM delay: {summary.get('mock_vlm_delay_s')} s per job",
             f"* Source duration {plan['stream']['source_seconds']} s at {plan['stream']['fps']:g} FPS, "
             f"replay speed {plan['replay']['speed_label']}",
             f"* Child run manifest finalized by run.py: "
             f"**{summary.get('child_manifest_finalized')}** (status {summary.get('child_status')!r})",
             "",
             "## Two separate outcomes", "",
             f"**1. BASE-05 protocol: {criterion.get('status', 'not_run')}** "
             f"({criterion.get('name', PROTOCOL_NAME)})", ""]
    lines += [f"* {reason}" for reason in criterion.get("reasons", [])]
    lines += ["", f"This verdict means: {criterion.get('means', PROTOCOL_MEANS)}.", "",
              "It does **not** mean:", ""]
    lines += [f"* {item}" for item in criterion.get("does_not_mean", PROTOCOL_DOES_NOT_MEAN)]
    outcome = summary.get("pace_outcome") or {}
    lines += ["", f"**2. Source pace outcome: {outcome.get('status', 'unknown')}**", "",
              f"* {outcome.get('statement', 'no pace statement available')}"]
    if outcome.get("declared_pace_tolerance") is not None:
        lines.append(f"* Team-declared pace tolerance "
                     f"{outcome['declared_pace_tolerance']:.4g} source-loss fraction: measured "
                     f"{outcome.get('source_loss_fraction')} -> within tolerance: "
                     f"{outcome.get('within_declared_pace_tolerance')}. This threshold is a team "
                     f"reporting choice, not a spec-required minimum.")
    else:
        lines.append("* No pace tolerance was declared, and none is required by the task: the loss "
                     "fractions above are reported as measured.")
    child = result.get("child_process") or {}
    if child.get("escalation"):
        lines += ["", f"The child was stopped by this parent: {'; '.join(child['escalation'])}."]
    if child.get("child_still_running") or child.get("descendants_still_running"):
        left = ("the child process" if child.get("child_still_running")
                else f"a descendant in its process group {child.get('process_group')}")
        lines += ["", f"**WARNING:** {left} was still running after the full stop escalation. "
                      f"Check for a stray `run.py`/`llama-server` before the next run."]
    lines += ["", "## What these numbers are", ""]
    lines += [f"* {claim}" for claim in plan["limits_and_claims"]]
    lines += ["", "## Input", "",
              f"* Frame: `{plan['frame']['path']}` {plan['frame']['width']}x{plan['frame']['height']}, "
              f"{plan['frame']['bytes']} bytes, sha256 `{plan['frame']['sha256']}` ({plan['frame']['origin']})",
              f"* Stream manifest: `{plan['stream']['manifest_path']}` "
              f"(`{plan['stream']['manifest_version']}`, {plan['stream']['frames']} frames, "
              f"purpose starts with DIAGNOSTIC)",
              f"* Config: `{plan['config']['path']}` ({plan['config']['config_id']}, "
              f"B0-valid {plan['config']['b0_valid']}, sha256 `{plan['config']['sha256']}`)",
              f"* Child run: `{summary.get('child_run_id')}` in `{summary.get('child_run_dir')}`", "",
              "## Counters", "",
              "| counter | value |", "|---|---|"]
    lines += [f"| {key} | {'' if value is None else value} |" for key, value in counts.items()]
    lines += ["", f"accounting checks passed: {summary.get('accounting_ok')} "
                  f"({summary.get('accounting_checks')})",
              f"stream end: {summary.get('stream_end_reason')}, drain end: {summary.get('drain_end_reason')}",
              "", "## Source pace and losses", "",
              "Frames the source could not present are a measured result of this machine, not a "
              "protocol failure. The protocol only requires that they are counted: "
              "`frame_accounting_reconciles` must be true before the run is called complete.", "",
              "| measure | value |", "|---|---|"]
    lines += [f"| {key} | {'' if value is None else value} |" for key, value in pace.items()]
    lines += ["", "## Non-model stage cost per job (milliseconds)", "",
              "| stage | jobs | p50 | p95 | min | max |", "|---|---|---|---|---|---|"]
    for name, dist in (summary.get("stage_distributions") or {}).items():
        values = ["" if dist[k] is None else f"{dist[k] * 1000:.3f}" for k in ("p50", "p95", "min", "max")]
        lines.append(f"| {name} | {dist['n']} | " + " | ".join(values) + " |")
    lines += ["", RESIDUAL_NOTE, "",
              MOCK_PREPROCESS_LIMIT[0].upper() + MOCK_PREPROCESS_LIMIT[1:] + ".", "",
              "## Input integrity", "", "| check | value |", "|---|---|"]
    for key, value in (summary.get("input_integrity") or {}).items():
        lines.append(f"| {key} | {'' if value is None else value} |")
    lines += ["", "## Unavailable metrics", ""]
    reasons = summary.get("unavailable_metrics_and_reasons") or {}
    lines += ([f"* `{field}`: {why}" for field, why in sorted(reasons.items())]
              or ["* none recorded"])
    artifacts = ", ".join(f"`{name}`" for name in summary.get("child_artifacts") or []) or "none found"
    lines += ["", "## Child evidence preserved", "",
              f"* `{summary.get('child_run_dir')}`: {artifacts}",
              "* parent child log: `child.log`; plan and generated manifest: `plan.json`, "
              "`stream_manifest.json`", ""]
    (out_dir / "report.md").write_text("\n".join(lines))


# ---- execution -------------------------------------------------------------------------------

def check_out_dir(out_dir):
    """Generated frames, manifests and child evidence belong in the ignored results/ tree."""
    out_dir = Path(out_dir).expanduser().resolve()
    inside_repo = out_dir == REPO or REPO in out_dir.parents
    if inside_repo and RESULTS not in out_dir.parents and out_dir != RESULTS:
        raise UsageError(f"--out-dir {out_dir} is inside the repository but not under {RESULTS} "
                         f"(generated frames and child evidence must stay in the ignored results/ tree)")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise UsageError(f"--out-dir {out_dir} already exists and is not empty; "
                         f"give a new folder (an existing run is never overwritten or reset)")
    return out_dir


def execute(plan, out_dir, child_runner):
    """Write the manifest, run the child once, read its evidence and keep everything."""
    stream = plan["stream"]
    manifest = build_stream_manifest(plan["frame"], stream["stream_id"], stream["fps"],
                                     stream["frames"], stream["frame_path"])
    Path(stream["manifest_path"]).write_text(json.dumps(manifest))
    env = dict(os.environ)
    env.update(plan["env"])
    child = child_runner(plan["command"], env, out_dir / "child.log", plan["child_timeout_s"])
    before = plan.get("results_before") or []
    run_dir, discovery_error = discover_child(RESULTS, before, plan["marker"])
    result = {"tool": plan["tool"], "plan": plan, "child_process": child,
              "stream_manifest_sha256": sha256_file(stream["manifest_path"]),
              "status": "completed", "failure": None, "child_summary": None,
              "base05_criterion": None}
    stray = ""
    if child.get("child_still_running") or child.get("descendants_still_running"):
        left = ("the child process" if child.get("child_still_running")
                else f"a descendant in its process group {child.get('process_group')}")
        stray = (f" WARNING: {left} is still running after the full stop escalation "
                 f"({'; '.join(child.get('escalation') or [])})")
    if discovery_error:
        result.update(status="failed",
                      failure=f"child run folder not identified: {discovery_error}{stray}")
        return result
    summary = summarize_child(run_dir, plan)
    result["child_summary"] = summary
    result["base05_criterion"] = assess_criterion(plan, summary, child)
    if child["status"] != "completed":
        result.update(status={"interrupted": "canceled_by_user"}.get(child["status"], child["status"]),
                      failure=f"{child['detail']}{stray}")
    elif child["returncode"] != 0 or summary.get("child_status") != "completed":
        result.update(status="child_incomplete",
                      failure=f"run.py baseline exited {child['returncode']}, child status "
                              f"{summary.get('child_status')}: {summary.get('termination_reason')}{stray}")
    return result


def main(argv=None, child_runner=default_child_runner):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="an existing JPEG to repeat as every replay frame")
    source.add_argument("--synthetic", action="store_true",
                        help="generate a deterministic synthetic test-pattern JPEG instead")
    parser.add_argument("--duration", type=float, default=BASE05_DURATION_S,
                        help=f"source seconds to replay (default: {BASE05_DURATION_S:g}; a shorter value "
                             f"is an explicitly incomplete smoke check)")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help=f"source FPS (default: {DEFAULT_FPS:g})")
    parser.add_argument("--speed", type=float, default=BASE05_SPEED,
                        help="replay speed; anything but 1 is labelled non_1x and fails the criterion")
    parser.add_argument("--mock-delay", type=float, default=0.0,
                        help="seconds the mock VLM pretends to take per job (default: 0)")
    parser.add_argument("--synthetic-size", default="800x600", help="synthetic frame size (default: 800x600)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="frozen B0 config (read, never changed)")
    parser.add_argument("--out-dir", help="output folder (default: results/charpipe_<stream>_<timestamp>)")
    parser.add_argument("--python", default=sys.executable, help="interpreter for the child run.py")
    parser.add_argument("--timeout", type=float,
                        help="bound on the child run in seconds (default: expected wall + 600)")
    parser.add_argument("--pace-tolerance", type=float,
                        help="OPTIONAL team-declared source-loss fraction (0-1) to compare the measured "
                             "pacing against. There is no spec-required loss tolerance; this is only "
                             "recorded and reported, and it never changes the protocol verdict.")
    parser.add_argument("--note", help="free-text purpose, stored in the plan and the report")
    parser.add_argument("--thermal-c", type=float, default=CHAR_THERMAL_DEFAULTS["thermal_c"],
                        help=f"parent thermal abort threshold in C "
                             f"(default: {CHAR_THERMAL_DEFAULTS['thermal_c']:g})")
    parser.add_argument("--thermal-hold-s", type=float, default=CHAR_THERMAL_DEFAULTS["thermal_hold_s"],
                        help=f"seconds above --thermal-c before abort "
                             f"(default: {CHAR_THERMAL_DEFAULTS['thermal_hold_s']:g})")
    parser.add_argument("--start-max-c", type=float, default=CHAR_THERMAL_DEFAULTS["start_max_c"],
                        help=f"refuse --run if the board is already this hot "
                             f"(default: {CHAR_THERMAL_DEFAULTS['start_max_c']:g})")
    parser.add_argument("--no-abort-on-throttle", action="store_true",
                        help="do not stop when the Pi soft-temp throttle bit is set")
    parser.add_argument("--run", action="store_true",
                        help="actually generate the manifest and run the child (default: plan only)")
    args = parser.parse_args(argv)

    try:
        fps = positive("--fps", args.fps)
        duration = positive("--duration", args.duration)
        speed = positive("--speed", args.speed)
        if args.mock_delay < 0 or args.mock_delay != args.mock_delay:
            raise UsageError(f"--mock-delay must be zero or a positive number, got {args.mock_delay!r}")
        if args.pace_tolerance is not None and not 0 <= args.pace_tolerance <= 1:
            raise UsageError(f"--pace-tolerance is a source-loss fraction between 0 and 1, "
                             f"got {args.pace_tolerance!r}")
        config_path = Path(args.config).expanduser()
        if not config_path.exists():
            raise UsageError(f"--config {config_path} does not exist")
        interval_s, config_facts = load_b0_interval(config_path)

        stem = "synthetic" if args.synthetic else SAFE_NAME.sub("_", Path(args.image).stem)[:40]
        default_out = RESULTS / f"charpipe_{stem or 'frame'}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
        out_dir = check_out_dir(args.out_dir or default_out)
        if args.synthetic:
            match = re.match(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$", args.synthetic_size)
            if not match or int(match.group(1)) <= 0 or int(match.group(2)) <= 0:
                raise UsageError(f"--synthetic-size {args.synthetic_size!r} is not WIDTHxHEIGHT with "
                                 f"positive values")
            synthetic_size = (int(match.group(1)), int(match.group(2)))
            frame_path, data_root = "frames/synthetic_pattern.jpg", out_dir
            frame = {"path": str(out_dir / frame_path), "origin": "synthetic test pattern (generated with --run)",
                     "bytes": None, "sha256": None, "width": synthetic_size[0], "height": synthetic_size[1],
                     "format": "JPEG"}
        else:
            synthetic_size = None
            frame = image_info(args.image)
            data_root, frame_path = Path(frame["path"]).parent, Path(frame["path"]).name
        plan = build_plan(frame, frame_path, data_root, out_dir, fps, duration, speed, args.mock_delay,
                          interval_s, config_facts, args.python, 0.0, args.note, args.pace_tolerance,
                          thermal_c=args.thermal_c, thermal_hold_s=args.thermal_hold_s)
        plan["child_timeout_s"] = (args.timeout if args.timeout is not None
                                   else plan["replay"]["wall_seconds_expected"] + 600)
        if plan["child_timeout_s"] <= 0:
            raise UsageError(f"--timeout must be positive, got {args.timeout!r}")
        plan["thermal_guard"] = {
            "thermal_c": args.thermal_c, "thermal_hold_s": args.thermal_hold_s,
            "start_max_c": args.start_max_c,
            "abort_on_throttle": not args.no_abort_on_throttle,
        }
    except UsageError as exc:
        sys.exit(f"characterize_pipeline: {exc}")

    if not args.run:
        print("PLAN ONLY (nothing written, nothing run). Add --run to execute.\n")
        print(f"frame      {frame['path']} {frame['width']}x{frame['height']}"
              + (f" sha256 {frame['sha256'][:12]}" if frame["sha256"] else " [generated with --run]"))
        print(f"stream     {plan['stream']['stream_id']}: {plan['stream']['frames']} frames, "
              f"{plan['stream']['source_seconds']:g} s source at {plan['stream']['fps']:g} FPS, "
              f"last t {plan['stream']['last_frame_t']}")
        print(f"replay     {plan['replay']['speed_label']}, expected wall "
              f"{plan['replay']['wall_seconds_expected']:g} s, mock delay "
              f"{plan['replay']['mock_vlm_delay_s']:g} s/job")
        print(f"jobs       {plan['replay']['expected_description_jobs']} description jobs every "
              f"{plan['replay']['description_interval_seconds']:g} s")
        print(f"protocol   full 1800 s of source clock at 1x: "
              f"{plan['base05_criterion']['planned_status']}")
        for reason in plan["base05_criterion"]["shortfall"]:
            print(f"             - {reason}")
        print(f"             - this verdict is about the source clock and the accounting only; how "
              f"many frames")
        print(f"               the source manages to present is reported separately as pace_outcome")
        if plan["pace_tolerance"] is not None:
            print(f"pace tol   {plan['pace_tolerance']:.4g} source-loss fraction (team-declared "
                  f"reporting threshold, not a spec minimum)")
        print(f"out dir    {out_dir}  [created only with --run]")
        print(f"data root  {plan['env']['EDGELOG_DATA_ROOT']} (frame path in the manifest: {frame_path})")
        print(f"\ncommand (bound to {plan['child_timeout_s']:g} s):\n  " + shlex.join(plan["command"]))
        print("\nLimits of this measurement:")
        for claim in plan["limits_and_claims"]:
            print(f"  - {claim}")
        return 0

    cool = preflight_board_cool_enough(args.start_max_c)
    if not cool["ok"]:
        sys.exit(f"characterize_pipeline: thermal preflight blocked --run: {cool['reason']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        generated = write_synthetic_frame(out_dir / frame_path, *synthetic_size)
        plan["frame"] = generated
        plan["stream"]["frame_sha256"] = generated["sha256"]
        plan["stream"]["width"], plan["stream"]["height"] = generated["width"], generated["height"]
    plan["results_before"] = sorted(inventory(RESULTS))
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2))
    (out_dir / "thermal_preflight.json").write_text(json.dumps(cool, indent=2))
    print(f"running: {shlex.join(plan['command'])}", flush=True)
    base = {"tool": plan["tool"], "plan": plan, "child_process": None, "child_summary": None,
            "base05_criterion": None}
    guard = plan["thermal_guard"]

    def guarded_child_runner(command, env, log_path, timeout_s, log=print):
        return child_runner(command, env, log_path, timeout_s, log=log, thermal_guard=guard)

    try:
        result = execute(plan, out_dir, guarded_child_runner)
    except KeyboardInterrupt:
        # Interrupted outside the child (writing the manifest, reading evidence): no completion claim.
        parent_error = {"error": "KeyboardInterrupt", "where": "parent, outside the child run",
                        "detail": "interrupted by the user; whatever was written is kept"}
        result = dict(base, status="canceled_by_user", failure=parent_error["detail"],
                      parent_error=parent_error)
        print(f"INTERRUPTED: {parent_error['detail']}", flush=True)
    except Exception as exc:                 # keep whatever evidence exists and say what broke
        parent_error = {"error": f"{type(exc).__name__}: {exc}", "where": "parent",
                        "traceback": traceback.format_exc(limit=8)}
        result = dict(base, status="error", failure=parent_error["error"], parent_error=parent_error)
        print(f"PARENT ERROR: {parent_error['error']}; artifacts kept in {out_dir}", flush=True)
    if result.get("parent_error"):
        (out_dir / "parent_error.json").write_text(json.dumps(
            dict(result["parent_error"],
                 when=datetime.datetime.now().astimezone().isoformat(timespec="seconds")), indent=2))
    write_outputs(out_dir, plan, result)
    criterion = result.get("base05_criterion") or {}
    pace_outcome = (result.get("child_summary") or {}).get("pace_outcome") or {}
    print(f"\n{result['status'].upper()}")
    print(f"BASE-05 protocol (full 1800 s of source clock at 1x, completed and reconciled): "
          f"{criterion.get('status', 'not_assessed')}")
    print(f"source pace outcome (separate): {pace_outcome.get('status', 'unknown')}"
          + (f" - {pace_outcome['statement']}" if pace_outcome.get("statement") else ""))
    if result.get("failure"):
        print(f"reason: {result['failure']}")
    print(f"evidence: {out_dir}/results.json, stage_costs.csv, report.md")
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
