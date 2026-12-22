#!/usr/bin/env python3
"""BASE-04 diagnostic: how full-frame size changes the measured per-request VLM cost.

    python scripts/characterize_resolution.py --image <frame.jpg>            # plan only (default)
    python scripts/characterize_resolution.py --image <frame.jpg> --run      # prepare and measure

For every declared resolution this prepares one whole-field-of-view copy of a single real frame and
then calls the existing `python run.py smoke` CLI once per repetition, reading the child run's own
saved evidence (run_manifest.json, summary.json, verification.json, telemetry) instead of timing
anything itself.

Field of view is preserved, never silently cropped or stretched:
  * fit-and-pad - one scale factor for both axes (min(W/w, H/h)), the scaled frame centred on a
    canvas of exactly the requested size, the remainder filled with the declared padding colour.
    Resampler, JPEG quality, padding colour and the resulting pixel geometry are recorded.
  * native - when the requested size equals the source size, the original JPEG bytes are copied
    byte for byte; the reference image is never re-encoded.

What this measures, and what it does not:
  * Measured, from the child run only: actual n_img_tokens, encoder, image-token prefill, remaining
    text prefill, decode, generated tokens, end-to-end HTTP latency, and whatever memory/thermal
    fields that run really recorded. Anything the child did not report stays empty with a reason;
    token counts are never inferred from the pixel count.
  * NOT measured: the natural answer. `--max-tokens 16` caps decode, so the decode and end-to-end
    columns are prefill plus a truncated 16-token decode, not the time to a complete record.
  * This is NOT the native-resolution B0 benchmark, not an accuracy, recall or quality result, not a
    Gate B signoff and not a real-time claim. The official B0 config stays frozen and untouched.
  * The cache repeat check is deliberately skipped (`--no-cache-check`), so a run here cannot carry
    the complete six-check cache-off proof; the child reports it as not run.

Stopping is part of the contract. Each child runs in its own session with an outer time bound, so
Ctrl-C, a timeout or a fault stops that child and its descendants (SIGINT, then terminate, then kill,
each with a bounded wait) and never anything else on the machine. The CSV, JSON and report are
rewritten after every completed repetition, so an interruption late in a long matrix keeps the points
already measured and ends with an explicit `canceled_by_user` / `stopped_on_failure` / `error` status
and `not_run` rows for the rest. No file here ever claims a completion that did not happen.

Nothing is written, downloaded or inferred without `--run`. Image artifacts are written only under
an ignored results/ folder, never into a tracked part of the repository.
"""
import argparse
import csv
import datetime
import hashlib
import json
import platform
import re
import shlex
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from characterize_child import (CHAR_THERMAL_DEFAULTS, dict_rows, discover_child, finite,  # noqa: E402
                                inventory, preflight_board_cool_enough, read_json_object, run_child,
                                sha256_file)

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
DEFAULT_RESOLUTIONS = "320x240,640x480,800x600"
DEFAULT_MAX_TOKENS = 16
# Outer bound per child run. run.py smoke has its own watchdogs (--ready-timeout 900 s,
# --request-timeout 3600 s); this only catches a child that is stuck beyond all of them, so it is
# deliberately larger than their sum rather than a guess at how slow the Pi is.
DEFAULT_CHILD_TIMEOUT_S = 5400.0
RESOLUTION_RE = re.compile(r"^\s*(\d+)\s*[xX*]\s*(\d+)\s*$")
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")
# Pillow resampling filters by name; the chosen one is recorded with every prepared image.
RESAMPLERS = ("lanczos", "bicubic", "bilinear", "hamming", "box", "nearest")
TRUNCATION_NOTE = ("max_tokens=%d caps decode: decode_s and http_latency_s are prefill plus a "
                   "truncated decode, not the latency of a complete answer")


class UsageError(Exception):
    """Bad input from the command line; reported as a plain message, never a traceback."""


# ---- small helpers ---------------------------------------------------------------------------

def git_commit(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def pillow_version():
    try:
        import PIL
        return PIL.__version__
    except ImportError as exc:
        raise UsageError(f"Pillow is required to prepare resized frames ({exc}); "
                         f"install requirements-host.txt (Pillow==11.1.0)") from exc


def parse_resolutions(text):
    """"320x240,640x480" -> [(320, 240), (640, 480)]; duplicates and non-positive sizes are refused."""
    sizes = []
    for item in str(text).split(","):
        if not item.strip():
            continue
        match = RESOLUTION_RE.match(item)
        if not match:
            raise UsageError(f"resolution {item.strip()!r} is not WIDTHxHEIGHT (e.g. 640x480)")
        w, h = int(match.group(1)), int(match.group(2))
        if w <= 0 or h <= 0:
            raise UsageError(f"resolution {item.strip()!r} must have positive width and height")
        if (w, h) in sizes:
            raise UsageError(f"resolution {w}x{h} is listed twice; each resolution is measured once "
                             f"with --repeats repetitions")
        sizes.append((w, h))
    if not sizes:
        raise UsageError("--resolutions is empty; give at least one WIDTHxHEIGHT")
    return sizes


def parse_colour(text):
    """"R,G,B" -> (r, g, b) with each channel in 0..255."""
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 3:
        raise UsageError(f"--pad-colour {text!r} must be three comma-separated channels, e.g. 0,0,0")
    try:
        channels = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise UsageError(f"--pad-colour {text!r} must be three integers (0-255)") from exc
    if not all(0 <= c <= 255 for c in channels):
        raise UsageError(f"--pad-colour {text!r} channels must be between 0 and 255")
    return channels


def source_image_info(path):
    """Verified facts about the input frame: it exists, decodes, and these are its real bytes/pixels."""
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
    version = pillow_version()
    from PIL import Image
    try:
        with Image.open(path) as img:
            img.load()                      # full decode: a truncated scan fails here, not on open()
            size, fmt, mode = img.size, img.format, img.mode
    except Exception as exc:                # untrusted bytes: Pillow raises several unrelated types
        raise UsageError(f"--image {path} does not decode as an image ({type(exc).__name__}: {exc})") from exc
    return {"path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "width": size[0], "height": size[1], "format": fmt, "mode": mode, "pillow": version}


# ---- geometry --------------------------------------------------------------------------------

def plan_geometry(src_w, src_h, width, height):
    """Fit-and-pad transform from (src_w, src_h) to exactly (width, height), keeping the whole frame.

    One scale factor is applied to both axes, so nothing is stretched; the scaled frame is centred and
    the unused canvas is padding, so nothing is cropped.
    """
    if (width, height) == (src_w, src_h):
        return {"policy": "native_copy_exact_bytes", "scale": 1.0, "scaled_width": src_w,
                "scaled_height": src_h, "pad_left": 0, "pad_right": 0, "pad_top": 0, "pad_bottom": 0,
                "pad_pixels": 0, "aspect_preserved": True, "cropped": False, "stretched": False,
                "upscaled": False, "reencoded": False}
    scale = min(width / src_w, height / src_h)
    scaled_w = min(width, max(1, round(src_w * scale)))
    scaled_h = min(height, max(1, round(src_h * scale)))
    pad_left, pad_top = (width - scaled_w) // 2, (height - scaled_h) // 2
    return {"policy": "fit_and_pad", "scale": round(scale, 6), "scaled_width": scaled_w,
            "scaled_height": scaled_h, "pad_left": pad_left, "pad_right": width - scaled_w - pad_left,
            "pad_top": pad_top, "pad_bottom": height - scaled_h - pad_top,
            "pad_pixels": width * height - scaled_w * scaled_h, "aspect_preserved": True,
            "cropped": False, "stretched": False, "upscaled": scale > 1.0, "reencoded": True}


def prepare_image(source, geom, target, width, height, resampler, quality, pad_colour):
    """Write the prepared frame for one resolution and report what was actually produced."""
    if geom["policy"] == "native_copy_exact_bytes":
        shutil.copyfile(source["path"], target)     # the reference frame is never re-encoded
        encoding = {"method": "copied original bytes", "jpeg_quality": None, "resampler": None,
                    "pad_colour": None}
    else:
        from PIL import Image
        with Image.open(source["path"]) as img:
            frame = img.convert("RGB")
        scaled = frame.resize((geom["scaled_width"], geom["scaled_height"]),
                              getattr(Image.Resampling, resampler.upper()))
        canvas = Image.new("RGB", (width, height), tuple(pad_colour))
        canvas.paste(scaled, (geom["pad_left"], geom["pad_top"]))
        canvas.save(target, format="JPEG", quality=quality, subsampling="4:2:0", optimize=False,
                    progressive=False)
        encoding = {"method": f"Pillow resize + pad, JPEG q{quality}", "jpeg_quality": quality,
                    "resampler": resampler, "pad_colour": list(pad_colour)}
    from PIL import Image
    with Image.open(target) as written:
        written.load()
        actual_w, actual_h = written.size
    data_sha = sha256_file(target)
    return {"path": str(target), "bytes": Path(target).stat().st_size, "sha256": data_sha,
            "actual_width": actual_w, "actual_height": actual_h,
            "dimensions_as_requested": (actual_w, actual_h) == (width, height),
            "identical_to_source": data_sha == source["sha256"], "encoding": encoding}


# ---- plan ------------------------------------------------------------------------------------

def smoke_command(python_bin, image_path, max_tokens, marker, passthrough):
    """The exact `run.py smoke` command for one repetition: one people image, nothing else changed."""
    cmd = [str(python_bin), str(REPO / "run.py"), "smoke",
           "--describe-images",                     # flag with no paths = no describe image
           "--people-images", str(image_path),
           "--no-cache-check",
           "--max-tokens", str(max_tokens),
           "--note", marker]
    for flag, value in passthrough:
        if value:
            cmd += [flag, str(value)]
    return cmd


def build_plan(source, sizes, repeats, max_tokens, out_dir, resampler, quality, pad_colour,
               python_bin, passthrough, note=None, timeout_s=DEFAULT_CHILD_TIMEOUT_S):
    """Everything the run would do, as data: geometry, artifacts, commands and declared limits."""
    steps, resolutions = [], []
    for width, height in sizes:
        geom = plan_geometry(source["width"], source["height"], width, height)
        name = f"{width}x{height}"
        image_path = out_dir / "images" / f"frame_{name}.jpg"
        resolutions.append({"resolution": name, "requested_width": width, "requested_height": height,
                            "geometry": geom, "image_path": str(image_path),
                            "megapixels": round(width * height / 1e6, 4)})
        for repeat in range(1, repeats + 1):
            step_id = f"{name}_r{repeat}"
            marker = f"BASE-04 characterization {out_dir.name} step={step_id}"
            steps.append({"step_id": step_id, "resolution": name, "repeat": repeat,
                          "image_path": str(image_path), "marker": marker, "timeout_s": timeout_s,
                          "command": smoke_command(python_bin, image_path, max_tokens, marker, passthrough)})
    return {
        "tool": "scripts/characterize_resolution.py",
        "task": "BASE-04 full-frame resolution characterization (diagnostic)",
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": note,
        "code_commit": git_commit(REPO),
        "host": {"hostname": platform.node(), "machine": platform.machine(),
                 "os": f"{platform.system()} {platform.release()}", "python": platform.python_version()},
        "source_image": source,
        "field_of_view_policy": {
            "name": "fit_and_pad",
            "description": "one scale factor for both axes, frame centred, remainder padded; the whole "
                           "field of view is kept and nothing is cropped or stretched",
            "resampler": resampler, "jpeg_quality": quality, "pad_colour": list(pad_colour),
            "native_resolution": "the original JPEG bytes are copied unchanged, never re-encoded",
            "padding_caveat": "padding adds pixels that were not in the scene; image tokens scale with "
                              "the padded canvas, not with the scene content",
        },
        "pillow_version": source["pillow"],
        "out_dir": str(out_dir),
        "repeats": repeats,
        "max_tokens": max_tokens,
        "python": str(python_bin),
        "child_timeout_s": timeout_s,
        "child_cli": "python run.py smoke (unchanged): one people image, no describe image, "
                     "--no-cache-check, thinking/sampling/cache-off flags unchanged",
        "passthrough": {flag: str(value) for flag, value in passthrough if value},
        "resolutions": resolutions,
        "steps": steps,
        "limits_and_claims": [
            TRUNCATION_NOTE % max_tokens,
            "diagnostic cost characterization only: no accuracy, recall, duplicate/false-record, "
            "attribute-quality or Gate B conclusion may be drawn from these runs",
            "not the native-resolution B0 benchmark; configs/b0_teacher.yaml is not used or changed here",
            "the cache repeat check is not run (--no-cache-check), so the complete six-check cache-off "
            "proof is not available from these child runs",
            "host runs are host diagnostics; only the Pi produces official latency/memory/power evidence",
        ],
    }


# ---- child runs ------------------------------------------------------------------------------

def unavailable(metrics, reasons, fields, why):
    """Record each field as explicitly unavailable (None plus a reason), never as a zero."""
    for field in ([fields] if isinstance(fields, str) else fields):
        metrics[field] = None
        reasons[field] = why


COUNT_FIELDS = ("n_img_tokens", "prompt_tokens", "prompt_n_processed", "cache_n_reused",
                "cached_tokens", "generated_tokens")
TIME_FIELDS = ("image_token_prefill_s", "text_prefill_s", "prefill_incl_image_encode_s", "decode_s",
               "prefill_tok_per_s", "decode_tok_per_s", "server_total_s")
SERVER_FIELDS = COUNT_FIELDS + TIME_FIELDS


def number_from(row, field, metrics, reasons):
    """A finite number from an untrusted artifact row, or None with the reason it is not usable."""
    raw = row.get(field)
    if raw is None:
        unavailable(metrics, reasons, field, "not reported by the server for this request")
        return
    value = finite(raw)
    if value is None:
        unavailable(metrics, reasons, field,
                    f"the child recorded {raw!r}, which is not a finite number; it is not a measurement")
        return
    metrics[field] = raw


def extract_metrics(run_dir):
    """Per-request cost for one child smoke run, read from the evidence that run actually saved.

    Every value comes from the child's own files, and none of those files is trusted to have the shape
    we expect: a non-object manifest, a `requests`/`latency` entry that is not a row, a missing field
    or a non-finite number all come back as None with the reason recorded, never as a zero and never
    as a traceback. A failed request keeps its elapsed-to-failure time in a separate field so it is
    not mistaken for an HTTP cost.
    """
    run_dir = Path(run_dir)
    reasons, metrics = {}, {}
    manifest, manifest_problem = read_json_object(run_dir / "run_manifest.json")
    summary, summary_problem = read_json_object(run_dir / "summary.json")
    verification, verification_problem = read_json_object(run_dir / "verification.json")

    metrics["child_run_id"] = manifest.get("run_id") or run_dir.name
    metrics["child_status"] = manifest.get("run_completion_status")
    # run.py writes "running" when it creates the folder and overwrites it when it finishes. Still
    # "running" means the child never got to finalize: say so, never read it as a completed run.
    metrics["child_manifest_finalized"] = metrics["child_status"] not in (None, "running")
    if not metrics["child_manifest_finalized"]:
        reasons["child_manifest_finalized"] = (
            f"the child's run_manifest.json was left at {metrics['child_status']!r}: it was stopped "
            f"before it could finalize, so its evidence is partial and it never reported completion")
    metrics["child_termination_reason"] = manifest.get("termination_reason")
    metrics["evidence_scope"] = manifest.get("evidence_scope")
    metrics["platform"] = manifest.get("platform")
    metrics["platform_runtime"] = manifest.get("platform_runtime")
    metrics["cache_repeat_check_run"] = verification.get("cache_repeat_check_run")
    metrics["request_error"] = None
    metrics["request_tag"] = None
    metrics["http_elapsed_to_failure_s"] = None
    metrics["artifact_problems"] = [p for p in (manifest_problem, summary_problem, verification_problem) if p]
    if manifest_problem:
        reasons["child_run_manifest"] = manifest_problem

    people = [r for r in dict_rows(summary.get("requests")) if str(r.get("prompt_id")) == "b0_people"]
    if summary_problem:
        unavailable(metrics, reasons, ("http_latency_s", "finish_reason", "server_ready_s"), summary_problem)
    elif not people:
        unavailable(metrics, reasons, ("http_latency_s", "finish_reason", "server_ready_s"),
                    "the child run recorded no usable b0_people request row in summary.json")
    else:
        request = people[0]
        metrics["request_tag"] = request.get("tag")
        metrics["request_error"] = request.get("error")
        metrics["finish_reason"] = request.get("finish_reason")
        metrics["server_ready_s"] = finite(summary.get("server_ready_after_s"))
        if metrics["server_ready_s"] is None:
            unavailable(metrics, reasons, "server_ready_s",
                        f"server_ready_after_s is {summary.get('server_ready_after_s')!r}, not a finite number")
        elapsed = finite(request.get("latency_s"))
        if request.get("error"):
            # Time to a failure is not the cost of a request: keep it, but never in the cost column.
            metrics["http_elapsed_to_failure_s"] = elapsed
            unavailable(metrics, reasons, "http_latency_s",
                        f"the request failed ({request['error']}); the recorded {elapsed} s is elapsed "
                        f"time to failure and is reported as http_elapsed_to_failure_s")
        elif elapsed is None:
            unavailable(metrics, reasons, "http_latency_s",
                        f"latency_s is {request.get('latency_s')!r}, not a finite number")
        else:
            metrics["http_latency_s"] = elapsed

    tag = metrics.get("request_tag")
    rows = dict_rows(verification.get("latency"))
    row = next((r for r in rows if r.get("tag") == tag), None) if tag else None
    if verification_problem or verification.get("latency") is None:
        why = verification_problem or ("the child run wrote no verification.json latency table "
                                       "(it stopped before verifying)")
        unavailable(metrics, reasons, SERVER_FIELDS + ("encoder_s",), why)
    elif row is None:
        why = (f"verification.json has no usable row for request {tag!r}" if tag
               else "the b0_people request was not identified in summary.json, so its verified "
                    "server timings cannot be matched")
        unavailable(metrics, reasons, SERVER_FIELDS + ("encoder_s",), why)
    else:
        for field in SERVER_FIELDS:
            number_from(row, field, metrics, reasons)
        # verify_run.py puts an explanation string here when the build has no stage-timing patch.
        encoder = finite(row.get("encoder_s"))
        if encoder is None:
            unavailable(metrics, reasons, "encoder_s",
                        str(row.get("encoder_s") or "encoder time not reported separately by llama-server"))
        else:
            metrics["encoder_s"] = row.get("encoder_s")

    telemetry = manifest.get("telemetry_summary")
    telemetry_fields = ("peak_server_rss_kb", "max_temp_c", "min_ext5v_v", "throttled_or_undervoltage")
    if isinstance(telemetry, dict):
        metrics["peak_server_rss_kb"] = telemetry.get("peak_server_rss_kb")
        metrics["max_temp_c"] = telemetry.get("max_temp_c")
        metrics["min_ext5v_v"] = telemetry.get("min_ext5v_v")
        metrics["throttled_or_undervoltage"] = telemetry.get("throttle_or_undervoltage_detected")
        for field in ("peak_server_rss_kb", "max_temp_c", "min_ext5v_v"):
            if metrics[field] is not None and finite(metrics[field]) is None:
                unavailable(metrics, reasons, field,
                            f"the telemetry summary recorded {metrics[field]!r}, not a finite number")
        # A peak RSS of exactly 0 kB across a run that loaded a model cannot be a measurement: the
        # sampler sums the RSS of the processes it matched, so 0 means it never saw the server. Read
        # defensively as unknown here; the sampler-side fix belongs to run.py/telemetry/metrics
        # (their owner's P3-10). Positive values and genuinely measured zeros elsewhere are untouched.
        if finite(metrics["peak_server_rss_kb"]) == 0:
            unavailable(metrics, reasons, "peak_server_rss_kb",
                        "the telemetry summary reports a peak server RSS of 0 kB, which means the "
                        "sampler never matched the llama-server process, not that it used no memory; "
                        "treated as unknown (see P3-10, owned by the harness author)")
    else:
        why = (manifest.get("telemetry") if isinstance(manifest.get("telemetry"), str)
               else "the child run collected no telemetry (not a Pi run, or telemetry disabled)")
        unavailable(metrics, reasons, telemetry_fields, why)
    metrics["unavailable_metrics_and_reasons"] = reasons
    return metrics


def run_step(step, out_dir, runner):
    """Run one repetition and return its row; never retries and never hides a failure.

    The row's status is `ok`, `failed` (the child or its request failed, or the run folder could not
    be identified) or `canceled` (the user interrupted the parent, so this point has no result).
    """
    log_path = out_dir / "child_logs" / f"{step['step_id']}.log"
    before = sorted(inventory(RESULTS))
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    child = runner(step["command"], log_path, step["timeout_s"])
    run_dir, discovery_problem = discover_child(RESULTS, before, step["marker"])
    row = {"step_id": step["step_id"], "resolution": step["resolution"], "repeat": step["repeat"],
           "started_at": started, "command": step["command"], "child_process": child,
           "child_exit_code": child.get("returncode"),
           "child_log": str(log_path.relative_to(out_dir)), "child_run_dir": None,
           "child_run_id": None, "status": "failed", "failure": None, "metrics": {}}
    interrupted = child.get("status") in ("interrupted", "thermal_stop")
    if run_dir is not None:
        row["child_run_dir"] = str(run_dir)
        metrics = extract_metrics(run_dir)
        row["metrics"] = metrics
        row["child_run_id"] = metrics.get("child_run_id")
    else:
        metrics = {}
        row["failure"] = f"child run folder not identified: {discovery_problem}"
    stop_note = ""
    if child.get("child_still_running") or child.get("descendants_still_running"):
        left = ("the child process" if child.get("child_still_running")
                else f"a descendant in its process group {child.get('process_group')}")
        stop_note = (f" WARNING: {left} did not die after the full stop escalation "
                     f"({'; '.join(child.get('escalation') or [])}); check for a stray llama-server")
    if interrupted:
        row["status"] = "canceled"
        row["failure"] = (f"canceled: {child.get('detail')}; this point has no result"
                          + (f" ({row['failure']})" if row["failure"] else "") + stop_note)
    elif row["failure"]:
        row["failure"] += stop_note
    elif child.get("status") == "timeout":
        row["failure"] = f"{child.get('detail')}{stop_note}"
    elif child.get("returncode") != 0:
        row["failure"] = (f"run.py smoke exited {child.get('returncode')} (child status "
                          f"{metrics.get('child_status')}: {metrics.get('child_termination_reason')})")
    elif metrics.get("child_manifest_finalized") is False:
        row["failure"] = (f"the child was stopped before finalizing its run manifest (still "
                          f"{metrics.get('child_status')!r}); its evidence is partial and it never "
                          f"reported completion{stop_note}")
    elif metrics.get("child_status") != "completed":
        row["failure"] = (f"child run status {metrics.get('child_status')}: "
                          f"{metrics.get('child_termination_reason')}")
    elif metrics.get("request_error"):
        row["failure"] = f"the b0_people request failed: {metrics['request_error']}"
    else:
        row["status"] = "ok"
    return row


def default_runner(command, log_path, timeout_s=DEFAULT_CHILD_TIMEOUT_S, thermal_guard=None):
    """Run one child command in its own session, so the parent can always stop exactly that child."""
    return run_child(command, log_path, timeout_s=timeout_s, cwd=REPO,
                     header=[f"bound: {'none' if timeout_s is None else f'{timeout_s:g} s'}"],
                     thermal_guard=thermal_guard)


# ---- reporting -------------------------------------------------------------------------------

CSV_COLUMNS = ["step_id", "resolution", "requested_width", "requested_height", "actual_width",
               "actual_height", "fov_policy", "repeat", "status", "child_run_id", "child_status",
               "n_img_tokens", "prompt_tokens", "prompt_n_processed", "cache_n_reused", "cached_tokens",
               "encoder_s", "image_token_prefill_s", "text_prefill_s", "prefill_incl_image_encode_s",
               "decode_s", "generated_tokens", "finish_reason", "http_latency_s",
               "http_elapsed_to_failure_s", "prefill_tok_per_s", "decode_tok_per_s", "server_ready_s",
               "peak_server_rss_kb", "max_temp_c", "throttled_or_undervoltage", "image_bytes",
               "image_sha256", "evidence_scope", "failure"]
METRIC_COLUMNS = ("n_img_tokens", "prompt_tokens", "prompt_n_processed", "cache_n_reused",
                  "cached_tokens", "encoder_s", "image_token_prefill_s", "text_prefill_s",
                  "prefill_incl_image_encode_s", "decode_s", "generated_tokens", "finish_reason",
                  "http_latency_s", "http_elapsed_to_failure_s", "prefill_tok_per_s",
                  "decode_tok_per_s", "server_ready_s", "peak_server_rss_kb", "max_temp_c",
                  "throttled_or_undervoltage")
# What the parent run as a whole ended as; only "completed" means every planned point has a result.
TERMINAL_STATUSES = {
    "running": "the sweep is still in progress (this is a checkpoint, not a final report)",
    "completed": "every planned repetition ran and produced a result",
    "stopped_on_failure": "a repetition failed; the sweep stopped there and the rest were not run",
    "canceled_by_user": "the user interrupted the sweep; the points already measured are kept",
    "error": "the parent itself failed; see parent_error.json",
}


def cell(value):
    """Unmeasured stays empty, never 0; a real 0 is kept."""
    return "" if value is None else value


def csv_rows(plan, rows, artifacts):
    out = []
    by_resolution = {r["resolution"]: r for r in plan["resolutions"]}
    for row in rows:
        res = by_resolution[row["resolution"]]
        art = artifacts.get(row["resolution"], {})
        m = row.get("metrics") or {}
        out.append({
            "step_id": row["step_id"], "resolution": row["resolution"],
            "requested_width": res["requested_width"], "requested_height": res["requested_height"],
            "actual_width": cell(art.get("actual_width")), "actual_height": cell(art.get("actual_height")),
            "fov_policy": res["geometry"]["policy"], "repeat": row["repeat"], "status": row["status"],
            "child_run_id": cell(row.get("child_run_id")), "child_status": cell(m.get("child_status")),
            "image_bytes": cell(art.get("bytes")), "image_sha256": cell(art.get("sha256")),
            "evidence_scope": cell(m.get("evidence_scope")), "failure": cell(row.get("failure")),
            **{k: cell(m.get(k)) for k in METRIC_COLUMNS},
        })
    return out


REPORT_COLUMNS = [("resolution", "resolution"), ("repeat", "rep"), ("status", "status"),
                  ("child_run_id", "child run id"), ("n_img_tokens", "img tokens"),
                  ("encoder_s", "encoder s"), ("image_token_prefill_s", "img prefill s"),
                  ("text_prefill_s", "text prefill s"), ("decode_s", "decode s"),
                  ("generated_tokens", "gen tok"), ("http_latency_s", "http s"),
                  ("peak_server_rss_kb", "peak RSS kB"), ("max_temp_c", "max C")]


def write_report(out_dir, plan, rows, artifacts, table, status):
    measured = sum(1 for r in rows if r["status"] == "ok")
    lines = ["# BASE-04 resolution characterization (diagnostic)", "",
             f"Generated {plan['generated_at']} by `{plan['tool']}`.",
             f"Terminal status: **{status}** - {TERMINAL_STATUSES.get(status, 'unknown state')}.",
             f"{measured} of {len(rows)} planned repetitions produced a result.", "",
             "## What these numbers are",  ""]
    lines += [f"* {claim}" for claim in plan["limits_and_claims"]]
    source = plan["source_image"]
    lines += ["", "## Input and transform", "",
              f"* Source frame: `{source['path']}` {source['width']}x{source['height']} "
              f"{source['format']}, {source['bytes']} bytes, sha256 `{source['sha256']}`",
              f"* Field of view: {plan['field_of_view_policy']['description']}",
              f"* Resampler `{plan['field_of_view_policy']['resampler']}`, JPEG quality "
              f"{plan['field_of_view_policy']['jpeg_quality']}, padding colour "
              f"{plan['field_of_view_policy']['pad_colour']}, Pillow {plan['pillow_version']}",
              f"* Native size: {plan['field_of_view_policy']['native_resolution']}", "",
              "| resolution | policy | scale | scaled | padding l/r/t/b | prepared bytes | sha256 |",
              "|---|---|---|---|---|---|---|"]
    for res in plan["resolutions"]:
        g, art = res["geometry"], artifacts.get(res["resolution"], {})
        lines.append(f"| {res['resolution']} | {g['policy']} | {g['scale']} | "
                     f"{g['scaled_width']}x{g['scaled_height']} | "
                     f"{g['pad_left']}/{g['pad_right']}/{g['pad_top']}/{g['pad_bottom']} | "
                     f"{art.get('bytes', 'not prepared')} | `{art.get('sha256', '-')}` |")
    lines += ["", "## Measured per-request cost", "",
              "| " + " | ".join(label for _, label in REPORT_COLUMNS) + " |",
              "|" + "---|" * len(REPORT_COLUMNS)]
    for row in table:
        lines.append("| " + " | ".join(str(row[key]) if row[key] != "" else "-"
                                       for key, _ in REPORT_COLUMNS) + " |")
    stopped = [r for r in rows if r["status"] != "ok"]
    lines += ["", "## Canceled, failed and not-run points", ""]
    lines += ([f"* `{r['step_id']}` {r['status']}: {r.get('failure') or 'not run'} "
               f"(child {r.get('child_run_id') or 'none'}, log `{r.get('child_log') or 'none'}`)"
               for r in stopped]
              or ["* none: every planned repetition completed"])
    escalations = [(r["step_id"], (r.get("child_process") or {}).get("escalation"))
                   for r in rows if (r.get("child_process") or {}).get("escalation")]
    if escalations:
        lines += ["", "## Child stop escalation", ""]
        lines += [f"* `{step_id}`: {'; '.join(steps)}" for step_id, steps in escalations]
    stray = [r["step_id"] for r in rows
             if (r.get("child_process") or {}).get("child_still_running")
             or (r.get("child_process") or {}).get("descendants_still_running")]
    if stray:
        lines += ["", f"**WARNING:** the child of {', '.join(stray)}, or a descendant in its process "
                      f"group, was still running after the full stop escalation. Check for a stray "
                      f"`llama-server` before the next run.", ""]
    reasons = {}
    for row in rows:
        reasons.update((row.get("metrics") or {}).get("unavailable_metrics_and_reasons") or {})
    lines += ["", "## Unavailable metrics", ""]
    lines += ([f"* `{field}`: {why}" for field, why in sorted(reasons.items())]
              or ["* none: every column above was reported by the child runs"])
    lines += ["", "## Child evidence", ""]
    lines += [f"* `{r['step_id']}` -> `{r.get('child_run_dir') or 'no run folder'}`" for r in rows]
    lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines))


def write_outputs(out_dir, plan, rows, artifacts, status, parent_error=None):
    """Write results.csv, results.json and report.md for the current state of the sweep.

    Called after every completed point as well as at the end, so an interrupted or failed run still
    leaves the measurements it did take, with a terminal status that never claims completion.
    """
    table = csv_rows(plan, rows, artifacts)
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(table)
    (out_dir / "results.json").write_text(json.dumps(
        {"plan": plan, "status": status, "status_meaning": TERMINAL_STATUSES.get(status),
         "written_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
         "repetitions_with_a_result": sum(1 for r in rows if r["status"] == "ok"),
         "repetitions_planned": len(plan["steps"]), "parent_error": parent_error,
         "prepared_images": artifacts, "steps": rows}, indent=2))
    write_report(out_dir, plan, rows, artifacts, table, status)
    return table


# ---- execution -------------------------------------------------------------------------------

def check_out_dir(out_dir):
    """Image artifacts belong in an ignored results/ folder, never in a tracked part of the repo."""
    out_dir = Path(out_dir).expanduser().resolve()
    inside_repo = out_dir == REPO or REPO in out_dir.parents
    if inside_repo and RESULTS not in out_dir.parents and out_dir != RESULTS:
        raise UsageError(f"--out-dir {out_dir} is inside the repository but not under {RESULTS} "
                         f"(prepared frames and child evidence must stay in the ignored results/ tree)")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise UsageError(f"--out-dir {out_dir} already exists and is not empty; "
                         f"give a new folder (an existing run is never overwritten)")
    return out_dir


def not_run_row(step, reason):
    """A planned point that has no result; every metric cell stays empty."""
    return {"step_id": step["step_id"], "resolution": step["resolution"], "repeat": step["repeat"],
            "status": "not_run", "failure": reason, "command": step["command"], "child_log": None,
            "child_run_dir": None, "child_run_id": None, "child_process": None, "metrics": {}}


def execute(plan, out_dir, runner, checkpoint=None):
    """Prepare the images, run every step in order, and leave a usable report whatever happens.

    Returns (rows, artifacts, status, parent_error). The sweep stops at the first failed or canceled
    point; the remaining points are recorded as `not_run`. After every point the caller's `checkpoint`
    writes the current CSV/JSON/report, so a stop late in a long matrix never loses the earlier
    measurements, and the files never claim a completion that did not happen.
    """
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "child_logs").mkdir(parents=True, exist_ok=True)
    source = plan["source_image"]
    artifacts, rows, status, parent_error = {}, [], "running", None
    checkpoint = checkpoint or (lambda *args: None)

    def pending(from_index, reason):
        return [not_run_row(step, reason) for step in plan["steps"][from_index:]]

    try:
        for res in plan["resolutions"]:
            artifacts[res["resolution"]] = prepare_image(
                source, res["geometry"], Path(res["image_path"]), res["requested_width"],
                res["requested_height"], plan["field_of_view_policy"]["resampler"],
                plan["field_of_view_policy"]["jpeg_quality"], plan["field_of_view_policy"]["pad_colour"])
        checkpoint(pending(0, "not run yet: the sweep has not reached this point"), artifacts, "running")
        for i, step in enumerate(plan["steps"]):
            print(f"[{step['step_id']}] {shlex.join(step['command'])}", flush=True)
            row = run_step(step, out_dir, runner)
            rows.append(row)
            print(f"[{step['step_id']}] {row['status']}"
                  + (f": {row['failure']}" if row["failure"] else ""), flush=True)
            if row["status"] == "ok":
                checkpoint(rows + pending(i + 1, "not run yet: the sweep has not reached this point"),
                           artifacts, "running")
                continue
            status = "canceled_by_user" if row["status"] == "canceled" else "stopped_on_failure"
            reason = (f"not run: the sweep was {'canceled' if row['status'] == 'canceled' else 'stopped'} "
                      f"after {step['step_id']} {row['status']}")
            rows += pending(i + 1, reason)
            break
        else:
            status = "completed"
    except KeyboardInterrupt:
        # Between children (preparing a frame, writing a checkpoint): no child is running to stop.
        status = "canceled_by_user"
        parent_error = {"error": "KeyboardInterrupt", "where": "parent, between child runs",
                        "detail": "interrupted by the user; the points already measured are kept"}
        rows += pending(len(rows), "not run: the user interrupted the sweep")
        print(f"INTERRUPTED: {parent_error['detail']}", flush=True)
    except Exception as exc:
        status = "error"
        parent_error = {"error": f"{type(exc).__name__}: {exc}", "where": "parent",
                        "traceback": traceback.format_exc(limit=8)}
        rows += pending(len(rows), f"not run: the parent failed with {type(exc).__name__}")
        print(f"PARENT ERROR: {parent_error['error']}", flush=True)
    return rows, artifacts, status, parent_error


def main(argv=None, runner=default_runner):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, help="one real frame to characterize (JPEG)")
    parser.add_argument("--resolutions", default=DEFAULT_RESOLUTIONS,
                        help=f"comma-separated WIDTHxHEIGHT list (default: {DEFAULT_RESOLUTIONS})")
    parser.add_argument("--repeats", type=int, default=1, help="repetitions per resolution (default: 1)")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                        help=f"output cap for each child request (default: {DEFAULT_MAX_TOKENS}). This "
                             f"measures prefill plus a truncated decode, never a complete answer.")
    parser.add_argument("--resampler", choices=RESAMPLERS, default="lanczos")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--pad-colour", "--pad-color", dest="pad_colour", default="0,0,0")
    parser.add_argument("--out-dir", help="output folder (default: results/charres_<image>_<timestamp>)")
    parser.add_argument("--python", default=sys.executable, help="interpreter for the child run.py")
    parser.add_argument("--child-timeout", type=float, default=DEFAULT_CHILD_TIMEOUT_S,
                        help=f"outer bound in seconds on one child run (default: "
                             f"{DEFAULT_CHILD_TIMEOUT_S:g}, larger than run.py smoke's own ready and "
                             f"request watchdogs combined). Use 0 for no bound.")
    parser.add_argument("--platform")
    parser.add_argument("--backend")
    parser.add_argument("--server-bin")
    parser.add_argument("--model-dir")
    parser.add_argument("--port")
    parser.add_argument("--note", help="free-text purpose, stored in the plan and the report")
    parser.add_argument("--thermal-c", type=float, default=CHAR_THERMAL_DEFAULTS["thermal_c"],
                        help=f"parent+child thermal abort threshold in C "
                             f"(default: {CHAR_THERMAL_DEFAULTS['thermal_c']:g}; B0 config stays 85)")
    parser.add_argument("--thermal-hold-s", type=float, default=CHAR_THERMAL_DEFAULTS["thermal_hold_s"],
                        help=f"seconds above --thermal-c before abort "
                             f"(default: {CHAR_THERMAL_DEFAULTS['thermal_hold_s']:g})")
    parser.add_argument("--start-max-c", type=float, default=CHAR_THERMAL_DEFAULTS["start_max_c"],
                        help=f"refuse --run if the board is already this hot "
                             f"(default: {CHAR_THERMAL_DEFAULTS['start_max_c']:g})")
    parser.add_argument("--no-abort-on-throttle", action="store_true",
                        help="do not stop when the Pi soft-temp throttle bit is set")
    parser.add_argument("--run", action="store_true",
                        help="actually prepare images and run the child commands (default: plan only)")
    args = parser.parse_args(argv)

    try:
        source = source_image_info(args.image)
        sizes = parse_resolutions(args.resolutions)
        pad_colour = parse_colour(args.pad_colour)
        if args.repeats < 1:
            raise UsageError(f"--repeats must be at least 1, got {args.repeats}")
        if args.max_tokens < 1:
            raise UsageError(f"--max-tokens must be at least 1, got {args.max_tokens}")
        if not 1 <= args.jpeg_quality <= 100:
            raise UsageError(f"--jpeg-quality must be between 1 and 100, got {args.jpeg_quality}")
        if args.child_timeout < 0 or args.child_timeout != args.child_timeout:
            raise UsageError(f"--child-timeout must be 0 (no bound) or positive, got {args.child_timeout}")
        timeout_s = args.child_timeout or None
        stem = SAFE_NAME.sub("_", Path(args.image).stem)[:40] or "frame"
        default_out = RESULTS / f"charres_{stem}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
        out_dir = check_out_dir(args.out_dir or default_out)
        passthrough = [("--platform", args.platform), ("--backend", args.backend),
                       ("--server-bin", args.server_bin), ("--model-dir", args.model_dir),
                       ("--port", args.port),
                       ("--fault-thermal-c", args.thermal_c),
                       ("--fault-thermal-hold-s", args.thermal_hold_s)]
        plan = build_plan(source, sizes, args.repeats, args.max_tokens, out_dir, args.resampler,
                          args.jpeg_quality, pad_colour, args.python, passthrough, args.note, timeout_s)
        plan["thermal_guard"] = {
            "thermal_c": args.thermal_c, "thermal_hold_s": args.thermal_hold_s,
            "start_max_c": args.start_max_c,
            "abort_on_throttle": not args.no_abort_on_throttle,
        }
    except UsageError as exc:
        sys.exit(f"characterize_resolution: {exc}")

    if not args.run:
        print("PLAN ONLY (nothing written, nothing run). Add --run to execute.\n")
        print(f"source  {source['path']} {source['width']}x{source['height']} "
              f"sha256 {source['sha256'][:12]} (Pillow {source['pillow']})")
        print(f"out dir {out_dir}  [created only with --run]")
        for res in plan["resolutions"]:
            g = res["geometry"]
            print(f"  {res['resolution']:>9s}  {g['policy']:<24s} scale {g['scale']:<8} "
                  f"scaled {g['scaled_width']}x{g['scaled_height']} "
                  f"pad l/r/t/b {g['pad_left']}/{g['pad_right']}/{g['pad_top']}/{g['pad_bottom']}")
        bound = "no bound" if plan["child_timeout_s"] is None else f"{plan['child_timeout_s']:g} s each"
        print(f"\n{len(plan['steps'])} child command(s), run in this order ({bound}):")
        for step in plan["steps"]:
            print(f"  [{step['step_id']}] " + shlex.join(step["command"]))
        print("\nLimits of this measurement:")
        for claim in plan["limits_and_claims"]:
            print(f"  - {claim}")
        return 0

    cool = preflight_board_cool_enough(args.start_max_c)
    if not cool["ok"]:
        sys.exit(f"characterize_resolution: thermal preflight blocked --run: {cool['reason']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2))
    (out_dir / "thermal_preflight.json").write_text(json.dumps(cool, indent=2))

    guard = plan["thermal_guard"]

    def guarded_runner(command, log_path, timeout_s=DEFAULT_CHILD_TIMEOUT_S):
        return runner(command, log_path, timeout_s, thermal_guard=guard)

    def checkpoint(rows, artifacts, status):
        write_outputs(out_dir, plan, rows, artifacts, status)

    rows, artifacts, status, parent_error = execute(plan, out_dir, guarded_runner, checkpoint)
    if parent_error:
        (out_dir / "parent_error.json").write_text(json.dumps(
            dict(parent_error, when=datetime.datetime.now().astimezone().isoformat(timespec="seconds")),
            indent=2))
    write_outputs(out_dir, plan, rows, artifacts, status, parent_error)
    measured = sum(1 for r in rows if r["status"] == "ok")
    print(f"\n{status.upper()} ({TERMINAL_STATUSES.get(status)}): {measured}/{len(plan['steps'])} "
          f"repetition(s) measured")
    print(f"evidence: {out_dir}/results.csv, results.json, report.md")
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
