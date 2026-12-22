#!/usr/bin/env python3
"""EdgeLog entry point: the same command on the Raspberry Pi and on the PC.

    python run.py smoke             S0 image smoke test (Gate A)
    python run.py smoke --help      options

It detects the platform (src/platform_runtime.py). On the Pi (vcgencmd present) it uses the Pi
build of llama-server, ~/models, 4 threads, and runs telemetry alongside. On Windows it uses the
Windows build, D:\\EdgeLog_models\\gguf and 16 threads; on macOS or Linux it uses that host's own
llama.cpp build (CPU unless another backend is asked for) and ~/EdgeLog_models/gguf. Every non-Pi run
is labelled a host diagnostic: host timings are not Pi evidence (spec section 2.1).
Use --platform/--backend/--server-bin/--model-dir to override the detected defaults.

Every run writes results/<run_id>/ with run_manifest.json, the launch command, server log,
raw requests/responses, summary.json and (Pi) telemetry. Failed runs are kept and marked
terminated with the reason, never deleted.
"""
import argparse
import csv
import datetime
import hashlib
import json
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import model_guard  # noqa: E402
import platform_runtime  # noqa: E402
import runtime_identity  # noqa: E402
import smoke_client  # noqa: E402
import verify_run  # noqa: E402
from fault_stop import FaultMonitor  # noqa: E402

LLAMA_DIR = REPO / "third_party" / "llama.cpp"  # the Pi/Windows checkout; runtime_identity reads the
# commit from whichever checkout actually contains the launched binary, never from this path by default.
DECODER_FILE = "qwen3.5-2b-bf16.gguf"
MMPROJ_FILE = "mmproj-qwen3.5-2b-f16.gguf"
SMOKE_DIR = REPO / "data" / "smoke"
PEOPLE_PROMPT = REPO / "configs" / "prompts" / "b0_people_v1.txt"
#: Set to a directory to write run folders there instead of under the repository. Left None in
#: production; a harness test points it at its own temporary folder so a test run never lands in (or
#: sweeps) the shared evidence folder.
RESULTS = None

IS_PI = shutil.which("vcgencmd") is not None  # platform_runtime owns detection; kept as the Pi signal


def results_root():
    """Where this run writes its folder: the active repository's results/, or an explicit RESULTS."""
    return Path(RESULTS) if RESULTS is not None else REPO / "results"


def resolve_platform(args, decoder=DECODER_FILE, mmproj=MMPROJ_FILE):
    """Platform/backend/path selection for a subcommand; exits with the reason if it cannot work."""
    try:
        return platform_runtime.resolve(
            REPO, platform_override=getattr(args, "platform", None), backend=getattr(args, "backend", None),
            server_bin=getattr(args, "server_bin", None), model_dir=getattr(args, "model_dir", None),
            threads=getattr(args, "threads", None), port=getattr(args, "port", None),
            decoder=decoder, mmproj=mmproj)
    except platform_runtime.PlatformError as exc:
        sys.exit(f"Platform selection failed: {exc}")


# Reliability fields the scheduler provides (IF-04); recorded verbatim when present.
SCHEDULER_EVIDENCE_FIELDS = ("evidence_failures", "unposted_jobs", "abandoned_in_flight")
# Shutdown evidence from the same finalized snapshot: how the run ended and what it still owed.
SCHEDULER_SHUTDOWN_FIELDS = ("cancel_requested", "cancel_returned", "sink_sealed", "source_error",
                             "in_flight_at_end", "pending_jobs")
NOT_REPORTED = "not_reported_by_this_scheduler_version"


def final_model_artifacts(models, paths, log):
    """Reuse the pre-run hashes when the files are untouched; re-hash and flag it when they are not."""
    if models and model_guard.unchanged_since(models):
        return model_guard.manifest_artifacts(models), False
    log("model files changed during the run; hashing them again ...")
    return ([{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in paths],
            bool(models))


def cache_evidence(manifest, out, log):
    """Record the cache-off evidence from the saved exchanges, distinguishing its two scopes.

    `baseline_cache_disabled_verified` is the complete six-control proof, including the repeat control.
    `baseline_cache_observed_requests_verified` is the first five controls over the requests that have
    usable evidence; a diagnostic run without the repeat control can claim that and must not be read as
    the full proof. Runs after worker teardown, so nothing here may raise on malformed saved evidence.
    """
    verification = verify_run.verify(out)
    manifest["baseline_cache_disabled_verified"] = verification["cache_off_verified"]
    manifest["baseline_cache_observed_requests_verified"] = \
        verification["cache_off_observed_requests_verified"]
    manifest["cache_repeat_check_run"] = verification["cache_repeat_check_run"]
    manifest["cache_checks"] = verification["cache_checks"]
    manifest["cache_evidence_coverage"] = verification["cache_evidence_coverage"]
    manifest["cache_proof_reasons"] = verification["cache_proof_reasons"]
    manifest["latency_report"] = "verification.json"
    log(f"cache off: complete six-control proof {verification['cache_off_verified']} "
        f"(repeat control run: {verification['cache_repeat_check_run']}), observed requests "
        f"{verification['cache_off_observed_requests_verified']} "
        f"({verification['cache_evidence_coverage']['requests_with_usable_evidence']}"
        f"/{verification['cache_evidence_coverage']['requests_total']} with usable evidence)")
    for reason in verification["cache_proof_reasons"]:
        log(f"  cache proof scope: {reason}")
    for problem in verification["evidence_problems"]:
        log(f"  saved evidence problem [{problem['tag']}] {problem['field']}: {problem['reason']}")
    return verification


def terminate(manifest, reason):
    """Mark the run terminated, keeping any reason already recorded (the first failure is the cause)."""
    previous = manifest.get("termination_reason")
    manifest.update(run_completion_status="terminated",
                    termination_reason=f"{previous}; {reason}" if previous else reason)
    return manifest


def scheduler_evidence(manifest, result):
    """Record the scheduler's reliability and shutdown fields, or say plainly that this version does not
    report them, and never leave a run `completed` with evidence or resources it cannot account for.

    A field a scheduler does not report is `NOT_REPORTED`, which is not evidence of zero: only an
    explicit `False`/non-empty value terminates the run, so an older or duck-typed scheduler is neither
    trusted nor silently credited.
    """
    for key in SCHEDULER_EVIDENCE_FIELDS + SCHEDULER_SHUTDOWN_FIELDS:
        manifest[key] = (result or {}).get(key, NOT_REPORTED)
    failures = manifest["evidence_failures"]
    if isinstance(failures, (list, tuple, dict)) and failures:
        terminate(manifest, f"required evidence could not be saved: {failures}")
    if manifest["sink_sealed"] is False:
        terminate(manifest, "the result sink could not be sealed at finalization, so a write that had "
                           "already begun may still have reached the result files")
    pending_jobs = manifest["pending_jobs"]
    if isinstance(pending_jobs, dict) and pending_jobs.get("reconciles_with_accounting") is False:
        terminate(manifest, "pending job references do not reconcile with the job accounting: "
                            + "; ".join(pending_jobs.get("problems") or ["no reason reported"]))
    return manifest


def recover_scheduler_result(sched, result, log):
    """The finalized snapshot, also when `run()` raised: the scheduler keeps it on `scheduler.result`.

    Returns (result, how it was obtained). A scheduler that publishes no snapshot is reported as such,
    so an exception path never silently loses the pending/accounting evidence of a started run.
    """
    if result is not None:
        return result, "returned by scheduler.run()"
    if sched is None:
        return None, "no scheduler was started, so there is no finalized accounting"
    recovered = getattr(sched, "result", None)
    if isinstance(recovered, dict):
        log("recovered the finalized scheduler snapshot (accounting, pending jobs, evidence) after the "
            "run ended with an error")
        return recovered, "recovered from scheduler.result after run() raised"
    return None, (f"{type(sched).__name__} published no finalized result after the failure: pending jobs "
                  f"and accounting are {NOT_REPORTED}")


def shutdown_resources(sink, source, rt_proc, log):
    """Close the result files, stop the source and stop the runtime; collect problems, raise nothing.

    Cleanup must never mask the failure that ended the run, so every step is attempted, its own failure
    is recorded as lifecycle evidence, and the caller decides what that means for the run status.
    """
    problems = []
    closed = None
    for what, action in (("result files", getattr(sink, "close", None)),
                         ("frame source", getattr(source, "stop", None)),
                         ("runtime", getattr(rt_proc, "stop", None))):
        if action is None:
            continue
        try:
            action()
            if what == "result files":
                closed = True
        except Exception as exc:          # recorded, not raised: the run's own error matters more
            if what == "result files":
                closed = False
            problems.append(f"{what} could not be shut down cleanly: {type(exc).__name__}: {exc}")
            log(f"WARNING: {problems[-1]}")
    return {"sink_closed": closed, "problems": problems}


class RunLog:
    """Print to the console and append to <run>/client.log."""

    def __init__(self, path):
        self.path = path

    def __call__(self, msg):
        line = f"{datetime.datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# D10: Qwen3.5-2B model card, "thinking mode for VL tasks" (the model ships no generation_config).
B0_SAMPLING = {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.0,
               "presence_penalty": 0.0, "repeat_penalty": 1.0}
B0_MAX_TOKENS = 4096  # documented cap (decisions D10); truncation is a failed job, never a record


def server_command(server_bin, decoder, mmproj, port, threads, ctx, offload=None):
    """B0 runtime settings (docs/decisions.md D3-D6, D10): explicit artifact paths, one slot,
    every prompt-cache path disabled, raw thinking kept in the response, model-card sampling.

    offload is platform_runtime.offload_flags(backend): a CPU backend disables both language-layer and
    vision-projector offload, even if the binary contains Metal/CUDA. Empty/None adds no flag, so an
    inherited launch command stays unchanged."""
    s = B0_SAMPLING
    offload = list(offload or [])
    return [str(server_bin), "-m", str(decoder), "--mmproj", str(mmproj),
            "--host", "127.0.0.1", "--port", str(port), "-t", str(threads), "-c", str(ctx), "-np", "1",
            "--no-cache-prompt", "--cache-ram", "0", "--ctx-checkpoints", "0",
            "--reasoning-format", "none", "--metrics",
            "--temp", str(s["temperature"]), "--top-k", str(s["top_k"]), "--top-p", str(s["top_p"]),
            "--min-p", str(s["min_p"]), "--presence-penalty", str(s["presence_penalty"]),
            "--repeat-penalty", str(s["repeat_penalty"]), *offload]


def sampling_matches(props):
    """Compare the server's effective sampling (/props) with B0_SAMPLING; returns (ok, effective)."""
    params = (props.get("default_generation_settings") or {}).get("params") or {}
    effective = {k: params.get(k) for k in B0_SAMPLING}
    ok = all(effective[k] is not None and abs(float(effective[k]) - v) < 1e-6 for k, v in B0_SAMPLING.items())
    return ok, effective


def wait_for_server(proc, url, timeout_s):
    """Wait for /health; fail fast if llama-server exits during load."""
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited during load with code {proc.returncode} (see server.log)")
        try:
            if smoke_client.http_json(f"{url}/health", timeout=5).get("status") == "ok":
                return time.monotonic() - start
        except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
            pass
        time.sleep(1)
    raise TimeoutError(f"llama-server not ready after {timeout_s}s")


def stop(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file_or_none(path):
    """sha256_file(path), or None when the file cannot be read (a blocked preflight reports why)."""
    try:
        return sha256_file(path)
    except OSError:
        return None


def git_commit(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def telemetry_summary(csv_path):
    """Peak temperature, lowest 5 V input, peak RSS and every non-zero throttle value seen.

    A sample whose watched-process list is empty measured no process, so it contributes no RSS: the peak
    is then unknown with the reason and the sample counts, never 0 (docs/metrics.md: unmeasured values are
    never written as 0). Genuine measured zeros of every other column are kept as measured.
    """
    if not csv_path.exists():
        return None
    temps, ext5v, rss, fan, throttled = [], [], [], [], set()
    rss_rows = 0
    with open(csv_path, newline="", errors="replace") as f:
        for row in csv.DictReader(f):
            try:
                temps.append(float(row["temp_c"]))
                if row["ext5v_v"]:
                    ext5v.append(float(row["ext5v_v"]))
                rss_rows += 1
                watched = int(row["watched_rss_kb"])
                if watched > 0 or (row.get("watched_pids") or "").strip():
                    rss.append(watched)
                if row.get("fan_rpm"):
                    fan.append(int(row["fan_rpm"]))
            except (KeyError, TypeError, ValueError):
                continue  # e.g. a half-written last line after power loss
            if row["throttled_hex"] != "0x0":
                throttled.add(row["throttled_hex"])
    return {"samples": len(temps), "max_temp_c": max(temps, default=None),
            "min_ext5v_v": min(ext5v, default=None), "peak_server_rss_kb": max(rss, default=None),
            "rss_samples_with_watched_process": len(rss), "rss_samples_total": rss_rows,
            "peak_server_rss_unavailable_reason": None if rss else
            (f"the watched process was never seen in {rss_rows} telemetry sample(s) (no matching "
             "process while telemetry ran): peak RSS is unknown, not 0"),
            "max_fan_rpm": max(fan, default=None),
            "throttled_values_seen": sorted(throttled),
            "throttle_or_undervoltage_detected": bool(throttled)}


def cmd_smoke(args):
    profile = resolve_platform(args)
    plat = profile.platform
    server_bin, model_dir = profile.server_bin, profile.model_dir
    decoder, mmproj = profile.decoder, profile.mmproj
    threads = profile.threads
    port = profile.port
    telemetry_on = profile.telemetry and not args.no_telemetry
    describe_images = args.describe_images if args.describe_images is not None else [
        SMOKE_DIR / "synthetic_page.jpg", SMOKE_DIR / "synthetic_scene.jpg"]
    people_images = args.people_images if args.people_images is not None else [
        SMOKE_DIR / "synthetic_person_1.jpg", SMOKE_DIR / "synthetic_person_2.jpg"]

    missing = [p for p in [server_bin, decoder, mmproj, PEOPLE_PROMPT, *describe_images, *people_images]
               if not Path(p).exists()]
    if missing:
        sys.exit("Missing files:\n  " + "\n  ".join(map(str, missing)) + profile.missing_hint(missing))
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            sys.exit(f"Port {port} is already in use (another run or server?). "
                     f"Stop it first, or pass --port.")

    # Before anything is loaded: do the model bytes match the frozen manifest, and is this runtime the
    # pinned one? A smoke run may continue either way, but it is then labelled a diagnostic.
    models = model_guard.verify_models({"language": decoder, "vision": mmproj}, repo=REPO)
    runtime_prov = runtime_identity.describe_runtime(REPO, server_bin, backend=profile.backend)
    if runtime_prov.get("backend_available") is False:
        sys.exit(f"Selected backend {profile.backend} is not usable: {runtime_prov['backend_reason']}")
    scope, prefix = profile.evidence_scope, profile.run_prefix
    if not models["ok"] or not runtime_prov["verified"]:
        scope = "unverified_runtime_or_model_diagnostic"
        prefix = f"diag_{profile.run_prefix}"

    run_id = f"{prefix}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    out = results_root() / run_id
    out.mkdir(parents=True)
    log = RunLog(out / "client.log")
    cmd = server_command(server_bin, decoder, mmproj, port, threads, args.ctx, profile.offload)
    (out / "launch_command.txt").write_text(" ".join(cmd) + "\n")
    if not models["ok"]:
        log("WARNING: model files do not match manifests/models.json; this run is an unverified-model "
            "diagnostic and is not Gate A evidence:\n  " + "\n  ".join(models["problems"]))
    if not runtime_prov["verified"]:
        log("WARNING: runtime not verified against the pinned commit/patch: "
            + "; ".join(runtime_prov["reasons"]))

    manifest = {
        "run_id": run_id,
        "config_id": "S0_smoke",
        "note": args.note,
        "evidence_scope": scope,
        "platform": plat,
        "platform_runtime": profile.describe(),
        "runtime_provenance": runtime_prov,
        "model_preflight": models,
        "models_verified": models["ok"],
        "host": {"hostname": platform.node(), "machine": platform.machine(),
                 "os": f"{platform.system()} {platform.release()}", "python": platform.python_version()},
        "started_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "run_completion_status": "running",
        "termination_reason": None,
        "code_commit": git_commit(REPO),
        "llama_cpp_commit": runtime_prov["commit"],
        "runtime_launch_command": cmd,
        "generator_limits_and_watchdog": {"ctx": args.ctx, "max_tokens": args.max_tokens,
                                          "request_timeout_s": args.request_timeout},
        "threads": threads,
        "people_prompt": str(PEOPLE_PROMPT.relative_to(REPO)),
        "telemetry": "telemetry.csv + pmic_raw.jsonl" if telemetry_on else "not collected",
    }
    manifest_path = out / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log(f"run {run_id} on {plat}/{profile.backend} ({scope})")

    telemetry = server = monitor = None
    summary = None
    try:
        if telemetry_on:
            telemetry = subprocess.Popen([sys.executable, str(REPO / "scripts" / "telemetry.py"),
                                          "--out-dir", str(out), "--interval", "0.5"])
        with open(out / "server.log", "w") as server_log:
            server = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT)
        if telemetry_on:
            # D11 fault stop: never fires on a healthy Pi; on a fault it ends the run with the reason.
            def on_fault(fault):
                log(f"FAULT STOP: {fault['reason']} ({fault['detail']}); stopping llama-server")
                (out / "fault.json").write_text(json.dumps(fault, indent=2))
                stop(server)
            overrides = {k: v for k, v in {"thermal_c": args.fault_thermal_c,
                                           "thermal_hold_s": args.fault_thermal_hold_s}.items() if v is not None}
            monitor = FaultMonitor(out / "telemetry.csv", on_fault, **overrides)
            monitor.start()
            manifest["fault_stop_thresholds"] = monitor.thresholds
        url = f"http://127.0.0.1:{port}"
        log("loading model ...")
        ready_s = wait_for_server(server, url, args.ready_timeout)
        log(f"server ready after {ready_s:.1f}s")
        summary = smoke_client.run_smoke(url, out, describe_images, people_images,
                                         PEOPLE_PROMPT.read_text().strip(), args.max_tokens,
                                         request_timeout=args.request_timeout, ready_s=ready_s, log=log,
                                         cache_check=not args.no_cache_check,
                                         should_stop=lambda: bool(monitor and monitor.fault))
        manifest["run_completion_status"] = "completed"
    except KeyboardInterrupt:
        manifest.update(run_completion_status="terminated", termination_reason="interrupted by user")
    except Exception as exc:
        manifest.update(run_completion_status="terminated", termination_reason=f"{type(exc).__name__}: {exc}")
    finally:
        if monitor:
            monitor.stop()
        stop(server)
        stop(telemetry)
    if monitor and monitor.fault:
        manifest.update(run_completion_status="terminated",
                        termination_reason=f"{monitor.fault['reason']}: {monitor.fault['detail']}")

    manifest["model_artifacts"], manifest["model_files_changed_during_run"] = final_model_artifacts(
        models, (decoder, mmproj), log)
    manifest["ended_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    if summary:
        reqs = summary["requests"]
        manifest["requests_completed"] = sum(1 for r in reqs if not r["error"])
        manifest["requests_total"] = len(reqs)
        if manifest["requests_completed"] < len(reqs) and manifest["run_completion_status"] == "completed":
            manifest["run_completion_status"] = "completed_with_errors"
            manifest["termination_reason"] = "; ".join(f"{r['tag']}: {r['error']}" for r in reqs if r["error"])
        cache_evidence(manifest, out, log)
        props = json.loads((out / "props.json").read_text())
        manifest["sampling_declared"] = B0_SAMPLING
        manifest["sampling_verified"], manifest["sampling_effective"] = sampling_matches(props)
        ok_reqs = [r for r in reqs if not r["error"]]
        manifest["model_default_template_and_thinking_verified"] = (
            all(r.get("has_think_block") for r in ok_reqs) if ok_reqs else None)  # None = no completed request
    manifest["telemetry_summary"] = telemetry_summary(out / "telemetry.csv")
    manifest_path.write_text(json.dumps(manifest, indent=2))

    log(f"{manifest['run_completion_status'].upper()}: results in {out}")
    if manifest["termination_reason"]:
        log(f"reason: {manifest['termination_reason']}")
    if summary:
        log(f"sampling verified: {manifest['sampling_verified']} {manifest['sampling_effective']}")
        log(f"cache off (full six-control proof): {manifest['baseline_cache_disabled_verified']}, "
            f"observed requests: {manifest['baseline_cache_observed_requests_verified']}, "
            f"thinking seen: {manifest['model_default_template_and_thinking_verified']}, "
            f"requests ok: {manifest['requests_completed']}/{manifest['requests_total']}")
    return 0 if manifest["run_completion_status"] == "completed" else 1


def preflight_mode(stream):
    """"official" (strict replay contract) unless the manifest declares itself DIAGNOSTIC.

    An official replay must pass the strict preflight: a valid SHA-256 for every frame, decodable frame
    images, finite timestamps, a valid FPS and a consistent duration. Only a manifest whose `purpose` starts
    with DIAGNOSTIC (e.g. the campus dry-run capture or a provisional composed stream) gets the weaker
    checks, and such a run is already labelled a diagnostic evidence scope below.
    """
    return "diagnostic" if str(stream.get("purpose", "")).upper().startswith("DIAGNOSTIC") else "official"


UNIDENTIFIED_STREAM_ID = "unidentified_stream"
SAFE_STREAM_ID = re.compile(r"[^A-Za-z0-9._-]")


def load_stream_for_run(stream_path):
    """(stream, problems) for a replay manifest, without ever raising on a malformed file.

    A broken manifest must end as a structured blocked_preflight run with no model loaded, so this reports
    unreadable/invalid/non-object manifests and an unusable stream_id as preflight problems and returns a
    dictionary that is safe to build the run id, run folder and run manifest from. The manifest contents are
    passed to verify_stream() unchanged, which reports the rest.
    """
    from data.verify_stream import load_manifest
    manifest, problems = load_manifest(stream_path)
    stream = dict(manifest) if isinstance(manifest, dict) else {}
    stream_id = stream.get("stream_id")
    if not isinstance(stream_id, str) or not stream_id.strip():
        problems.append(f"stream_id missing or not a usable string: {stream_id!r} "
                        f"(a run and its evidence are identified by it)")
        stream["stream_id"] = UNIDENTIFIED_STREAM_ID
    else:
        safe = SAFE_STREAM_ID.sub("_", stream_id.strip())
        while ".." in safe:                      # no parent-directory fragments in a run folder name
            safe = safe.replace("..", "_")
        safe = safe.strip("._-")[:64]
        if safe != stream_id:
            problems.append(f"stream_id {stream_id!r} is not a plain identifier "
                            f"([A-Za-z0-9._-], max 64 chars); using {safe or UNIDENTIFIED_STREAM_ID!r} "
                            f"for the blocked run folder")
            stream["stream_id"] = safe or UNIDENTIFIED_STREAM_ID
    return stream, problems


def cmd_baseline(args):
    """B0 run: replay a stream manifest through the fixed-interval scheduler (spec section 5, Gate B)."""
    import config
    import runtime
    from baseline_scheduler import BaselineScheduler
    from frame_source import CameraSource, ReplaySource, data_root
    from record_sink import RecordSink
    from vlm_client import MockVLM, VLMClient

    cfg = config.load_config(args.config)
    reasons = config.validate_b0(cfg)
    if reasons:
        sys.exit("Config is not a valid B0 baseline:\n  " + "\n  ".join(reasons))
    m, rt, src_cfg, lim = cfg["model"], cfg["runtime"], cfg["source"], cfg["run_limits"]
    profile = resolve_platform(args, decoder=m["language_artifact_file"], mmproj=m["vision_artifact_file"])
    plat = profile.platform
    model_dir = profile.model_dir
    decoder, mmproj = profile.decoder, profile.mmproj
    if args.camera:
        if not args.duration or not args.consent_confirmed:
            sys.exit("--camera needs --duration SECONDS and --consent-confirmed (everyone in view agreed to be recorded)")
        if args.speed != 1.0:
            sys.exit("--camera runs in real time; --speed must be 1")
        # Capture is V4L2/ffmpeg: refuse unsupported platforms and absent devices before loading anything,
        # instead of starting a server for a capture that can only produce zero frames.
        capture_problems = platform_runtime.camera_problems(plat, args.device)
        if capture_problems:
            sys.exit("Live camera capture cannot run here:\n  " + "\n  ".join(capture_problems))
        stream_path = None
        stream_problems = []
        w, h = cfg["source"]["source_resolution"].split("x")
        stream = {"stream_id": f"camera_{datetime.datetime.now():%Y%m%d_%H%M}", "width": int(w), "height": int(h),
                  "frames": [], "purpose": "LIVE camera session"}
    else:
        if not args.stream:
            sys.exit("give --stream <manifest> (replay) or --camera (live)")
        stream_path = Path(args.stream)
        # A malformed manifest becomes a preflight problem below, never a traceback before the run folder
        # exists: nothing may be loaded or launched on input we have not verified.
        stream, stream_problems = load_stream_for_run(stream_path)
    prompt_path = REPO / cfg["output"]["prompt_file"]
    port = profile.port
    speed = float(args.speed)
    missing = [p for p in ([] if args.mock_vlm is not None else [decoder, mmproj, profile.server_bin]) + [prompt_path]
               if not p.exists()]
    if missing:
        sys.exit("Missing files:\n  " + "\n  ".join(map(str, missing)) + profile.missing_hint(missing))
    if args.mock_vlm is None and not runtime.port_free(port):
        sys.exit(f"Port {port} is already in use (another run or server?).")

    # The runtime that will actually be launched, and the real model bytes, decide what this run may claim.
    runtime_prov = (runtime_identity.describe_runtime(REPO, profile.server_bin, backend=profile.backend)
                    if args.mock_vlm is None else None)
    if runtime_prov and runtime_prov.get("backend_available") is False:
        sys.exit(f"Selected backend {profile.backend} is not usable: {runtime_prov['backend_reason']}")

    scope = profile.evidence_scope if args.mock_vlm is None else "diagnostic_mock_vlm"
    if profile.family == "host" and args.mock_vlm is None:
        scope = "host_quality_only"
    if args.camera and args.mock_vlm is None:
        scope = "live_camera_b0"  # B0 settings on the live camera; official B0 evaluation uses frozen replay streams
    if args.mock_vlm is None and profile.backend not in (platform_runtime.CPU, platform_runtime.INHERITED):
        # A baseline-shaped run on a GPU backend is a host diagnostic, never the prescribed CPU B0.
        scope = f"gpu_backend_diagnostic_not_cpu_b0_{profile.backend}"
    if runtime_prov and not runtime_prov["verified"]:
        scope = "unverified_runtime_diagnostic"  # no pinned commit/patch evidence for the launched binary
    if str(stream.get("purpose", "")).upper().startswith("DIAGNOSTIC") and args.mock_vlm is None:
        scope = f"diagnostic_{scope}"  # e.g. the campus dry-run stream: never official B0 evidence
    prefix = {"pi_device_evidence": "b0", "host_quality_only": "host_b0", "live_camera_b0": "live_b0"}.get(scope, "diag")  # diag_* never counts as B0
    label = "" if speed == 1.0 else f"_x{speed:g}"
    run_id = f"{prefix}_{stream['stream_id']}{label}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    out = results_root() / run_id
    out.mkdir(parents=True)
    log = RunLog(out / "client.log")

    cmd = runtime.server_command(profile.server_bin, decoder, mmproj, port, rt, profile.offload)
    launch_errors = config.validate_launch(cmd)
    prompt = prompt_path.read_text().strip()
    client = (MockVLM(delay_s=args.mock_vlm, prompt=prompt, max_tokens=lim["max_tokens"]) if args.mock_vlm is not None
              else VLMClient(f"http://127.0.0.1:{port}", prompt, lim["max_tokens"], lim["request_timeout_seconds"]))
    request_errors = [] if args.mock_vlm is not None else config.validate_request(client.build_request(b"\xff\xd8"))
    if launch_errors or request_errors:
        sys.exit("Launch/request would not be B0:\n  " + "\n  ".join(launch_errors + request_errors))

    manifest = {
        "run_id": run_id, "config_id": cfg["config_id"], "evidence_scope": scope, "platform": plat,
        "platform_runtime": profile.describe(),
        "runtime_provenance": runtime_prov or "mock_vlm (no runtime launched)",
        "note": args.note,
        "host": {"hostname": platform.node(), "machine": platform.machine(), "python": platform.python_version()},
        "started_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "run_completion_status": "running", "termination_reason": None,
        "code_commit": git_commit(REPO),
        "llama_cpp_commit": runtime_prov["commit"] if runtime_prov else "mock_vlm (no runtime launched)",
        "config_file": str(Path(args.config)), "config_sha256": sha256_file(args.config),
        "stream_manifest": str(stream_path) if stream_path else None,
        # The whole manifest file is hashed for every replay run: official evidence identifies its exact input
        # file, not just the frames inside it. None only when there is no file (live camera) or it is unreadable
        # (then the preflight below blocks the run anyway).
        "stream_manifest_sha256": sha256_file_or_none(stream_path) if stream_path else None,
        "camera": ({"device": args.device, "recording": "session.mkv (original MJPEG, local only)",
                    "consent_confirmed": True, "planned_duration_s": args.duration} if args.camera else None),
        "stream_id": stream["stream_id"], "observation_window_seconds": None,
        "replay_speed": speed, "replay_speed_label": "1x" if speed == 1.0 else "non_1x (latency/drops not reportable)",
        "description_interval_seconds": src_cfg["description_interval_seconds"],
        "source_resolution": f"{stream.get('width')}x{stream.get('height')}",
        "runtime_launch_command": cmd if args.mock_vlm is None else "mock_vlm (no server)",
        "sampling_declared": rt["sampling"],
        "generator_limits_and_watchdog": lim,
        "runtime_lifecycle_and_cold_warm_policy": rt["lifecycle_policy"],
        "fault_stop_thresholds": cfg.get("fault_stop"),
        "unavailable_metrics_and_reasons": {"quality_metrics": "pending blind annotation (Phase 4)"},
    }
    fault_thresholds = dict(cfg.get("fault_stop") or {})
    if getattr(args, "fault_thermal_c", None) is not None:
        fault_thresholds["thermal_c"] = args.fault_thermal_c
    if getattr(args, "fault_thermal_hold_s", None) is not None:
        fault_thresholds["thermal_hold_s"] = args.fault_thermal_hold_s
    manifest["fault_stop_thresholds"] = fault_thresholds
    manifest_path = out / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    n_frames = len(stream["frames"]) if isinstance(stream.get("frames"), list) else "no usable"
    log(f"run {run_id} ({scope}); " + (f"live camera {args.device} for {args.duration:g} s" if args.camera else
        f"stream {stream['stream_id']} {n_frames} frames at {speed:g}x"))

    # Model preflight: the real bytes must match manifests/models.json before the server is started.
    # A same-size, same-name conversion with a different hash is a blocked run, never a completed B0.
    # The mock path loads no model, so it never hashes multi-GB files.
    models = None
    if args.mock_vlm is None:
        log("preflight: verifying model files against manifests/models.json ...")
        models = model_guard.verify_models({"language": decoder, "vision": mmproj}, repo=REPO)
        manifest["model_preflight"] = models
        manifest["model_artifacts"] = model_guard.manifest_artifacts(models)
        if not models["ok"]:
            manifest.update(run_completion_status="blocked_preflight",
                            termination_reason="model preflight failed: " + "; ".join(models["problems"]))
            manifest["ended_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
            manifest_path.write_text(json.dumps(manifest, indent=2))
            for problem in models["problems"]:
                log(f"  MODEL PROBLEM: {problem}")
            log(f"BLOCKED: {manifest['termination_reason']} (no model was loaded)")
            return 1
        log(f"model preflight ok: both artifacts match the frozen manifest "
            f"({models['artifacts'][0]['hash_source']})")
        if not runtime_prov["verified"]:
            log("WARNING: runtime not verified against the pinned commit/patch, so this run is a "
                "diagnostic: " + "; ".join(runtime_prov["reasons"]))

    if not args.camera:
        # Preflight: every frame present, unchanged (SHA-256), decodable and correctly timed, before the model
        # is loaded. stream_problems are the manifest-level defects found while loading the file.
        from data.verify_stream import verify_stream
        mode = preflight_mode(stream)
        log(f"preflight ({mode}): verifying stream frames, hashes and images ..."
            + ("" if mode == "official" else " [DIAGNOSTIC stream: weaker checks, not official evidence]"))
        problems, pre_stats = verify_stream(stream, data_root(), check_hash=True, mode=mode,
                                            check_images=True, strict_declared_inputs=True)
        problems = stream_problems + problems
        manifest["preflight"] = {"mode": mode, "official": mode == "official",
                                 "stats": pre_stats, "problems": problems, "ok": not problems}
        if problems:
            manifest.update(run_completion_status="blocked_preflight",
                            termination_reason=f"input preflight failed: {len(problems)} problem(s), "
                                               f"first: {problems[0]}")
            manifest["ended_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
            manifest_path.write_text(json.dumps(manifest, indent=2))
            for p in problems[:10]:
                log(f"  PREFLIGHT PROBLEM: {p}")
            log(f"BLOCKED: {manifest['termination_reason']} (nothing was run)")
            return 1
        log(f"preflight ok: {pre_stats}")

    rt_proc = source = sink = sched = None
    result = None
    reraise = None
    try:
        if args.mock_vlm is None:
            rt_proc = runtime.Runtime(out, cmd, port, telemetry_on=profile.telemetry,
                                      fault_thresholds=fault_thresholds, log=log)
            rt_proc.start()
            log("loading model ...")
            manifest["cold_load_s"] = round(rt_proc.wait_ready(args.ready_timeout), 2)
            ok, effective = runtime.sampling_matches(rt_proc.props(), rt["sampling"])
            manifest.update(sampling_verified=ok, sampling_effective=effective)
            log(f"server ready after {manifest['cold_load_s']} s; sampling verified: {ok}")
            if not ok:
                raise RuntimeError(f"effective sampling {effective} differs from the declared B0 sampling")
        if args.camera:
            source = CameraSource(device=args.device, size=cfg["source"]["source_resolution"], fps=30,
                                  source_id=stream["stream_id"], duration_s=args.duration,
                                  record_path=out / "session.mkv")
            manifest["observation_window_seconds"] = args.duration
            log("camera capture started (recording session.mkv)")
        else:
            source = ReplaySource(stream, data_root(), speed=speed)
            manifest["observation_window_seconds"] = round(source.duration_s / speed, 3)
        sink = RecordSink(out, run_id, cfg["config_id"],
                          {"language_sha256": m["language_artifact_sha256"], "vision_sha256": m["vision_artifact_sha256"]})
        sched = BaselineScheduler(source, client, sink, interval_s=src_cfg["description_interval_seconds"],
                                  wall_limit_s=args.wall_limit or lim["run_wall_limit_seconds"], log=log,
                                  should_stop=lambda: bool(rt_proc and rt_proc.fault))
        result = sched.run()
    except KeyboardInterrupt:
        terminate(manifest, "interrupted by user")
    except Exception as exc:
        terminate(manifest, f"{type(exc).__name__}: {exc}")
    except BaseException as exc:   # e.g. SystemExit: still write a terminal manifest, then re-raise it
        terminate(manifest, f"{type(exc).__name__}: {exc or 'run ended by a non-exception signal'}")
        reraise = exc
    finally:
        # Shutdown owns the evidence on every path: recover the finalized snapshot the scheduler keeps
        # even when the source raised, then close the files, the source and the runtime without masking
        # the original error.
        try:
            result, result_source = recover_scheduler_result(sched, result, log)
            shutdown = shutdown_resources(sink, source, rt_proc, log)
        except Exception as exc:   # cleanup may not replace the failure that ended the run
            result_source = f"recovering the finalized result failed: {type(exc).__name__}: {exc}"
            shutdown = {"sink_closed": None, "problems": [result_source]}
        shutdown["result_source"] = result_source
        shutdown["scheduler_started"] = sched is not None
        manifest["run_lifecycle"] = shutdown

    if source is not None:
        manifest["source_stats"] = vars(source.stats)
    if result:
        manifest.update(job_frame_accounting=result["accounting"], accounting_checks=result["accounting_checks"],
                        accounting_ok=result["accounting_ok"], stream_end_reason=result["stream_end_reason"],
                        drain_end_reason=result["drain_end_reason"], run_wall_s=round(result["run_wall_s"], 1),
                        windows_mono={k: result[k] for k in ("t_run0_mono", "t_stream_end_mono", "t_end_mono")})
        if manifest["run_completion_status"] == "running":
            # The scheduler returned normally: decide completed/incomplete from its own accounting.
            capture_failed = args.camera and platform_runtime.capture_failed(source.stats.frames_emitted)
            complete = (result["accounting"]["pending"] == 0 and result["accounting_ok"]
                        and not result["fatal"] and not capture_failed)
            manifest["run_completion_status"] = "completed" if complete else "incomplete"
            if capture_failed:
                terminate(manifest, "live capture produced no frames (camera or ffmpeg failure); balanced "
                                    "job accounting over zero frames is not a completed run")
            elif result["fatal"]:
                terminate(manifest, f"{result['fatal']} ({result['accounting']['pending']} job(s) pending, "
                                    f"unposted: {result['unposted_jobs'] or 'none'})")
            elif not complete:
                manifest["termination_reason"] = (f"drain ended by {result['drain_end_reason']} with "
                                                  f"{result['accounting']['pending']} pending job(s)")
        elif result["fatal"]:
            # The run already ended with a reason; the scheduler's own fatal reason is kept beside it.
            terminate(manifest, f"scheduler: {result['fatal']}")
    elif manifest["run_completion_status"] == "running":
        terminate(manifest, "the run produced no finalized scheduler result: "
                            f"{manifest['run_lifecycle']['result_source']}")
    if rt_proc and rt_proc.fault:
        terminate(manifest, f"{rt_proc.fault['reason']}: {rt_proc.fault['detail']}")
    # IF-04 reliability and shutdown evidence; a run with lost evidence or unsealed files is never completed.
    scheduler_evidence(manifest, result)
    if shutdown["problems"]:
        terminate(manifest, "; ".join(shutdown["problems"]))
    if args.mock_vlm is None and (out / "requests").exists():
        cache_evidence(manifest, out, log)
    if args.mock_vlm is None:
        manifest["model_artifacts"], manifest["model_files_changed_during_run"] = final_model_artifacts(
            models, (decoder, mmproj), log)
    manifest["telemetry_summary"] = telemetry_summary(out / "telemetry.csv")
    manifest["ended_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log(f"{manifest['run_completion_status'].upper()}: results in {out}")
    if manifest["termination_reason"]:
        log(f"reason: {manifest['termination_reason']}")
    if (out / "jobs.jsonl").exists():
        print_summary(out, log)
    if result:
        log(f"accounting {result['accounting']} ok={result['accounting_ok']}")
        pending_jobs = result.get("pending_jobs") or {}
        if pending_jobs.get("jobs"):
            log(f"pending job references ({pending_jobs['version']}): {pending_jobs['counts']}; first "
                f"{pending_jobs['jobs'][0]['job_id']} frame {pending_jobs['jobs'][0]['frame_id']} "
                f"at source_ts {pending_jobs['jobs'][0]['source_ts']}")
    if reraise is not None:
        raise reraise
    return 0 if manifest["run_completion_status"] == "completed" else 1


def print_summary(run_dir, log=print):
    from metrics_collector import summarize
    row, detail = summarize(run_dir)
    dist = detail["distributions"]

    def p50(key, scale=1.0, unit="s"):
        v = dist[key]["p50"]
        return "n/a" if v is None else f"{v * scale:.1f} {unit}"
    log(f"jobs {detail['jobs_completed']}/{detail['jobs_total']} completed, {detail['records_posted']} person records "
        f"({detail['records_schema_valid']} schema-valid); pending {row['pending_description_jobs']}")
    log(f"p50: encoder {p50('encoder_ms', 1e-3)}, image prefill {p50('image_prefill_ms', 1e-3)}, "
        f"text prefill {p50('text_prefill_ms', 1e-3)}, decode {p50('decode_ms', 1e-3)}, "
        f"service {p50('service_s')}, queue wait {p50('queue_wait_ms', 1e-3)}, capture-to-post {p50('capture_to_post_s')}")
    energy = detail.get("energy") or {}
    energy_windows = energy.get("windows") if isinstance(energy, dict) else None
    if isinstance(energy_windows, dict):
        energy_brief = {name: {"energy_j": w.get("energy_j"), "avg_power_w": w.get("avg_power_w"),
                               "samples": w.get("samples")}
                        for name, w in energy_windows.items()} or energy.get("unavailable")
    else:
        energy_brief = energy  # older detail shape, or a direct windows map
    log(f"duty cycle {detail['duty_cycle']}, energy {energy_brief}, peak temp {row['temperature_peak_c']} C, "
        f"throttled {row['throttled_or_undervoltage']}")
    log(f"wrote {Path(run_dir) / 'metrics_summary.csv'} and metrics_detail.json")


def cmd_summarize(args):
    for run in args.runs:
        print_summary(run)
    return 0


def cmd_validate_config(args):
    """Validate one or more configs; B0 ids must pass every baseline rule (Gate B item 5)."""
    import config  # src/config.py (needs PyYAML)
    n_valid = n_rejected = 0
    for path in args.paths:
        try:
            cfg = config.load_config(path)
            reasons = config.validate_b0(cfg)
            if not reasons and not str(cfg.get("config_id", "")).startswith("B0"):
                reasons = config.validate_optimized(cfg)
        except config.ConfigError as exc:
            reasons = [f"rejected at load: {exc}"]
            cfg = {}
        if reasons:
            n_rejected += 1
            print(f"REJECTED  {path}  ({cfg.get('config_id', '?')})")
            for reason in reasons:
                print(f"    - {reason}")
        else:
            n_valid += 1
            print(f"VALID     {path}  ({cfg.get('config_id')})")
    print(f"{n_valid} valid, {n_rejected} rejected")
    if args.expect_invalid:
        return 0 if n_valid == 0 else 1
    return 0 if n_rejected == 0 else 1


def cmd_validate_ledger(args):
    """OPT-01: check experiments/ledger.json parent chain and evidence paths."""
    from experiment_ledger import load_ledger, validate_ledger
    path = args.path
    data = load_ledger(path)
    problems = validate_ledger(data)
    if problems:
        print(f"REJECTED  {path}")
        for p in problems:
            print(f"    - {p}")
        return 1
    print(f"VALID     {path}  (accepted_tip={data.get('accepted_tip')}, entries={len(data.get('entries', []))})")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-config", help="check configs; B0 ids must be the exact prescribed baseline")
    validate.add_argument("paths", nargs="+", type=Path)
    validate.add_argument("--expect-invalid", action="store_true",
                          help="exit 0 only if every given config is rejected (for the invalid fixtures)")
    validate.set_defaults(func=cmd_validate_config)

    ledger = sub.add_parser("validate-ledger", help="OPT-01: validate experiments/ledger.json")
    ledger.add_argument("--path", type=Path, default=REPO / "experiments" / "ledger.json")
    ledger.set_defaults(func=cmd_validate_ledger)

    base = sub.add_parser("baseline", help="B0 run: replay a stream through the fixed-interval scheduler")
    base.add_argument("--config", default=str(REPO / "configs" / "b0_teacher.yaml"))
    base.add_argument("--stream", help="stream manifest (data/manifests/streams/<id>.json) for replay")
    base.add_argument("--camera", action="store_true", help="live camera instead of replay (records session.mkv)")
    base.add_argument("--duration", type=float, help="live camera session length in seconds")
    base.add_argument("--device", default="/dev/video0")
    base.add_argument("--consent-confirmed", action="store_true",
                      help="required with --camera: everyone in view agreed to be recorded")
    base.add_argument("--speed", type=float, default=1.0, help="replay speed; anything but 1 is labelled non_1x")
    platform_runtime.add_platform_arguments(base)
    base.add_argument("--port", type=int)
    base.add_argument("--wall-limit", type=float, help="override run_limits.run_wall_limit_seconds")
    base.add_argument("--ready-timeout", type=int, default=900)
    base.add_argument("--mock-vlm", type=float, metavar="DELAY_S",
                      help="DIAGNOSTIC: no model, fixed delay per job (non-model path / pipeline checks)")
    base.add_argument("--note")
    base.add_argument("--fault-thermal-c", type=float,
                      help="override fault_stop.thermal_c for this run only (characterization safety net)")
    base.add_argument("--fault-thermal-hold-s", type=float,
                      help="override fault_stop.thermal_hold_s for this run only")
    base.set_defaults(func=cmd_baseline)

    summ = sub.add_parser("summarize", help="performance metrics for finished run folder(s)")
    summ.add_argument("runs", nargs="+", type=Path)
    summ.set_defaults(func=cmd_summarize)

    smoke = sub.add_parser("smoke", help="S0 image smoke test (Gate A)")
    platform_runtime.add_platform_arguments(smoke, include_threads=True)
    smoke.add_argument("--port", type=int)
    smoke.add_argument("--ctx", type=int, default=8192)
    smoke.add_argument("--max-tokens", type=int, default=B0_MAX_TOKENS,
                       help="output cap (B0 value by default); thinking stays on, truncation is recorded")
    smoke.add_argument("--request-timeout", type=int, default=3600)
    smoke.add_argument("--ready-timeout", type=int, default=900)
    smoke.add_argument("--describe-images", nargs="*", type=Path,
                       help="images for the describe prompt; pass the flag with no paths for none")
    smoke.add_argument("--people-images", nargs="*", type=Path,
                       help="images for the B0 people prompt; pass the flag with no paths for none")
    smoke.add_argument("--no-telemetry", action="store_true")
    smoke.add_argument("--no-cache-check", action="store_true",
                       help="skip the two repeat requests (cache evidence is then reported as not run)")
    smoke.add_argument("--note", help="free-text purpose of the run, stored in run_manifest.json")
    smoke.add_argument("--fault-thermal-c", type=float, help="TEST ONLY: lower the thermal fault threshold")
    smoke.add_argument("--fault-thermal-hold-s", type=float, help="TEST ONLY: shorten the thermal fault hold time")
    smoke.set_defaults(func=cmd_smoke)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
