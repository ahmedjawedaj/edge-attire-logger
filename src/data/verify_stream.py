"""Verify a stream manifest against the frames on this machine before a run.

Two explicit modes:

- `official` (default, used by every official replay): the manifest must declare a finite positive FPS and a
  duration consistent with its frames; **every** frame needs a well-formed SHA-256 that matches the bytes on
  this machine, a finite non-boolean timestamp >= 0 that strictly increases, and image bytes that really
  decode (a recorded hash only proves the bytes are the expected ones, not that they are a usable frame).
  Declared ground-truth events must be well formed, uniquely identified, inside the stream and covered by
  frames, and every one must declare `window_source: inspected` (FIX-04: a provisional ground-truth
  face-span window, a missing value or any other value is a problem whatever the manifest's `purpose` says;
  face timestamps and undeclared windows never stand in for inspected passage boundaries in official
  evidence).
- `diagnostic`: the same structural, timestamp and decodability checks, but recorded hashes and declared
  events may be absent (e.g. the campus dry-run capture). A diagnostic result is **never** official evidence;
  `run.py` selects it only for manifests whose `purpose` starts with DIAGNOSTIC, and labels the run
  accordingly.

Timing conventions preserved: `t` is seconds in the source stream, either the composer's fixed 1/FPS grid or a
capture's real timestamps (variable intervals, see the campus dry-run manifest). `duration_s` may therefore
equal the last frame timestamp (capture) or that timestamp plus one frame period (composer); anything shorter
or longer is a problem.

Image validation decodes each distinct frame file once (Pillow, already a host requirement; about 3 ms per
800x600 JPEG) and reports the observed frame size. Original camera/dataset JPEGs are accepted as they are: no
format, colour or quality rule is applied, only "does this decode" and "do all frames share one size".
`strict_declared_inputs=True` (what `run.py` and the CLI use for an official run) additionally requires image
validation to be available and the declared `width`/`height` to match the frames; it stays off by default so
existing callers and fixtures that declare a nominal resolution keep working.

Any problem blocks the run: nothing is skipped, re-timed or silently repaired. Malformed manifest structures
are reported as validation problems rather than raising.

Usage: python -m data.verify_stream data/manifests/streams/<id>.json [--data-root D:/EdgeLog_data]
       python -m data.verify_stream <manifest> --mode diagnostic [--no-hash] [--no-image-check]
"""
import argparse
import bisect
import hashlib
import io
import json
import math
import os
import re
import sys
from pathlib import Path

from data.passage_validation import INSPECTED_WINDOW_SOURCE, PROVISIONAL_WINDOW_SOURCE

OFFICIAL = "official"
DIAGNOSTIC = "diagnostic"
MODES = (OFFICIAL, DIAGNOSTIC)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_FPS = 30.0        # ReplaySource's fallback when a diagnostic manifest declares no FPS
PILLOW_HINT = "install Pillow (requirements-host.txt pins Pillow==11.1.0)"
# Composed manifests round frame times to 4 and durations/event windows to 3 decimals, so duration and event
# comparisons allow one millisecond of rounding. Real inconsistencies (a duration ending before the last
# frame, an event outside the stream) are orders of magnitude larger.
TOL = 1e-3


def _finite(value):
    """value as a float when it is a real finite number (booleans excluded), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return None if math.isnan(number) or math.isinf(number) else number


def _positive_int(value):
    """value when it is a positive integer (booleans excluded), else None."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def load_manifest(source):
    """(manifest, problems): read a stream manifest from a path, or accept an already parsed object.

    Never raises for ordinary bad input: an unreadable file, invalid JSON or a non-object manifest comes back
    as (None, [problem]) so the caller can block the run with a useful message instead of a traceback.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        try:
            source = json.loads(path.read_text())
        except OSError as exc:
            return None, [f"manifest {path} cannot be read ({type(exc).__name__}: {exc})"]
        except ValueError as exc:
            return None, [f"manifest {path} is not valid JSON ({exc})"]
    if not isinstance(source, dict):
        return None, [f"manifest must be a JSON object, got {type(source).__name__}"]
    return source, []


def _image_decoder():
    """(decode, unavailable_reason). decode(bytes) -> (size, error) using Pillow, or None when it is absent."""
    try:
        from PIL import Image
    except ImportError as exc:
        return None, f"Pillow is not installed ({exc}); {PILLOW_HINT}"

    def decode(data):
        try:
            with Image.open(io.BytesIO(data)) as img:
                img.load()          # full decode: a truncated or corrupt scan fails here, not on open()
                return img.size, None
        except Exception as exc:    # untrusted bytes: Pillow raises OSError/UnidentifiedImageError/ValueError
            return None, f"{type(exc).__name__}: {exc}"

    return decode, None


def verify_stream(manifest, data_root, check_hash=True, max_problems=50, mode=OFFICIAL,
                  check_images=True, strict_declared_inputs=False):
    """Return (problems, stats). problems is a list of strings; empty means the stream is safe to run.

    mode: "official" (strict; the only mode allowed to produce official evidence) or "diagnostic".
    check_hash=False and check_images=False are diagnostic-only options; an official verification reports
    them and verifies anyway.
    strict_declared_inputs: also require image validation to be available and the declared width/height to
    match the frames (set by run.py and the CLI for an official run; see the module docstring).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    official = mode == OFFICIAL
    problems = []

    def add(msg):
        if len(problems) < max_problems:
            problems.append(msg)
        elif len(problems) == max_problems:
            problems.append("... more problems not shown")

    def stats(frames=0, missing=0, hashed=0, unhashed=0, files=0, events=0, fps=None, duration=None,
              images=0, bad_images=0, sizes=(), image_validation="off"):
        return {"mode": mode, "frames": frames, "missing": missing, "hash_checked": hashed,
                "hash_missing": unhashed, "unique_frame_files": files, "events": events,
                "fps": fps, "duration_s": duration, "image_checked": images, "image_failed": bad_images,
                "frame_sizes": [f"{w}x{h}" for w, h in sizes], "image_validation": image_validation}

    manifest, load_problems = load_manifest(manifest)
    for msg in load_problems:
        add(msg)
    if manifest is None:
        return problems, stats()
    data_root = Path(data_root)

    if official and not check_hash:
        add("official replay cannot skip SHA-256 verification "
            "(use mode='diagnostic' for weaker, explicitly diagnostic checks)")
        check_hash = True
    if official and not check_images:
        add("official replay cannot skip frame image validation "
            "(use mode='diagnostic' for weaker, explicitly diagnostic checks)")
        check_images = True
    decode, image_unavailable = _image_decoder() if check_images else (None, None)
    if image_unavailable:
        if strict_declared_inputs:
            add(f"frame images cannot be validated: {image_unavailable}")
        decode = None
    image_validation = "off" if not check_images else ("pillow" if decode else "unavailable")

    declared_fps = manifest.get("fps")
    fps = _finite(declared_fps)
    if fps is not None and fps <= 0:
        fps = None
    if fps is None and (official or declared_fps is not None):
        add(f"fps must be a finite positive number, got {declared_fps!r}")
    period = 1.0 / (fps or DEFAULT_FPS)

    frames = manifest.get("frames")
    if frames is None:
        frames = []
        add("manifest has no frames")
    elif not isinstance(frames, list):
        add(f"frames must be a list, got {type(frames).__name__}")
        frames = []
    elif not frames:
        add("manifest has no frames")

    prev_t = None
    times = []
    hashed = missing = unhashed = images = bad_images = 0
    # One read per distinct frame file (background gap frames repeat a handful of files thousands of times):
    # path -> {"state", "digest", "size", "image_error"}.
    read_cache = {}
    sizes = {}          # (w, h) -> first path seen with that size
    for i, f in enumerate(frames):
        if not isinstance(f, dict):
            add(f"frame {i}: entry must be an object, got {type(f).__name__}")
            continue
        t = _finite(f.get("t"))
        if t is None or t < 0:
            add(f"frame {i}: invalid timestamp {f.get('t')!r}")
        elif prev_t is not None and t <= prev_t:
            add(f"frame {i}: timestamp {t} not after previous {prev_t}")
        else:
            prev_t = t
            times.append(t)

        path = f.get("path")
        if not path:
            add(f"frame {i}: no path")
            continue
        if not isinstance(path, str):
            add(f"frame {i}: path must be a string, got {type(path).__name__}")
            continue

        recorded = f.get("sha256")
        if recorded is None:
            unhashed += 1
            if official:
                add(f"frame {i}: no recorded sha256 for {path} (official replay verifies every frame)")
        elif not (isinstance(recorded, str) and SHA256_RE.match(recorded)):
            add(f"frame {i}: sha256 must be 64 lowercase hex characters, got {recorded!r}")
            recorded = None

        entry = read_cache.get(path)
        if entry is None:
            entry = {"state": "ok", "digest": None, "size": None, "image_error": None}
            try:
                data = (data_root / path).read_bytes()
            except OSError as exc:
                entry["state"], entry["digest"] = "unreadable", type(exc).__name__
            else:
                if not data:
                    entry["state"] = "empty"
                else:
                    entry["digest"] = hashlib.sha256(data).hexdigest()
                    if decode:
                        entry["size"], entry["image_error"] = decode(data)
            read_cache[path] = entry
        if entry["state"] == "unreadable":
            missing += 1
            add(f"frame {i}: missing or unreadable {path} ({entry['digest']})")
            continue
        if entry["state"] == "empty":
            add(f"frame {i}: empty file {path}")
            continue
        if check_hash and recorded:
            hashed += 1
            if entry["digest"] != recorded:
                add(f"frame {i}: SHA-256 mismatch for {path}")
        if decode:
            if entry["image_error"]:
                bad_images += 1
                # A matching SHA-256 only proves the bytes are the recorded ones: a corrupt or truncated
                # JPEG can hash correctly and still be unusable as model input.
                add(f"frame {i}: {path} does not decode as an image ({entry['image_error']})")
            else:
                images += 1
                sizes.setdefault(entry["size"], path)

    # Frame geometry: every frame of one stream has one size, and (for an official run) that size is the one
    # the manifest declares, because the run manifest reports it as the source resolution.
    if len(sizes) > 1:
        shown = ", ".join(f"{w}x{h} ({p})" for (w, h), p in sorted(sizes.items())[:4])
        add(f"frames do not all have the same size: {shown}")
    declared_w, declared_h = _positive_int(manifest.get("width")), _positive_int(manifest.get("height"))
    declared_size = (declared_w, declared_h) if declared_w and declared_h else None
    if declared_size is None and (official or manifest.get("width") is not None
                                  or manifest.get("height") is not None):
        add(f"width/height must be positive integers, got {manifest.get('width')!r}x{manifest.get('height')!r}")
    if strict_declared_inputs and declared_size:
        for size, first_path in sorted(sizes.items()):
            if size != declared_size:
                add(f"frames are {size[0]}x{size[1]} but the manifest declares "
                    f"{declared_size[0]}x{declared_size[1]} (e.g. {first_path})")

    last_t = times[-1] if times else None
    declared_duration = manifest.get("duration_s")
    duration = _finite(declared_duration)
    if duration is not None and duration <= 0:
        duration = None
    if declared_duration is None:
        if official:
            add("duration_s missing (an official stream declares its duration)")
    elif duration is None:
        add(f"duration_s must be a finite positive number, got {declared_duration!r}")
    elif last_t is not None:
        if duration < last_t - TOL:
            add(f"duration_s {duration} ends before the last frame timestamp {last_t}")
        elif duration > last_t + period + TOL:
            add(f"duration_s {duration} is more than one frame period ({period:.4f} s) after the last frame "
                f"timestamp {last_t}")
    ends = [x for x in (duration, last_t + period if last_t is not None else None) if x is not None]
    stream_end = max(ends) if ends else 0.0

    # Declared events must be consistent and really covered by frames. How many events an evaluation stream
    # must contain is the scoring contract's business (IF-05), not this frame/hash integrity check.
    events = manifest.get("events")
    if events is None:
        events = []
    elif not isinstance(events, list):
        add(f"events must be a list, got {type(events).__name__}")
        events = []
    seen_ids = set()
    for k, e in enumerate(events):
        if not isinstance(e, dict):
            add(f"event {k}: entry must be an object, got {type(e).__name__}")
            continue
        event_id = e.get("event_id")
        if not isinstance(event_id, str) or not event_id:
            add(f"event {k}: event_id must be a non-empty string, got {event_id!r}")
        elif event_id in seen_ids:
            add(f"event {event_id}: duplicate event_id")
        else:
            seen_ids.add(event_id)
        window_source = e.get("window_source")
        if official and window_source == PROVISIONAL_WINDOW_SOURCE:
            add(f"event {event_id}: window_source {PROVISIONAL_WINDOW_SOURCE} (ground-truth face span) is "
                "diagnostic only; official streams need inspected passage windows")
        elif official and window_source != INSPECTED_WINDOW_SOURCE:
            # Allow-list, not deny-list: a window nobody declared as inspected is not official evidence.
            shown = "missing" if window_source is None else f"is {window_source!r}"
            add(f"event {event_id}: window_source {shown}; official streams need "
                f"window_source {INSPECTED_WINDOW_SOURCE!r} (an inspected passage window) on every event")
        entry_t, exit_t = _finite(e.get("entry_t")), _finite(e.get("exit_t"))
        if entry_t is None or exit_t is None:
            add(f"event {event_id}: entry/exit must be finite numbers, "
                f"got {e.get('entry_t')!r}..{e.get('exit_t')!r}")
            continue
        if not 0 <= entry_t < exit_t <= stream_end + TOL:
            add(f"event {event_id}: entry/exit {entry_t}..{exit_t} outside the stream or reversed")
            continue
        j = bisect.bisect_left(times, entry_t - TOL)
        if not (j < len(times) and times[j] <= exit_t + TOL):
            add(f"event {event_id}: no stream frame lies inside {entry_t}..{exit_t}")

    return problems, stats(frames=len(frames), missing=missing, hashed=hashed, unhashed=unhashed,
                           files=len(read_cache), events=len(events), fps=fps, duration=duration,
                           images=images, bad_images=bad_images, sizes=sorted(sizes),
                           image_validation=image_validation)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stream", type=Path)
    ap.add_argument("--data-root", default=os.environ.get("EDGELOG_DATA_ROOT", str(Path.home() / "data")))
    ap.add_argument("--mode", choices=MODES, default=OFFICIAL,
                    help="official: strict replay contract (default); diagnostic: weaker, never official evidence")
    ap.add_argument("--no-hash", action="store_true",
                    help="skip SHA-256 (existence/timestamps only); --mode diagnostic only")
    ap.add_argument("--no-image-check", action="store_true",
                    help="skip decoding each frame image; --mode diagnostic only")
    args = ap.parse_args()
    for flag, name in ((args.no_hash, "--no-hash"), (args.no_image_check, "--no-image-check")):
        if flag and args.mode != DIAGNOSTIC:
            ap.error(f"{name} weakens frame integrity: it needs --mode diagnostic (never official evidence)")
    problems, stats = verify_stream(args.stream, args.data_root, check_hash=not args.no_hash, mode=args.mode,
                                    check_images=not args.no_image_check, strict_declared_inputs=True)
    if args.mode == DIAGNOSTIC:
        print("DIAGNOSTIC verification (weaker checks; not official replay evidence)")
    print(f"{args.stream.name}: {stats}")
    for p in problems:
        print("  PROBLEM:", p)
    print("OK" if not problems else f"BLOCKED: {len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
