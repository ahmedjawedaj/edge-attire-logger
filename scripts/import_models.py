#!/usr/bin/env python3
"""Publish an already-converted baseline GGUF file only when it matches manifests/models.json exactly.

This is the import path for the frozen originals (for example files copied from the Pi or the Windows
conversion host). Native conversion on another machine can differ in a few F32 values, so a candidate is
never accepted on filename or size alone, and a rejected candidate is kept for inspection:

    python3 scripts/import_models.py --model-root ~/EdgeLog_models --candidate-dir ~/EdgeLog_models/import_pi5
    python3 scripts/import_models.py --model-root ~/EdgeLog_models --candidate ~/incoming/qwen3.5-2b-bf16.gguf

Hashes and sizes come from manifests/models.json and are read only: a mismatch is a failed import, never
a reason to edit the baseline manifest. Verification and checksum writing are reused from
scripts/prepare_models.py so there is one implementation of "accepted model".
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
import prepare_models as prep  # noqa: E402

PreparationError = prep.PreparationError


def settled_size(path, settle_seconds, sleep=time.sleep):
    """Size of a file that is not being written any more, or None while it still changes."""
    path = Path(path)
    first = path.stat().st_size
    if settle_seconds <= 0:
        return first
    sleep(settle_seconds)
    second = path.stat().st_size
    return first if first == second else None


def match_by_size(artifacts, size):
    return [artifact for artifact in artifacts if artifact["bytes"] == size]


def identify(candidate, artifacts, *, settle_seconds, sleep=time.sleep, hash_file=None):
    """Which baseline artifact this candidate is, or PreparationError explaining why it is not one."""
    candidate = Path(candidate)
    if candidate.name.startswith("."):
        raise PreparationError(f"{candidate} looks like an in-flight copy (hidden/temporary name). "
                               "Wait for the transfer to finish and pass the final file name.")
    if not candidate.is_file():
        raise PreparationError(f"Candidate is not a file: {candidate}")
    size = settled_size(candidate, settle_seconds, sleep=sleep)
    if size is None:
        raise PreparationError(f"{candidate} is still being written (its size changed during the check). "
                               "Wait for the copy to complete, then rerun.")
    sized = match_by_size(artifacts, size)
    if not sized:
        expected = ", ".join(f"{a['file']}={a['bytes']}" for a in artifacts)
        raise PreparationError(f"{candidate} has {size} bytes, which matches no baseline artifact "
                               f"({expected}). It is either incomplete or a different model; it was not "
                               "touched and no manifest value was changed.")
    digest = (hash_file or prep.sha256)(candidate)
    for artifact in sized:
        if digest == artifact["sha256"]:
            return artifact, digest
    wanted = "\n  ".join(f"{a['file']}: {a['sha256']}" for a in sized)
    raise PreparationError(f"{candidate} has the right size but SHA-256 {digest}, which is not the frozen "
                           f"baseline hash.\nExpected one of:\n  {wanted}\n"
                           "Keep this file aside as a diagnostic candidate (see docs/PLATFORM_RUNTIME.md); "
                           "do not rename it into an accepted filename and do not edit manifests/models.json.")


def publish(candidate, target, artifact, digest, *, move=False, hash_file=None):
    """Stage next to the target, re-verify the copy, then replace atomically and write the checksum."""
    candidate, target = Path(candidate), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_name(target.name + ".importing")
    if staged.exists():
        raise PreparationError(f"An unfinished import exists: {staged}. Inspect/move it aside before retrying.")
    shutil.copyfile(candidate, staged)
    try:
        staged_digest = (hash_file or prep.sha256)(staged)
        if staged_digest != digest or staged.stat().st_size != artifact["bytes"]:
            raise PreparationError(f"The copy of {candidate} into {staged} does not match the verified source "
                                   f"({staged_digest}); the local copy failed. The target was not replaced.")
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    staged.replace(target)
    prep.write_checksum(target, digest)
    if move:
        candidate.unlink()
    return target


def record_import(output, entries):
    """Append text-only import evidence next to the published models."""
    path = Path(output) / "imports.json"
    history = []
    if path.is_file():
        try:
            history = json.loads(path.read_text())
        except ValueError:
            history = []
    history.extend(entries)
    path.write_text(json.dumps(history, indent=2) + "\n")
    return path


def candidate_paths(args):
    paths = list(args.candidate or [])
    scanned = []
    for directory in args.candidate_dir or []:
        directory = Path(directory).expanduser()
        if not directory.is_dir():
            raise PreparationError(f"--candidate-dir is not a directory: {directory}")
        scanned.append(directory)
        paths.extend(sorted(p for p in directory.iterdir() if p.is_file() and not p.name.startswith(".")))
    if not paths and scanned:
        raise PreparationError(f"No candidate files in {', '.join(str(d) for d in scanned)}. Hidden and "
                               "temporary names are skipped, so a transfer that is still running has "
                               "nothing to import yet; rerun when the final file name appears.")
    if not paths:
        raise PreparationError("Give at least one --candidate file or --candidate-dir folder.")
    return [Path(p).expanduser() for p in paths]


def import_candidates(args, spec):
    output = Path(args.model_root) / "gguf"
    artifacts = spec["artifacts"]
    entries, failures = [], []
    for candidate in candidate_paths(args):
        entry = {"candidate": str(candidate),
                 "checked_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
        try:
            if args.dry_run:
                size = candidate.stat().st_size
                sized = match_by_size(artifacts, size)
                entry.update(action="dry_run", bytes=size,
                             size_matches=[a["file"] for a in sized],
                             target=str(output / sized[0]["file"]) if sized else None,
                             expected_sha256=sized[0]["sha256"] if sized else None)
                print(json.dumps(entry, indent=2))
                entries.append(entry)
                continue
            artifact, digest = identify(candidate, artifacts, settle_seconds=args.settle_seconds)
            target = output / artifact["file"]
            entry.update(artifact=artifact["file"], sha256=digest, bytes=artifact["bytes"],
                         target=str(target), note=args.note)
            if target.is_file():
                prep.verify_artifact(target, artifact)  # refuses to overwrite a mismatched accepted file
                prep.write_checksum(target, digest)
                entry["action"] = "already_published"
                print(f"Already published and verified: {target}")
            else:
                publish(candidate, target, artifact, digest, move=args.move)
                entry["action"] = "moved" if args.move else "copied"
                print(f"PUBLISHED {target}\n  sha256 {digest}  ({artifact['bytes']} bytes, verified twice)")
        except (PreparationError, OSError) as exc:
            entry.update(action="rejected", reason=str(exc))
            failures.append(str(exc))
            print(f"REJECTED {candidate}\n{exc}", file=sys.stderr)
        entries.append(entry)
    if not args.dry_run:
        print(f"import evidence: {record_import(output, entries)}")
    published = {entry.get("artifact") for entry in entries if entry.get("action") in
                 ("copied", "moved", "already_published")}
    missing = [a["file"] for a in artifacts if a["file"] not in published]
    if missing and not args.dry_run:
        print(f"Still waiting for: {', '.join(missing)} (baseline needs both files)")
    if failures:
        raise PreparationError(f"{len(failures)} candidate(s) rejected; nothing accepted on a mismatch.")
    return entries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-root", type=Path, default=Path.home() / "EdgeLog_models",
                        help="published files go in <model-root>/gguf (default: ~/EdgeLog_models)")
    parser.add_argument("--candidate", type=Path, action="append", help="a converted/copied GGUF file to check")
    parser.add_argument("--candidate-dir", type=Path, action="append",
                        help="folder of candidates (for example a staging folder for files copied from the Pi)")
    parser.add_argument("--move", action="store_true", help="delete the candidate after a verified publish")
    parser.add_argument("--settle-seconds", type=float, default=2.0,
                        help="wait and recheck the size, so a file still being copied is not hashed")
    parser.add_argument("--note", help="free text stored in imports.json (for example the source machine)")
    parser.add_argument("--dry-run", action="store_true", help="show sizes/targets without hashing or writing")
    args = parser.parse_args(argv)
    args.model_root = args.model_root.expanduser().resolve()
    try:
        import_candidates(args, prep.load_spec())
    except (PreparationError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
