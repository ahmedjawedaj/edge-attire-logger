"""Check the actual model bytes against manifests/models.json **before** anything is loaded.

A file with the right name is not the right model: a fresh native conversion has the same size, the same
tensor table and a different hash (docs/PLATFORM_RUNTIME.md). An official baseline run must
therefore verify the real bytes before the server starts, and a mismatch must block the run instead of
producing a "completed" result with unknown weights.

Hashing multi-GB files on every run is avoided with a cache keyed on the file's immutable state
(path, size, mtime_ns, inode, device). Any change invalidates the entry, and `.sha256` sidecar files
written by other tools are never trusted as evidence.
"""
import hashlib
import json
import os
import tempfile
from pathlib import Path

CACHE_ENV = "EDGELOG_MODEL_HASH_CACHE"
ROLE_BY_MANIFEST_ROLE = {"baseline_language_decoder": "language", "baseline_vision_encoder_projector": "vision"}


class ModelGuardError(RuntimeError):
    """The baseline model specification itself could not be read."""


def cache_path():
    """Hash cache location: outside the repository and outside the model folder."""
    override = os.environ.get(CACHE_ENV)
    if override:
        return Path(override)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "a2-edgelog" / "model_hashes.json"


def file_state(path):
    """Immutable-state key for a file; any difference means it must be hashed again."""
    stat = Path(path).stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino, "device": stat.st_dev}


def sha256_file(path, chunk=4 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def load_cache(path=None):
    path = Path(path or cache_path())
    try:
        entries = json.loads(path.read_text())
        return entries if isinstance(entries, dict) else {}
    except (OSError, ValueError):
        return {}


def save_cache(entries, path=None):
    path = Path(path or cache_path())
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
            json.dump(entries, stream, indent=1)
            temporary = Path(stream.name)
        temporary.replace(path)
    except OSError:
        pass  # a cache we cannot write is not a reason to fail a run


def digest_for(path, cache=None, use_cache=True):
    """(sha256, source) for a file, reusing a cached digest only for an unchanged file."""
    path = Path(path)
    state = file_state(path)
    key = str(path.resolve())
    entry = (cache or {}).get(key) if use_cache else None
    if entry and all(entry.get(field) == state[field] for field in state):
        return entry["sha256"], "cached_for_unchanged_file"
    digest = sha256_file(path)
    if cache is not None:
        cache[key] = {**state, "sha256": digest}
    return digest, "hashed"


def baseline_artifacts(repo):
    """{role: artifact} from manifests/models.json; read only, never edited to accept a file."""
    path = Path(repo) / "manifests/models.json"
    try:
        spec = json.loads(path.read_text())
        artifacts = {ROLE_BY_MANIFEST_ROLE[a["role"]]: a for a in spec["artifacts"]
                     if a["role"] in ROLE_BY_MANIFEST_ROLE}
    except (OSError, ValueError, KeyError) as exc:
        raise ModelGuardError(f"Cannot read the baseline model specification {path}: {exc}") from exc
    if set(artifacts) != {"language", "vision"}:
        raise ModelGuardError(f"{path} does not declare both baseline artifacts")
    return artifacts


def verify_models(files, repo, use_cache=True, cache_file=None):
    """Verify {role: path} against the frozen manifest before any model is loaded.

    Returns a record with one entry per file (expected and actual size/SHA-256, how the digest was
    obtained) plus `ok` and human-readable `problems`. Nothing is written to the model folder.
    """
    artifacts = baseline_artifacts(repo)
    cache = load_cache(cache_file) if use_cache else {}
    entries, problems = [], []
    for role, path in files.items():
        artifact = artifacts.get(role)
        path = Path(path)
        entry = {"role": role, "path": str(path), "file": path.name,
                 "expected_file": artifact["file"] if artifact else None,
                 "expected_bytes": artifact["bytes"] if artifact else None,
                 "expected_sha256": artifact["sha256"] if artifact else None}
        if artifact is None:
            entry.update(matches=False, reason=f"no baseline artifact declared for role {role}")
            problems.append(entry["reason"])
            entries.append(entry)
            continue
        if not path.is_file():
            entry.update(matches=False, reason=f"missing model file: {path}")
            problems.append(entry["reason"])
            entries.append(entry)
            continue
        state = file_state(path)
        entry.update(bytes=state["bytes"], state=state)
        if state["bytes"] != artifact["bytes"]:
            entry.update(matches=False, sha256=None, hash_source="not_hashed_size_mismatch",
                         reason=(f"{path} has {state['bytes']} bytes, the frozen {artifact['file']} has "
                                 f"{artifact['bytes']}"))
            problems.append(entry["reason"])
            entries.append(entry)
            continue
        digest, source = digest_for(path, cache=cache, use_cache=use_cache)
        entry.update(sha256=digest, hash_source=source, matches=digest == artifact["sha256"])
        if not entry["matches"]:
            entry["reason"] = (f"{path} has SHA-256 {digest}, not the frozen {artifact['file']} hash "
                               f"{artifact['sha256']}. A file with the right name and size can still be a "
                               f"different conversion; do not edit manifests/models.json to accept it.")
            problems.append(entry["reason"])
        entries.append(entry)
    if use_cache:
        save_cache(cache, cache_file)
    return {"checked_against": "manifests/models.json", "ok": not problems, "problems": problems,
            "artifacts": entries}


def unchanged_since(record):
    """True when every verified file still has the exact state it had during verification."""
    for entry in record.get("artifacts", []):
        state = entry.get("state")
        if not state:
            return False
        try:
            if file_state(entry["path"]) != state:
                return False
        except OSError:
            return False
    return True


def manifest_artifacts(record):
    """model_artifacts entries for the run manifest, reusing the verified hashes."""
    return [{"path": entry["path"], "bytes": entry.get("bytes"), "sha256": entry.get("sha256"),
             "matches_frozen_manifest": entry.get("matches")} for entry in record.get("artifacts", [])]
