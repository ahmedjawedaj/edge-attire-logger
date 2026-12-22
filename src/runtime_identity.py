"""What the selected llama-server executable actually is, and what it can actually do (IF-08).

A path or a `--backend` label is not evidence. Before a run starts we record the binary's own identity
(size, SHA-256), the backends it reports through `--list-devices`, and - when it can be established - the
llama.cpp commit and patches it was built from, either from the Git checkout that contains it or from a
build record written by scripts/build_llama.py.

An official Pi B0 claim needs the pinned commit *and* the approved timing patch in the runtime that is
actually launched. When that cannot be established the run is still allowed, but it is marked
`verified: false` with the reason, and run.py labels it a diagnostic instead of Pi evidence.
"""
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

NOT_ESTABLISHED = "unknown_unverified"
DEVICE_PREFIXES = {"metal": ("MTL",), "cuda": ("CUDA", "GPU"), "cpu": ()}
PROBE_TIMEOUT_S = 120


def run_tool(args, timeout=PROBE_TIMEOUT_S):
    """Run a short tool invocation and return its combined output ('' if it cannot run).

    Only trailing whitespace is removed. `git status --porcelain` encodes the index/work-tree state in
    two leading columns, so " M path" must not become "M path": stripping the left side shifted the path
    by one character and turned the approved patch's own files into apparent foreign changes.
    """
    try:
        done = subprocess.run([str(a) for a in args], capture_output=True, text=True,
                              timeout=timeout, check=False)
    except (OSError, ValueError, subprocess.SubprocessError):
        # A probe never breaks a run: an unrunnable, foreign-architecture or stubbed binary just has no
        # output, which the caller reports as "could not be established".
        return ""
    return ((done.stdout or "") + (done.stderr or "")).rstrip()


def sha256_file(path, chunk=4 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def binary_identity(path, runner=None):
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "present": False}
    stat = path.stat()
    return {"path": str(path), "present": True, "bytes": stat.st_size, "sha256": sha256_file(path),
            "version": (runner or run_tool)([path, "--version"])}


def parse_devices(text):
    """Device identifiers from `llama-server --list-devices` output."""
    devices = []
    for line in (text or "").splitlines():
        line = line.strip()
        found = re.match(r"^([A-Za-z0-9_]+\d*):\s", line)
        if found and not line.lower().startswith("available"):
            devices.append(found.group(1))
    return devices


def probe_devices(server_bin, runner=run_tool):
    """Backends the selected binary actually offers right now."""
    text = runner([str(server_bin), "--list-devices"])
    return {"list_devices_output": text, "devices": parse_devices(text)}


def backend_is_available(backend, devices):
    """(ok, reason) for using `backend` with a binary that reports `devices`."""
    prefixes = DEVICE_PREFIXES.get(backend, ())
    if not prefixes:  # cpu and the inherited Windows build need no accelerator device
        return True, "CPU execution needs no accelerator device"
    if any(device.upper().startswith(prefixes) for device in devices):
        return True, f"{backend} device present: {', '.join(devices)}"
    return False, (f"the selected llama-server reports no {backend} device "
                   f"({', '.join(devices) or 'no devices at all'}). It was probably built without that "
                   f"backend; use --backend cpu or build it with scripts/build_llama.py --backend {backend}.")


def pinned_runtime(repo):
    """The commit and patch set an official B0 runtime must have (read only).

    Patch paths are resolved absolutely: they are handed to `git -C <checkout> apply`, which runs in the
    checkout's directory, so a path relative to the caller's working directory would not be found there
    and the applied patch would be reported as missing.
    """
    root = Path(repo).resolve()
    spec = json.loads((root / "manifests/models.json").read_text())
    patches = sorted((root / "patches/llama.cpp").glob("*.patch"))
    return {"commit": spec.get("llama_cpp_commit"),
            "patches": [{"patch": p.name, "sha256": sha256_file(p), "path": p} for p in patches]}


def checkout_identity(directory, patches, runner=run_tool):
    """Commit, applied-patch state and unapproved source changes of the checkout containing a binary.

    A patch reversing cleanly only shows that its own lines are present. It stays true when unrelated
    files were modified (reported as `foreign_changes`) and also when an unrelated edit was made *inside*
    one of the patched files, which a path allow-list cannot see. So the patched files' contents are
    additionally compared with HEAD plus exactly the approved patch set
    (`source_content_problems`). A binary built from any of those trees is not the approved runtime.
    """
    directory = Path(directory)
    patches = patch_entries(patches)
    while directory != directory.parent and not (directory / ".git").exists():
        directory = directory.parent
    if not (directory / ".git").exists():
        return None
    commit = runner(["git", "-C", str(directory), "rev-parse", "HEAD"])
    if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
        return None
    applied = []
    for patch in patches:
        # An applied patch reverses cleanly; a missing one does not.
        reverses = subprocess.run(["git", "-C", str(directory), "apply", "--reverse", "--check",
                                   str(patch["path"])], capture_output=True).returncode == 0
        applied.append({"patch": patch["patch"], "sha256": patch["sha256"], "applied": reverses})
    status = runner(["git", "-C", str(directory), "status", "--porcelain"])
    allowed = patched_paths(patches)
    foreign = [f"{state} {path}" for state, path in status_entries(status)
               if "?" not in state and "!" not in state and path not in allowed]
    return {"checkout": str(directory), "commit": commit, "patches": applied,
            "local_changes": status, "foreign_changes": foreign,
            "source_content_problems": patched_source_problems(directory, patches)}


def patch_entries(patches):
    """Normalize a patch list: either plain patch file paths or {patch, sha256, path} records.

    scripts/build_llama.py works with the file paths it globbed, pinned_runtime() hands out records, and
    both reuse the checks below.
    """
    entries = []
    for item in patches:
        if isinstance(item, dict):
            entries.append(item)
            continue
        path = Path(item)
        entries.append({"patch": path.name, "sha256": sha256_file(path), "path": path})
    return entries


def head_blob(directory, relative):
    """Exact bytes of a path at HEAD, or None when HEAD does not contain it."""
    done = subprocess.run(["git", "-C", str(directory), "show", f"HEAD:{relative}"],
                          capture_output=True)
    return done.stdout if done.returncode == 0 else None


def expected_patched_sources(directory, patches):
    """({path: bytes}, problem) for HEAD plus exactly the approved patch set.

    The expectation is reconstructed in a throwaway directory: the developer's checkout, index and files
    are only read, never written or staged, and each call gets its own temporary directory so concurrent
    runs cannot collide. `problem` is a message when the expectation could not be built at
    all (for example a patch that no longer applies to HEAD), in which case the sources are empty.
    """
    patches = patch_entries(patches)
    paths = sorted(patched_paths(patches))
    if not paths:
        return {}, None
    with tempfile.TemporaryDirectory(prefix="a2-expected-source-") as workspace:
        workspace = Path(workspace)
        for relative in paths:
            blob = head_blob(directory, relative)
            if blob is None:
                continue  # a path the patch creates; it simply has no HEAD content
            target = workspace / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
        for patch in patches:
            done = subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch["path"])],
                                  cwd=workspace, capture_output=True, text=True)
            if done.returncode:
                detail = (done.stderr or done.stdout or "").strip().splitlines()
                return {}, (f"could not reconstruct the expected sources: {patch['patch']} does not apply "
                            f"to HEAD ({detail[0] if detail else 'no detail'})")
        return {relative: (workspace / relative).read_bytes()
                for relative in paths if (workspace / relative).is_file()}, None


def patched_source_problems(directory, patches):
    """How the tracked sources differ from HEAD plus exactly the approved patch set.

    This is what closes the gap left by a reverse-apply check: that check only proves the patch's own
    lines are present, so an unrelated edit elsewhere *inside* a patched file passed silently. Comparing
    the actual file contents against the reconstructed expectation catches it.
    """
    directory = Path(directory)
    expected, problem = expected_patched_sources(directory, patch_entries(patches))
    if problem:
        return [problem]
    problems = []
    for relative, want in sorted(expected.items()):
        actual = directory / relative
        if not actual.is_file():
            problems.append(f"{relative} is missing from the runtime source tree")
        elif actual.read_bytes() != want:
            problems.append(f"{relative} differs from HEAD plus the approved patch set "
                            "(an edit inside a patched file is still an unapproved source change)")
    return problems


def status_entries(status_text):
    """(state, path) pairs from `git status --porcelain`, without mangling the path.

    Porcelain v1 lines are two state columns, a space and the path. The leading column is a space for a
    work-tree-only change (" M path"), so slicing a fixed offset off a line whose leading space was lost
    silently removed the first character of the path. This parser accepts both the exact form and a
    left-trimmed one, and keeps any line it cannot parse so an unknown shape is reported rather than
    dropped.
    """
    entries = []
    for line in (status_text or "").splitlines():
        if not line.strip():
            continue
        found = re.match(r"^(?P<state>[ MADRCU?!]{1,2})\s(?P<path>.+)$", line)
        if not found:
            entries.append((line[:2], line[2:].lstrip()))
            continue
        path = found.group("path")
        if " -> " in path:  # rename/copy: the path that exists now is the destination
            path = path.split(" -> ", 1)[1]
        entries.append((found.group("state"), path.strip('"')))
    return entries


def patched_paths(patches):
    """Repository paths the approved patches touch, so an applied patch is not read as foreign work."""
    paths = set()
    for patch in patch_entries(patches):
        try:
            text = Path(patch["path"]).read_text(errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if line.startswith("diff --git "):
                parts = line.split()
                paths.update(part.split("/", 1)[1] for part in parts[2:4] if "/" in part)
    return paths


def version_commit(version_text):
    """The commit llama-server reports in its own --version output, if it reports one."""
    found = re.search(r"commit\s+([0-9a-f]{7,40})", version_text or "")
    return found.group(1) if found else None


def commits_agree(left, right):
    """True when two commit strings are the same commit (one may be the short form of the other)."""
    if not left or not right:
        return False
    shorter, longer = sorted((left, right), key=len)
    return longer.startswith(shorter)


def build_record_for(sha256, evidence_root):
    """A scripts/build_llama.py build.json whose recorded executable matches this binary."""
    root = Path(evidence_root)
    if not root.is_dir():
        return None
    for record_path in sorted(root.glob("*/build.json")):
        try:
            record = json.loads(record_path.read_text())
        except (OSError, ValueError):
            continue
        if any(item.get("sha256") == sha256 for item in record.get("executables", [])):
            return {"build_record": str(record_path), "commit": record.get("llama_cpp_commit"),
                    "patches": record.get("patches", []), "backend": record.get("backend"),
                    "cmake_configure": record.get("cmake_configure")}
    return None


def describe_runtime(repo, server_bin, backend=None, runner=run_tool, probe=True):
    """Full provenance for the executable that will actually be launched.

    `verified` is true only when the launched binary can be tied to the pinned llama.cpp commit with the
    approved timing patch applied, its own --version does not contradict that commit, and no source
    changes beyond the approved patch are present. Everything that could not be established is reported,
    never guessed.

    Known limit, recorded as `provenance_strength`: a build record matches the executable by SHA-256, but
    a Git checkout only shows the *source* a binary was presumably built from. A checkout at the right
    commit with the patch applied is inferred provenance, not proof that this binary contains the patch;
    a stale binary from an earlier build of the same tree would look the same. No further build
    attestation machinery is added here - the limit is stated instead of hidden.
    """
    repo = Path(repo).resolve()
    pinned = pinned_runtime(repo)
    identity = binary_identity(server_bin, runner=runner)
    record = {"binary": identity, "pinned_commit": pinned["commit"],
              "pinned_patches": [{"patch": p["patch"], "sha256": p["sha256"]} for p in pinned["patches"]],
              "commit": NOT_ESTABLISHED, "patches": NOT_ESTABLISHED, "source": NOT_ESTABLISHED,
              "provenance_strength": NOT_ESTABLISHED, "verified": False, "reasons": []}
    if not identity.get("present"):
        record["reasons"].append(f"no executable at {identity['path']}")
        return record
    if probe:
        record.update(probe_devices(server_bin, runner=runner))
        if backend:
            ok, reason = backend_is_available(backend, record["devices"])
            record["backend_available"], record["backend_reason"] = ok, reason
    # A matching build record identifies this exact executable by hash, so it is preferred over the
    # weaker "the surrounding source tree looks right" inference.
    build = build_record_for(identity.get("sha256"), repo / "third_party/build_evidence")
    checkout = checkout_identity(Path(server_bin).parent, pinned["patches"], runner=runner)
    if build:
        record.update(source="build_record", commit=build["commit"], patches=build["patches"],
                      build_record=build["build_record"], build_backend=build.get("backend"),
                      provenance_strength="build_record_matches_executable_sha256")
    elif checkout:
        record.update(source="git_checkout", commit=checkout["commit"], patches=checkout["patches"],
                      checkout=checkout["checkout"], checkout_local_changes=checkout["local_changes"],
                      provenance_strength="source_checkout_inferred_not_binary_attestation")
    else:
        record["reasons"].append("the binary is not inside a Git checkout and no build record in "
                                 "third_party/build_evidence matches its SHA-256")
        return record
    if checkout and checkout["foreign_changes"]:
        record["foreign_source_changes"] = checkout["foreign_changes"]
        record["reasons"].append("the runtime source tree has changes beyond the approved timing patch: "
                                 + "; ".join(checkout["foreign_changes"]))
    if checkout and checkout["source_content_problems"]:
        # Content, not just paths: an edit inside a patched file is still an unapproved source change.
        record["source_content_problems"] = checkout["source_content_problems"]
        record["reasons"].append("the patched runtime sources are not HEAD plus exactly the approved "
                                 "patch set: " + "; ".join(checkout["source_content_problems"]))
    if not commits_agree(record["commit"], pinned["commit"]):
        record["reasons"].append(f"runtime commit {record['commit']} is not the pinned {pinned['commit']}")
    reported = version_commit(identity.get("version"))
    record["version_commit"] = reported
    if reported and not commits_agree(reported, pinned["commit"]):
        record["reasons"].append(f"the executable's own --version reports commit {reported}, which is not "
                                 f"the pinned {pinned['commit']}")
    elif not reported:
        record["version_commit_note"] = ("the --version output carries no commit, so it could not confirm "
                                         "the build")
    expected = {p["sha256"] for p in pinned["patches"]}
    present = {p["sha256"] for p in record["patches"] if p.get("applied") or p.get("state") in
               ("applied", "already_applied")}
    if not expected <= present:
        record["reasons"].append("the approved timing patch is not applied in this runtime "
                                 "(stage timings would be missing)")
    record["verified"] = not record["reasons"]
    return record
