#!/usr/bin/env python3
"""Build the pinned llama.cpp runtime for a developer host (macOS or Linux), CPU or an explicit GPU backend.

The Pi build stays with scripts/setup_pi.sh and its third_party/llama.cpp checkout: this helper refuses to
touch it. Each platform/backend pair gets its own checkout under third_party/, so a build never resets or
reconfigures another developer's work. The commit comes from manifests/models.json (read only) and the
approved timing patch in patches/llama.cpp/ is applied idempotently.

Nothing built here is Pi evidence: host binaries only support local development, unit/integration tests
and clearly labelled host diagnostics.

    python3 scripts/build_llama.py --dry-run                 show the plan, touch nothing
    python3 scripts/build_llama.py --backend cpu             build the CPU runtime for this host
    python3 scripts/build_llama.py --backend metal           macOS GPU backend (shaders embedded as source)
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
import platform_runtime as pr  # noqa: E402
import runtime_identity as ri  # noqa: E402  (shared git-porcelain parser)

LLAMA_URL = "https://github.com/ggml-org/llama.cpp.git"
TARGETS = ("llama-server", "llama-mtmd-cli", "llama-cli", "llama-bench", "llama-quantize")
MIN_CMAKE = (3, 14)

# Explicit per-backend flags. CPU builds switch Metal/CUDA/BLAS off so a CPU-only run cannot be reported
# as accelerated; GPU builds switch exactly one accelerator on.
BACKEND_FLAGS = {
    (pr.MAC, pr.CPU): ["-DGGML_METAL=OFF", "-DGGML_BLAS=OFF", "-DGGML_CUDA=OFF"],
    (pr.MAC, pr.METAL): ["-DGGML_METAL=ON", "-DGGML_METAL_EMBED_LIBRARY=ON", "-DGGML_CUDA=OFF"],
    (pr.LINUX, pr.CPU): ["-DGGML_CUDA=OFF", "-DGGML_BLAS=OFF", "-DGGML_METAL=OFF"],
    (pr.LINUX, pr.CUDA): ["-DGGML_CUDA=ON", "-DGGML_METAL=OFF"],
}
BASE_FLAGS = ["-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF"]


class BuildError(RuntimeError):
    """A build the helper refuses to start, or a failed build step."""


def command(args, *, capture=False, check=True, output=None, quiet=False):
    """Run an argument array without a shell, so paths with spaces stay one argument.

    Captured output keeps its leading whitespace (only the right side is trimmed), because
    `git status --porcelain` puts the state in two leading columns and " M path" must not become
    "M path".
    """
    args = [str(arg) for arg in args]
    if not quiet:
        print("+ " + shlex.join(args), flush=True)
    if output:
        with Path(output).open("w") as stream:
            result = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=False)
        text = ""
    else:
        result = subprocess.run(args, text=True, capture_output=capture, check=False)
        text = ((result.stdout or "") + (result.stderr or "")) if capture else ""
    if check and result.returncode:
        raise BuildError(f"Command failed ({result.returncode}): {shlex.join(args)}\n{text.strip()}")
    return text.rstrip() if capture else ""


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pinned_commit(repo=REPO_ROOT):
    """llama.cpp commit from manifests/models.json; this helper never edits that manifest."""
    spec = json.loads((Path(repo) / "manifests/models.json").read_text())
    commit = spec.get("llama_cpp_commit", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
        raise BuildError(f"manifests/models.json has no valid llama_cpp_commit: {commit!r}")
    return commit


def patch_files(repo=REPO_ROOT):
    return sorted((Path(repo) / "patches/llama.cpp").glob("*.patch"))


# One shared implementation of "which paths does the approved patch touch", used by the build gate and
# by the runtime identity check. It accepts patch file paths or patch records.
patched_paths = ri.patched_paths


def tool_version(args):
    try:
        return command(args, capture=True, check=False, quiet=True).splitlines()[0]
    except (OSError, IndexError):
        return "unavailable"


def metal_compiler(run=command):
    """The offline Metal shader compiler, or '' when only the Command Line Tools are installed."""
    try:
        text = run(["xcrun", "-sdk", "macosx", "metal", "--version"], capture=True, check=False, quiet=True)
    except OSError:
        return ""
    return "" if "error" in text.lower() or not text else text.splitlines()[0]


def cmake_version(run=command):
    text = run(["cmake", "--version"], capture=True, quiet=True)
    found = re.search(r"(\d+)\.(\d+)", text)
    if not found:
        raise BuildError(f"Could not read the CMake version from: {text!r}")
    return int(found.group(1)), int(found.group(2))


def refuse_foreign_platform(platform_id):
    """The Pi and Windows runtimes keep their existing owners and checkouts."""
    if platform_id == pr.PI:
        raise BuildError("The Pi runtime is built by scripts/setup_pi.sh on the Pi itself, in "
                         "third_party/llama.cpp. This helper will not touch that checkout.")
    if platform_id == pr.PC:
        raise BuildError("Windows builds use the documented Visual Studio/CMake steps in "
                         "docs/PLATFORM_RUNTIME.md; this helper targets macOS and Linux hosts.")


def preflight(platform_id, backend, *, detected=None, run=command):
    """Refuse builds that cannot work, with the reason and the usable alternative."""
    refuse_foreign_platform(platform_id)
    detected = detected or pr.detect_platform()
    if platform_id != detected:
        raise BuildError(f"Cannot build a {platform_id} executable on a {detected} host: a host runtime is "
                         f"rebuilt for its own OS and architecture (IF-08). Model files are portable, "
                         f"executables are not.")
    for tool in ("git", "cmake"):
        if shutil.which(tool) is None:
            raise BuildError(f"{tool} is not installed; see docs/PLATFORM_RUNTIME.md prerequisites.")
    version = cmake_version(run=run)
    if version < MIN_CMAKE:
        raise BuildError(f"CMake {version[0]}.{version[1]} is older than the required "
                         f"{MIN_CMAKE[0]}.{MIN_CMAKE[1]}.")
    if backend == pr.METAL and not metal_compiler(run=run):
        # GGML_METAL_EMBED_LIBRARY embeds the shader source and the Metal framework compiles it at
        # runtime, so the offline compiler (full Xcode only) is not required. Say so instead of
        # failing or pretending the build used it.
        print("note: the offline Metal shader compiler (xcrun metal, full Xcode) is not installed; "
              "building with GGML_METAL_EMBED_LIBRARY=ON, which compiles the embedded shaders at "
              "runtime.", flush=True)
    if backend == pr.CUDA and shutil.which("nvcc") is None:
        raise BuildError("--backend cuda needs the CUDA toolkit (nvcc) on PATH. A CPU build needs no CUDA.")


def ensure_checkout(directory, commit, patches, *, run=command):
    """Clone/verify a dedicated checkout at the pinned commit; never reset existing work.

    An already-applied patch leaves exactly the patch's own files modified. Anything else is treated as
    someone's work in progress and stops the build.
    """
    directory = Path(directory)
    if directory.exists():
        if not (directory / ".git").is_dir():
            raise BuildError(f"Build directory exists without Git: {directory}. Use --checkout with a new path.")
        remote = run(["git", "-C", directory, "remote", "get-url", "origin"], capture=True, quiet=True)
        if remote.removesuffix(".git") != LLAMA_URL.removesuffix(".git"):
            raise BuildError(f"Unexpected llama.cpp remote in {directory}: {remote}")
        head = run(["git", "-C", directory, "rev-parse", "HEAD"], capture=True, quiet=True)
        if head != commit:
            raise BuildError(f"{directory} is at {head}, not the pinned {commit}. This helper does not check "
                             "out over existing work: use --checkout with a new path, or update that checkout "
                             "yourself.")
        allowed = patched_paths(patches)
        status = run(["git", "-C", directory, "status", "--porcelain"], capture=True, quiet=True)
        # Shared porcelain parser: a fixed slice loses a path character when the leading state column
        # is a space, which turned the approved patch's own files into apparent foreign work.
        foreign = [f"{state} {path}" for state, path in ri.status_entries(status)
                   if "?" not in state and "!" not in state and path not in allowed]
        if foreign:
            raise BuildError(f"{directory} has changes that are not from patches/llama.cpp:\n  "
                             + "\n  ".join(foreign) + "\nUse --checkout with a new path.")
        # Contents too: an edit inside a patched file keeps the path allowed and still changes the build.
        # Read only - the expectation is reconstructed in a throwaway directory.
        content = ri.patched_source_problems(directory, patches)
        if content:
            raise BuildError(f"{directory} is not HEAD plus exactly the approved patch set:\n  "
                             + "\n  ".join(content) + "\nUse --checkout with a new path.")
        return False
    directory.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "init", str(directory)])
    run(["git", "-C", directory, "remote", "add", "origin", LLAMA_URL])
    run(["git", "-C", directory, "fetch", "--depth", "1", "origin", commit])
    run(["git", "-C", directory, "checkout", "--detach", commit])
    if run(["git", "-C", directory, "rev-parse", "HEAD"], capture=True, quiet=True) != commit:
        raise BuildError("The fetched llama.cpp revision does not match manifests/models.json")
    return True


def apply_patches(directory, patches, *, run=command):
    """Apply each approved patch once; report which were already present."""
    applied = []
    for patch in patches:
        already = subprocess.run(["git", "-C", str(directory), "apply", "--reverse", "--check", str(patch)],
                                 capture_output=True).returncode == 0
        if not already:
            run(["git", "-C", directory, "apply", str(patch)])
        applied.append({"patch": Path(patch).name, "sha256": sha256(patch),
                        "state": "already_applied" if already else "applied"})
    return applied


def plan(args, commit, patches):
    """Everything the build would do, as data: used by --dry-run and recorded as build evidence."""
    checkout = args.checkout or REPO_ROOT / "third_party" / pr.BUILD_LAYOUT[(args.platform, args.backend)][0]
    build_dir = checkout / pr.BUILD_LAYOUT[(args.platform, args.backend)][1]
    flags = BASE_FLAGS + BACKEND_FLAGS[(args.platform, args.backend)]
    return {
        "platform": args.platform, "backend": args.backend,
        "acceleration_claim": pr.acceleration_claim(args.platform, args.backend),
        "evidence_scope": "host_diagnostic_not_pi_evidence",
        "llama_cpp_commit": commit, "llama_cpp_url": LLAMA_URL,
        "checkout": str(checkout), "build_dir": str(build_dir),
        "patches": [{"patch": p.name, "sha256": sha256(p)} for p in patches],
        "cmake_configure": [str(x) for x in ["cmake", "-S", checkout, "-B", build_dir, *flags]],
        "cmake_build": [str(x) for x in ["cmake", "--build", build_dir, "--config", "Release",
                                         "-j", args.jobs, "--target", *args.targets]],
        "targets": list(args.targets),
        "expected_executables": [str(build_dir / "bin" / t) for t in args.targets],
        "evidence_dir": str(args.evidence_dir),
    }


def executable_identity(path):
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "present": False}
    try:
        version = command([path, "--version"], capture=True, check=False, quiet=True)
    except OSError as exc:  # not executable, or built for another architecture
        version = f"unavailable: {exc}"
    return {"path": str(path), "present": True, "bytes": path.stat().st_size, "sha256": sha256(path),
            "version": version}


def write_evidence(args, record, build_dir):
    """Text-only build evidence: commit, patches, flags, toolchain and executable identity."""
    out = Path(args.evidence_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "llama_cpp_commit.txt").write_text(record["llama_cpp_commit"] + "\n")
    (out / "llama_cpp_local_changes.txt").write_text(record.get("local_changes", "") + "\n")
    (out / "llama_cpp_patches_sha256.txt").write_text(
        "".join(f"{p['sha256']}  patches/llama.cpp/{p['patch']}\n" for p in record["patches"]))
    cache = Path(build_dir) / "CMakeCache.txt"
    if cache.is_file():
        shutil.copy2(cache, out / "CMakeCache.txt")
    (out / "toolchain_versions.txt").write_text("\n".join(
        f"{name}: {value}" for name, value in record["toolchain"].items()) + "\n")
    (out / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    return out


def run_build(args):
    commit = args.commit or pinned_commit()
    patches = [] if args.no_patches else patch_files()
    record = plan(args, commit, patches)
    if args.dry_run:
        print(json.dumps(record, indent=2))
        return 0
    preflight(args.platform, args.backend)
    checkout, build_dir = Path(record["checkout"]), Path(record["build_dir"])
    record["fresh_checkout"] = ensure_checkout(checkout, commit, patches)
    record["patches"] = apply_patches(checkout, patches) if patches else []
    record["started_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    command(record["cmake_configure"])
    command(record["cmake_build"])
    record["ended_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    record["local_changes"] = command(["git", "-C", checkout, "status", "--porcelain"], capture=True, quiet=True)
    record["toolchain"] = {
        "cmake": tool_version(["cmake", "--version"]),
        "compiler": tool_version(["cc", "--version"]),
        "python": platform.python_version(),
        "host": f"{platform.system()} {platform.release()} {platform.machine()}",
        "metal_shader_compiler": (metal_compiler() or "not installed (embedded shaders compiled at runtime)")
        if args.platform == pr.MAC else "not applicable",
    }
    record["executables"] = [executable_identity(build_dir / "bin" / target) for target in args.targets]
    server = build_dir / "bin" / "llama-server"
    record["backend_devices"] = command([server, "--list-devices"], capture=True, check=False, quiet=True) \
        if server.is_file() else ""
    evidence = write_evidence(args, record, build_dir)
    missing = [item["path"] for item in record["executables"] if not item["present"]]
    if missing:
        raise BuildError("Build finished but these executables are missing:\n  " + "\n  ".join(missing))
    print(f"\nBuild OK: {args.platform}/{args.backend} llama.cpp {commit}")
    print(f"llama-server: {server}")
    print(f"evidence:     {evidence}")
    print("Host build: development and labelled host diagnostics only, never Pi timing/power evidence.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--platform", choices=list(pr.PLATFORMS),
                        help="default: detected host (vcgencmd -> pi, which this helper refuses)")
    parser.add_argument("--backend", choices=[pr.CPU, pr.METAL, pr.CUDA], default=pr.CPU)
    parser.add_argument("--commit", help="override the manifests/models.json llama.cpp commit (not for baseline work)")
    parser.add_argument("--checkout", type=Path, help="dedicated llama.cpp checkout (default: per platform/backend)")
    parser.add_argument("--evidence-dir", type=Path, help="default: third_party/build_evidence/<platform>-<backend>")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    parser.add_argument("--targets", nargs="+", default=list(TARGETS))
    parser.add_argument("--no-patches", action="store_true",
                        help="DIAGNOSTIC: build without the approved timing patch (no stage timings)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan; no network, build or writes")
    args = parser.parse_args(argv)
    try:
        if not args.platform:
            args.platform = pr.detect_platform()
        refuse_foreign_platform(args.platform)
        pr.validate_backend(args.platform, args.backend)
        if (args.platform, args.backend) not in BACKEND_FLAGS:
            raise BuildError(f"No build recipe for {args.platform}/{args.backend} in this helper; "
                             "see docs/PLATFORM_RUNTIME.md.")
        args.evidence_dir = (args.evidence_dir or
                             REPO_ROOT / "third_party/build_evidence" / f"{args.platform}-{args.backend}")
        for name in ("checkout", "evidence_dir"):
            value = getattr(args, name)
            if value is not None:
                setattr(args, name, Path(value).expanduser())
        return run_build(args)
    except (BuildError, pr.PlatformError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
