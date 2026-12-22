"""Which llama-server build, model directory and evidence scope this machine may use (IF-08).

The Pi is the only platform that produces official timing/power evidence (spec section 2.1); every other
host is a diagnostic. Four platforms are distinguished instead of assuming "not a Pi" means a Windows
.exe with CUDA:

    pi      Raspberry Pi 5, vcgencmd present, CPU backend, telemetry + fault stop, ~/models
    pc      Windows conversion/dev host, existing build-win Release .exe, D:\\EdgeLog_models\\gguf
    mac     macOS (Apple silicon or Intel); llama.cpp CPU backend, or its Metal backend when built
    linux   Linux desktop/server, CPU backend by default; CUDA only when explicitly asked for

Pi and Windows defaults (binary path, model directory, threads, port, run prefix, telemetry and
evidence scope) are exactly the values run.py used before this module existed. Mac/Linux are new
host-diagnostic profiles. Nothing here claims an accelerator that was not built and selected: the
backend is part of the resolved profile and is recorded in the run manifest.
"""
import os
import platform
import shutil
import subprocess
from pathlib import Path

PI, PC, MAC, LINUX = "pi", "pc", "mac", "linux"
PLATFORMS = (PI, PC, MAC, LINUX)
CPU, METAL, CUDA = "cpu", "metal", "cuda"
# The inherited Windows build-win binary: this tool does not know how it was configured, so it is not
# labelled "cpu" and its launch command is left exactly as it was.
INHERITED = "inherited"
SELECTABLE_BACKENDS = (CPU, METAL, CUDA)

# Layers to offload to an accelerator. 0 makes a CPU run a CPU run even if the selected binary happens to
# contain a Metal or CUDA backend; None means "add no flag" and preserves an inherited launch command.
GPU_LAYERS = {CPU: 0, METAL: 999, CUDA: 999, INHERITED: None}
# --n-gpu-layers only covers the language layers. The vision projector has its own switch
# (--mmproj-offload / --no-mmproj-offload in the pinned llama-server), so a CPU run must disable that too.
OFFLOAD_FLAGS = {
    CPU: ["--n-gpu-layers", "0", "--no-mmproj-offload"],
    METAL: ["--n-gpu-layers", "999", "--mmproj-offload"],
    CUDA: ["--n-gpu-layers", "999", "--mmproj-offload"],
    INHERITED: [],
}

# Per-backend build checkouts. The Pi and Windows entries are the historical paths other developers
# already use; Mac/Linux get their own checkout per backend so no build ever resets someone else's.
BUILD_LAYOUT = {
    (PI, CPU): ("llama.cpp", "build", "bin/llama-server"),
    (PC, INHERITED): ("llama.cpp", "build-win", "bin/Release/llama-server.exe"),
    (PC, CPU): ("llama.cpp", "build-win", "bin/Release/llama-server.exe"),
    (PC, CUDA): ("llama.cpp", "build-win-cuda", "bin/Release/llama-server.exe"),
    (MAC, CPU): ("llama.cpp-mac-cpu", "build", "bin/llama-server"),
    (MAC, METAL): ("llama.cpp-mac-metal", "build", "bin/llama-server"),
    (LINUX, CPU): ("llama.cpp-linux-cpu", "build", "bin/llama-server"),
    (LINUX, CUDA): ("llama.cpp-linux-cuda", "build", "bin/llama-server"),
}

PROFILES = {
    PI: {"family": "pi", "default_backend": CPU, "backends": (CPU,),
         "model_dir": lambda: Path.home() / "models", "threads": lambda probe: 4, "port": 8080,
         "run_prefix": "s0", "telemetry": True, "evidence_scope": "pi_device_evidence"},
    PC: {"family": "host", "default_backend": INHERITED, "backends": (INHERITED, CPU, CUDA),
         "model_dir": lambda: Path(r"D:\EdgeLog_models\gguf"), "threads": lambda probe: 16, "port": 8081,
         "run_prefix": "pc_s0", "telemetry": False, "evidence_scope": "host_diagnostic_not_pi_evidence"},
    MAC: {"family": "host", "default_backend": CPU, "backends": (CPU, METAL),
          "model_dir": lambda: Path.home() / "EdgeLog_models" / "gguf", "threads": lambda probe: probe(),
          "port": 8081, "run_prefix": "host_s0", "telemetry": False,
          "evidence_scope": "host_diagnostic_not_pi_evidence"},
    LINUX: {"family": "host", "default_backend": CPU, "backends": (CPU, CUDA),
            "model_dir": lambda: Path.home() / "EdgeLog_models" / "gguf", "threads": lambda probe: probe(),
            "port": 8081, "run_prefix": "host_s0", "telemetry": False,
            "evidence_scope": "host_diagnostic_not_pi_evidence"},
}

# Why a backend cannot be used on a platform; shown verbatim to the user.
BACKEND_REFUSALS = {
    (MAC, CUDA): "macOS has no CUDA: llama.cpp uses its CPU or Metal backend there (and never PyTorch MPS). "
                 "Use --backend cpu, or --backend metal with a Metal build.",
    (LINUX, METAL): "Metal is macOS only. Use --backend cpu, or --backend cuda with a CUDA build.",
    (PC, METAL): "Metal is macOS only. Use --backend cpu, or --backend cuda with a CUDA build.",
    (PI, METAL): "The Pi baseline runtime is the CPU backend (spec section 4.2).",
    (PI, CUDA): "The Pi baseline runtime is the CPU backend (spec section 4.2).",
}


class PlatformError(RuntimeError):
    """Unsupported or contradictory platform/backend/path selection."""


def detect_platform(system=None, machine=None, vcgencmd=None):
    """Platform id from the host, or PlatformError telling the caller to pass --platform.

    vcgencmd (Pi firmware tool) decides the Pi, exactly as run.py did before. The remaining systems
    are taken from platform.system(); an unknown system is an error rather than a silent assumption
    that a Windows executable and D:\\ exist.
    """
    has_vcgencmd = vcgencmd if vcgencmd is not None else shutil.which("vcgencmd") is not None
    if has_vcgencmd:
        return PI
    system = (system if system is not None else platform.system()).lower()
    known = {"darwin": MAC, "windows": PC, "linux": LINUX}
    if system in known:
        return known[system]
    raise PlatformError(f"Unsupported platform {system!r} (machine {machine or platform.machine()!r}). "
                        f"Pass --platform with one of: {', '.join(PLATFORMS)}.")


def host_thread_default(run=None):
    """Sensible host thread count: macOS performance cores if visible, otherwise the CPU count.

    Host thread counts are a diagnostic convenience. Only the Pi's 4 threads are baseline evidence.
    """
    if platform.system() == "Darwin":
        runner = run or (lambda args: subprocess.run(args, capture_output=True, text=True, check=True).stdout)
        try:
            cores = int(runner(["sysctl", "-n", "hw.perflevel0.logicalcpu"]).strip())
            if cores > 0:
                return cores
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return os.cpu_count() or 4


class RuntimeProfile:
    """Resolved platform, backend, executable, model paths and evidence scope for one run."""

    def __init__(self, platform_id, backend, server_bin, model_dir, decoder, mmproj, threads, port,
                 run_prefix, telemetry, evidence_scope, family, build_dir, overrides, detected):
        self.platform = platform_id
        self.backend = backend
        self.gpu_layers = GPU_LAYERS[backend]
        self.offload = offload_flags(backend)
        self.server_bin = Path(server_bin)
        self.model_dir = Path(model_dir)
        self.decoder = Path(decoder)
        self.mmproj = Path(mmproj)
        self.threads = threads
        self.port = port
        self.run_prefix = run_prefix
        self.telemetry = telemetry
        self.evidence_scope = evidence_scope
        self.family = family
        self.build_dir = Path(build_dir) if build_dir else None
        self.overrides = overrides
        self.detected = detected

    @property
    def is_pi(self):
        return self.platform == PI

    def model_files(self):
        return [self.decoder, self.mmproj]

    def missing_inputs(self):
        """Executable/model files that do not exist yet, in launch order."""
        return [p for p in (self.server_bin, self.decoder, self.mmproj) if not p.exists()]

    def missing_hint(self, missing=None):
        """Actionable next step for missing inputs; '' when nothing recognizable is missing."""
        missing = {str(p) for p in (missing if missing is not None else self.missing_inputs())}
        lines = []
        if str(self.server_bin) in missing:
            lines.append(f"llama-server for {self.platform}/{self.backend} is not built at {self.server_bin}.")
            if self.platform in (MAC, LINUX):
                lines.append(f"  build it:  python3 scripts/build_llama.py --backend {self.backend}")
            elif self.platform == PI:
                lines.append("  build it:  bash scripts/setup_pi.sh   (on the Pi)")
            else:
                lines.append("  build it:  see docs/PLATFORM_RUNTIME.md (Windows build)")
            lines.append("  or point at an existing build:  --server-bin /path/to/llama-server")
        if {str(self.decoder), str(self.mmproj)} & missing:
            lines.append(f"Baseline model files are not in {self.model_dir}.")
            lines.append('  verify copied originals:  bash scripts/prepare_models.sh '
                         f'--model-root "{self.model_dir.parent}" --verify-only')
            lines.append('  publish a verified candidate:  python3 scripts/import_models.py '
                         f'--model-root "{self.model_dir.parent}" --candidate <file>')
            lines.append("  or point at another folder:  --model-dir /path/to/gguf")
        return ("\n\n" + "\n".join(lines)) if lines else ""

    def describe(self):
        """Manifest record: what was selected, what was overridden and what the run may claim."""
        return {"platform": self.platform, "platform_family": self.family, "backend": self.backend,
                "gpu_layers": self.gpu_layers, "offload_flags": self.offload,
                "server_bin": str(self.server_bin), "model_dir": str(self.model_dir),
                "threads": self.threads, "port": self.port, "telemetry": self.telemetry,
                "evidence_scope": self.evidence_scope,
                "build_checkout": str(self.build_dir) if self.build_dir else None,
                "overrides": dict(sorted(self.overrides.items())),
                "detected": dict(sorted(self.detected.items())),
                "acceleration_claim": acceleration_claim(self.platform, self.backend)}

    def __repr__(self):
        return f"RuntimeProfile({self.platform}/{self.backend}, {self.server_bin}, {self.model_dir})"


def acceleration_claim(platform_id, backend):
    """Plain statement of what the selected backend actually is; no unsupported acceleration claim."""
    if backend == CPU:
        return ("llama.cpp CPU backend with --n-gpu-layers 0 --no-mmproj-offload (language and vision); "
                "no GPU/NPU acceleration claimed")
    if backend == METAL:
        return "llama.cpp Metal backend (macOS GPU); host diagnostic only, not Pi evidence"
    if backend == CUDA:
        return "llama.cpp CUDA backend; host diagnostic only, not Pi evidence"
    return ("inherited Windows build-win executable; its backend is whatever that build was configured "
            "with and is not asserted here - see its build evidence")


def offload_flags(backend):
    """Explicit language-layer and vision-projector offload for the launch command.

    Empty for the inherited Windows build, whose launch command must stay exactly as it was.
    """
    return list(OFFLOAD_FLAGS[backend])


def validate_backend(platform_id, backend):
    profile = PROFILES[platform_id]
    if backend not in GPU_LAYERS:
        raise PlatformError(f"Unknown backend {backend!r}; choose from: {', '.join(SELECTABLE_BACKENDS)}.")
    if backend not in profile["backends"]:
        reason = BACKEND_REFUSALS.get((platform_id, backend),
                                      f"backend {backend} is not supported on {platform_id}")
        raise PlatformError(f"--backend {backend} cannot be used on platform {platform_id}: {reason}")


def default_server_bin(repo, platform_id, backend):
    checkout, build, relative = BUILD_LAYOUT[(platform_id, backend)]
    build_dir = Path(repo) / "third_party" / checkout / build
    return build_dir / relative, build_dir


def resolve(repo, platform_override=None, backend=None, server_bin=None, model_dir=None, threads=None,
            port=None, decoder="qwen3.5-2b-bf16.gguf", mmproj="mmproj-qwen3.5-2b-f16.gguf",
            system=None, machine=None, vcgencmd=None, thread_probe=None):
    """Resolve the runtime profile, or raise PlatformError with a usable message.

    Overrides win over defaults; contradictions are refused instead of being quietly accepted.
    Forcing --platform pi on a machine without vcgencmd is refused: that run could not produce the
    telemetry/power evidence the pi scope promises.
    """
    detected_system = (system if system is not None else platform.system())
    detected_machine = (machine if machine is not None else platform.machine())
    has_vcgencmd = vcgencmd if vcgencmd is not None else shutil.which("vcgencmd") is not None
    if platform_override:
        platform_id = str(platform_override).lower()
        if platform_id not in PROFILES:
            raise PlatformError(f"Unknown --platform {platform_override!r}; choose from: {', '.join(PLATFORMS)}.")
        if platform_id == PI and not has_vcgencmd:
            raise PlatformError("--platform pi needs the Pi firmware tool vcgencmd, which this machine does not "
                                "have. A host cannot produce Pi telemetry, timing or power evidence; run the Pi "
                                "profile on the Pi and keep host runs labelled host_diagnostic.")
    else:
        platform_id = detect_platform(system=detected_system, machine=detected_machine, vcgencmd=has_vcgencmd)

    profile = PROFILES[platform_id]
    backend = (str(backend).lower() if backend else profile["default_backend"])
    validate_backend(platform_id, backend)

    bin_default, build_dir = default_server_bin(repo, platform_id, backend)
    if server_bin:
        resolved_bin, build_dir = Path(server_bin).expanduser(), None
        if resolved_bin.is_dir():
            raise PlatformError(f"--server-bin must be the llama-server executable, not a directory: {resolved_bin}")
    else:
        resolved_bin = bin_default

    resolved_model_dir = Path(model_dir).expanduser() if model_dir else profile["model_dir"]()
    if resolved_model_dir.is_file():
        raise PlatformError(f"--model-dir must be the folder holding the two GGUF files, not a file: "
                            f"{resolved_model_dir}")
    probe = thread_probe or host_thread_default
    resolved_threads = int(threads) if threads else profile["threads"](probe)
    if resolved_threads < 1:
        raise PlatformError(f"--threads must be at least 1, got {threads!r}")
    resolved_port = int(port) if port else profile["port"]
    if not 1 <= resolved_port <= 65535:
        raise PlatformError(f"--port must be between 1 and 65535, got {port!r}")

    overrides = {name: str(value) for name, value in
                 (("platform", platform_override), ("backend", backend if backend != profile["default_backend"] else None),
                  ("server_bin", server_bin), ("model_dir", model_dir), ("threads", threads), ("port", port))
                 if value}
    return RuntimeProfile(platform_id=platform_id, backend=backend, server_bin=resolved_bin,
                          model_dir=resolved_model_dir, decoder=resolved_model_dir / decoder,
                          mmproj=resolved_model_dir / mmproj, threads=resolved_threads, port=resolved_port,
                          run_prefix=profile["run_prefix"],
                          telemetry=bool(profile["telemetry"]) and has_vcgencmd,
                          evidence_scope=profile["evidence_scope"], family=profile["family"],
                          build_dir=build_dir, overrides=overrides,
                          detected={"system": detected_system, "machine": detected_machine,
                                    "vcgencmd": bool(has_vcgencmd)})


def camera_problems(platform_id, device, exists=None, tools=None):
    """Why live capture cannot work here, before anything is loaded (empty list = it can be attempted).

    `CameraSource` captures with ffmpeg's V4L2 input and `v4l2-ctl`, which exist on Linux and the Pi only.
    macOS and Windows have no V4L2: pretending otherwise ends in an ffmpeg failure that yields zero frames,
    so refuse instead. No Mac capture adapter is claimed here.
    """
    exists = exists or (lambda path: Path(path).exists())
    which = tools or shutil.which
    problems = []
    if platform_id in (MAC, PC):
        problems.append(f"live camera capture is not supported on {platform_id}: the camera source uses "
                        "ffmpeg's Linux V4L2 input (/dev/videoN), which does not exist here. Record on the "
                        "Pi (or a Linux host) and replay the stream manifest with --stream.")
        return problems
    if not exists(device):
        problems.append(f"camera device {device} does not exist. Plug the camera in and pass the actual "
                        "device with --device /dev/videoN (v4l2-ctl --list-devices shows them).")
    for tool in ("ffmpeg", "v4l2-ctl"):
        if which(tool) is None:
            problems.append(f"{tool} is not installed; live capture needs it (scripts/setup_pi.sh installs "
                            "ffmpeg and v4l-utils).")
    return problems


def capture_failed(frames_emitted):
    """A live session that produced no frame is a failed capture, never a completed run."""
    return not frames_emitted


def add_platform_arguments(parser, include_threads=False):
    """--platform/--backend/--server-bin/--model-dir plumbing shared by run.py subcommands."""
    parser.add_argument("--platform", choices=list(PLATFORMS),
                        help="override platform detection (default: vcgencmd -> pi, else this OS)")
    parser.add_argument("--backend", choices=[CPU, METAL, CUDA],
                        help="llama.cpp backend build to use (default: cpu; metal is macOS only, cuda is not "
                             "available on macOS or the Pi)")
    parser.add_argument("--server-bin", type=Path, help="path to llama-server (overrides the platform default)")
    parser.add_argument("--model-dir", type=Path, help="folder with the two GGUF files")
    if include_threads:
        parser.add_argument("--threads", type=int)
    return parser
