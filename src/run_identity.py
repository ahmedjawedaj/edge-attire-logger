"""T2: pin what actually ran — tip preflight + machine-readable run manifest.

Tip (scored) requires Q8 mmproj + INT8@320 detector. F16 / FP detector need an
explicit diagnostic override and a different run_label.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TipPreflightError(RuntimeError):
    """Declared tip artifacts missing without diagnostic override."""


def sha256_file(path: Path | str) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo), *args],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


@dataclass
class ResolvedArtifacts:
    run_label: str
    decoder: Path
    mmproj: Path
    detector: Path
    mmproj_kind: str  # q8 | f16 | override
    detector_kind: str  # int8_320 | fp_320 | override
    diagnostic: bool = False
    notes: list[str] = field(default_factory=list)


def resolve_tip_artifacts(
    *,
    repo: Path,
    models_dir: Path,
    detectors_dir: Path | None = None,
    decoder: Path | None = None,
    mmproj_override: Path | None = None,
    use_f16_mmproj: bool = False,
    allow_diagnostic_fallback: bool = False,
    allow_fp_detector: bool = False,
    detector_override: Path | None = None,
) -> ResolvedArtifacts:
    """Resolve decoder/mmproj/detector for a tip or diagnostic run.

    Tip path (default): Q8 mmproj + yolov8n_int8_320.onnx — missing → TipPreflightError.
    Diagnostic: ALLOW_DIAGNOSTIC_FALLBACK=1 with USE_F16_MMPROJ=1 and/or ALLOW_FP_DETECTOR=1.
    """
    detectors_dir = detectors_dir or (repo / "models" / "detectors")
    notes: list[str] = []
    diagnostic = False

    dec = Path(decoder) if decoder else (models_dir / "qwen3.5-2b-q4_k_m.gguf")
    if not dec.is_file():
        raise TipPreflightError(f"decoder missing: {dec}")

    mmp_q8 = models_dir / "mmproj-qwen3.5-2b-q8_0.gguf"
    mmp_f16 = models_dir / "mmproj-qwen3.5-2b-f16.gguf"
    det_int8 = detectors_dir / "yolov8n_int8_320.onnx"
    det_fp = detectors_dir / "yolov8n_320.onnx"

    # --- mmproj ---
    if mmproj_override is not None:
        mmproj = Path(mmproj_override)
        if not mmproj.is_file():
            raise TipPreflightError(f"MMPROJ override missing: {mmproj}")
        mmproj_kind = "override"
        diagnostic = True
        notes.append("mmproj from MMPROJ override")
    elif use_f16_mmproj:
        if not allow_diagnostic_fallback:
            raise TipPreflightError(
                "USE_F16_MMPROJ=1 requires ALLOW_DIAGNOSTIC_FALLBACK=1 "
                "(tip scored runs must use Q8; F16 is diagnostic-only)"
            )
        if not mmp_f16.is_file():
            raise TipPreflightError(f"F16 mmproj missing: {mmp_f16}")
        mmproj = mmp_f16
        mmproj_kind = "f16"
        diagnostic = True
        notes.append("diagnostic F16 mmproj")
    else:
        if mmp_q8.is_file():
            mmproj = mmp_q8
            mmproj_kind = "q8"
        elif allow_diagnostic_fallback and mmp_f16.is_file():
            mmproj = mmp_f16
            mmproj_kind = "f16"
            diagnostic = True
            notes.append("Q8 missing; diagnostic fallback to F16")
        else:
            raise TipPreflightError(
                f"tip requires Q8 mmproj at {mmp_q8} "
                "(set ALLOW_DIAGNOSTIC_FALLBACK=1 and USE_F16_MMPROJ=1 for F16 diagnostic)"
            )

    # --- detector ---
    if detector_override is not None:
        detector = Path(detector_override)
        if not detector.is_file():
            raise TipPreflightError(f"detector override missing: {detector}")
        detector_kind = "override"
        diagnostic = True
        notes.append("detector from override")
    elif det_int8.is_file():
        detector = det_int8
        detector_kind = "int8_320"
    elif allow_fp_detector and det_fp.is_file():
        detector = det_fp
        detector_kind = "fp_320"
        diagnostic = True
        notes.append("INT8 missing; diagnostic FP@320 detector")
        if not allow_diagnostic_fallback:
            raise TipPreflightError(
                "ALLOW_FP_DETECTOR=1 also requires ALLOW_DIAGNOSTIC_FALLBACK=1"
            )
    elif det_fp.is_file() and not allow_fp_detector:
        raise TipPreflightError(
            f"tip requires INT8 detector at {det_int8} "
            "(FP yolov8n_320.onnx present but ALLOW_FP_DETECTOR=1 + "
            "ALLOW_DIAGNOSTIC_FALLBACK=1 required for diagnostic)"
        )
    else:
        raise TipPreflightError(
            f"tip requires INT8 detector at {det_int8} (no silent FP/640 fallback)"
        )

    if diagnostic:
        run_label = f"diagnostic_{mmproj_kind}_{detector_kind}"
    else:
        # T7: Task8 LoRA Q4 is an allowed tip decoder when explicitly selected / defaulted.
        name = dec.name.lower()
        if "task8" in name or "lora" in name:
            run_label = f"tip_task8_lora_q4_{mmproj_kind}_{detector_kind}"
            notes.append("tip decoder = Task8 LoRA Q4 GGUF (parent Q4 kept as rollback)")
        else:
            run_label = f"tip_q4_{mmproj_kind}_{detector_kind}"

    return ResolvedArtifacts(
        run_label=run_label,
        decoder=dec.resolve(),
        mmproj=mmproj.resolve(),
        detector=detector.resolve(),
        mmproj_kind=mmproj_kind,
        detector_kind=detector_kind,
        diagnostic=diagnostic,
        notes=notes,
    )


def build_run_manifest(
    *,
    repo: Path,
    run_id: str,
    out_dir: Path,
    artifacts: ResolvedArtifacts,
    llama_bin: Path | None = None,
    model_threads: int = 4,
    n_ctx: int = 8192,
    affinity_gate: str = "0,1",
    affinity_vlm: str | None = None,
    max_fps: float = 3.0,
    preview_fps: float = 20.0,
    vlm_max_edge: int = 600,
    mock: bool = False,
    camera_device: str | None = "/dev/video0",
    cache_prompt: bool = False,
    sampling: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Machine-readable identity of one scored/diagnostic run."""
    repo = repo.resolve()
    git_sha = _git(repo, "rev-parse", "HEAD")
    git_dirty = bool(_git(repo, "status", "--porcelain"))
    llama_bin = Path(llama_bin) if llama_bin else None
    llama_version = None
    if llama_bin and llama_bin.is_file():
        try:
            llama_version = subprocess.check_output(
                [str(llama_bin), "--version"],
                stderr=subprocess.STDOUT,
                text=True,
                timeout=10,
            ).strip().splitlines()[-1][:200]
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            llama_version = None

    sampling = sampling or {
        "temp": 0.6,
        "top_k": 20,
        "top_p": 0.95,
        "min_p": 0.0,
        "reasoning_format": "none",
        "thinking": False,
    }

    manifest: dict[str, Any] = {
        "schema": "edgelog_run_manifest_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": run_id,
        "run_label": artifacts.run_label,
        "diagnostic": artifacts.diagnostic,
        "notes": list(artifacts.notes),
        "out_dir": str(out_dir.resolve()),
        "git": {
            "sha": git_sha,
            "dirty": git_dirty,
            "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        },
        "host": {
            "hostname": platform.node(),
            "machine": platform.machine(),
            "system": platform.system(),
            "python": platform.python_version(),
            "pi_model": _read_text(Path("/proc/device-tree/model")),
        },
        "artifacts": {
            "decoder": {
                "path": str(artifacts.decoder),
                "sha256": sha256_file(artifacts.decoder),
                "bytes": artifacts.decoder.stat().st_size if artifacts.decoder.is_file() else None,
            },
            "mmproj": {
                "path": str(artifacts.mmproj),
                "kind": artifacts.mmproj_kind,
                "sha256": sha256_file(artifacts.mmproj),
                "bytes": artifacts.mmproj.stat().st_size if artifacts.mmproj.is_file() else None,
            },
            "detector": {
                "path": str(artifacts.detector),
                "kind": artifacts.detector_kind,
                "sha256": sha256_file(artifacts.detector),
                "bytes": artifacts.detector.stat().st_size if artifacts.detector.is_file() else None,
            },
        },
        "llama": {
            "bin": str(llama_bin) if llama_bin else None,
            "version_line": llama_version,
            "threads": model_threads,
            "n_ctx": n_ctx,
            "n_gpu_layers": 0,
            "cache_prompt": cache_prompt,
            "cache_ram": 0 if not cache_prompt else None,
            "host": "127.0.0.1",
            "port": 8080,
        },
        "sampling": sampling,
        "gate": {
            "affinity": affinity_gate,
            "vlm_affinity_note": affinity_vlm or "not_pinned_overlap_risk",
            "max_fps": max_fps,
            "preview_fps": preview_fps,
            "vlm_max_edge": vlm_max_edge,
            "queue_drop_policy": "keep_best_per_track",
            "mock": mock,
            "camera_device": None if mock else camera_device,
        },
        "env": {
            "ALLOW_DIAGNOSTIC_FALLBACK": os.environ.get("ALLOW_DIAGNOSTIC_FALLBACK", "0"),
            "USE_F16_MMPROJ": os.environ.get("USE_F16_MMPROJ", "0"),
            "ALLOW_FP_DETECTOR": os.environ.get("ALLOW_FP_DETECTOR", "0"),
            "CUMULATIVE_LIVE": os.environ.get("CUMULATIVE_LIVE", "0"),
        },
    }
    if extra:
        manifest["extra"] = extra
    return manifest


def write_run_manifest(path: Path, manifest: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip("\x00").strip() or None
    except OSError:
        return None


def main(argv: list[str] | None = None) -> int:
    """CLI used by start_frame_pass_stack.sh — prints KEY=value lines for the shell."""
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="T2 tip preflight + write run_manifest.json")
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    ap.add_argument("--models-dir", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--llama-bin", type=Path, default=None)
    ap.add_argument("--decoder", type=Path, default=None)
    ap.add_argument("--mmproj", type=Path, default=None)
    ap.add_argument("--max-fps", type=float, default=3.0)
    ap.add_argument("--preview-fps", type=float, default=20.0)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--camera-device", default="/dev/video0")
    args = ap.parse_args(argv)

    try:
        art = resolve_tip_artifacts(
            repo=args.repo,
            models_dir=args.models_dir,
            decoder=args.decoder,
            mmproj_override=args.mmproj,
            use_f16_mmproj=os.environ.get("USE_F16_MMPROJ", "0") == "1",
            allow_diagnostic_fallback=os.environ.get("ALLOW_DIAGNOSTIC_FALLBACK", "0") == "1",
            allow_fp_detector=os.environ.get("ALLOW_FP_DETECTOR", "0") == "1",
        )
    except TipPreflightError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    man = build_run_manifest(
        repo=args.repo,
        run_id=args.run_id,
        out_dir=args.out_dir,
        artifacts=art,
        llama_bin=args.llama_bin,
        max_fps=args.max_fps,
        preview_fps=args.preview_fps,
        mock=args.mock,
        camera_device=args.camera_device,
        cache_prompt=False,
    )
    out_path = write_run_manifest(args.out_dir / "run_manifest.json", man)
    print(f"RUN_LABEL={art.run_label}")
    print(f"DECODER={art.decoder}")
    print(f"MMPROJ={art.mmproj}")
    print(f"DETECTOR={art.detector}")
    print(f"DIAGNOSTIC={1 if art.diagnostic else 0}")
    print(f"MANIFEST={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
