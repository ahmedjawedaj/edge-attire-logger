# Portable runtime: Pi, macOS, Linux and Windows

Runbook for / / IF-08: build the pinned runtime on a developer machine, get verified model
files onto it, and run the harness with the right platform, backend and evidence label. Every command
below was run (or is marked as not run) on the machine stated next to it.

**Evidence rule first.** Only the Raspberry Pi 5 produces official latency, memory, power and thermal
evidence (spec section 2.1). A macOS, Linux or Windows run is a host diagnostic: `run.py` labels it
`host_diagnostic_not_pi_evidence` (smoke) or `host_quality_only` (baseline) and collects no telemetry.
Do not quote a host number as a Pi number, and do not present a truncated diagnostic answer as baseline
quality.

## 1. What is detected, and what you can override

`src/platform_runtime.py` resolves one profile per run:

| Platform | Detected by | Default backend | llama-server | Model folder | Threads | Port | Telemetry | Run prefix |
|---|---|---|---|---|---|---|---|---|
| `pi` | `vcgencmd` present | `cpu` | `third_party/llama.cpp/build/bin/llama-server` | `~/models` | 4 | 8080 | yes | `s0` / `b0` |
| `pc` | `platform.system() == Windows` | `inherited` | `third_party/llama.cpp/build-win/bin/Release/llama-server.exe` | `D:\EdgeLog_models\gguf` | 16 | 8081 | no | `pc_s0` / `host_b0` |
| `mac` | `Darwin` | `cpu` | `third_party/llama.cpp-mac-<backend>/build/bin/llama-server` | `~/EdgeLog_models/gguf` | performance cores | 8081 | no | `host_s0` / `host_b0` |
| `linux` | `Linux` without `vcgencmd` | `cpu` | `third_party/llama.cpp-linux-<backend>/build/bin/llama-server` | `~/EdgeLog_models/gguf` | `os.cpu_count()` | 8081 | no | `host_s0` / `host_b0` |

`inherited` is the honest label for the existing Windows `build-win` executable: this tool does not know
which backends that build was configured with, so it does not call it a CPU build and it adds no flag to
its launch command. Pass `--backend cpu` there to force CPU execution explicitly, or `--backend cuda` to
use a separate `build-win-cuda` build.

The Pi and Windows rows are the values the harness used before this module existed; existing Pi and PC
evidence remains reproducible. An unknown operating system is an error that asks for `--platform`, not a
silent assumption that a Windows `.exe` and `D:\` exist.

Overrides on `run.py smoke` and `run.py baseline`:

```bash
--platform {pi,pc,mac,linux} # override detection
--backend {cpu,metal,cuda} # which build to use; default cpu
--server-bin /path/to/llama-server
--model-dir /path/to/gguf
--threads N # smoke only; baseline threads come from the config
--port N
```

Refused combinations give the reason and the alternative instead of failing later:

* `--backend cuda` on `mac`: macOS has no CUDA; llama.cpp uses its CPU or Metal backend there (it never
 uses PyTorch MPS). Use `--backend cpu` or `--backend metal`.
* `--backend metal` on `linux`/`pc`/`pi`: Metal is macOS only.
* `--backend metal|cuda` on `pi`: the Pi baseline runtime is the CPU backend (spec section 4.2).
* `--platform pi` on a machine without `vcgencmd`: a host cannot produce Pi telemetry/power evidence, so
 the Pi evidence scope is not available there.

Each run records the resolved selection in `results/<run_id>/run_manifest.json` under
`platform_runtime`, including the backend, the offload, the overrides used and an explicit
`acceleration_claim`.

### The backend label is enforced, not assumed

* `--backend cpu` launches with `--n-gpu-layers 0 --no-mmproj-offload`, so **both** the language layers and
 the vision projector stay on the CPU even when the selected binary has Metal or CUDA linked in.
 `--n-gpu-layers 0` alone would leave the multimodal projector offloaded. Measured on this Mac with the
 *same* Metal-capable `llama-bench` binary and the frozen decoder (`-p 0 -n 8 -r 1`, host diagnostic,
 single repetition): **1.03 t/s with `-ngl 0` against 55.32 t/s with `-ngl 999`**. The "backend" column
 still prints `MTL,BLAS` in both cases, which is exactly why a label alone is not evidence.
* `--backend metal` / `--backend cuda` launch with `--n-gpu-layers 999 --mmproj-offload` and are refused up
 front if the selected binary reports no such device: `llama-server --list-devices` is probed before the
 run and its output is stored in the manifest under `runtime_provenance.devices`. The exact flag list is
 recorded as `platform_runtime.offload_flags`.
* `inherited` (Windows default) adds no offload flag at all, preserving the existing launch command.

### Runtime provenance: no borrowed commits

Before each run, `src/runtime_identity.py` records the launched executable's size and SHA-256, its
`--version` string, its device list, and the llama.cpp commit/patches it came from - from the Git checkout
that contains it, or from a `third_party/build_evidence/*/build.json` whose recorded executable hash
matches. If neither can establish the commit, the manifest says `unknown_unverified`; a commit is never
copied from an unrelated `third_party/llama.cpp` checkout just because that path exists.

A run is only Pi/Gate evidence when the launched runtime is the pinned commit **with** the approved timing
patch applied, the executable's own `--version` does not report a different commit, no tracked file
outside the patch is modified (`foreign_source_changes`), and the patched files' **contents** are HEAD
plus exactly the approved patch set (`source_content_problems`). That last check matters because a
reverse-apply test only proves the patch's own lines are present: an unrelated edit elsewhere inside one
of the patched files would otherwise pass unnoticed. The expectation is rebuilt from `HEAD` blobs in a
throwaway directory per call, so your checkout, index and files are never touched and concurrent runs
cannot collide. Otherwise `run.py` relabels the run: `smoke` uses the `diag_` prefix and the
`unverified_runtime_or_model_diagnostic` scope, and `baseline` uses `unverified_runtime_diagnostic`
(which maps to a `diag_` run id, never `b0_`). `scripts/build_llama.py` applies the same content check
before reusing an existing checkout, and refuses rather than repairing it.

**Known limit, recorded as `provenance_strength`.** These are checks on *source content*, not signing.
A build record ties the commit to this exact executable by SHA-256
(`build_record_matches_executable_sha256`). A Git checkout only shows the source the binary was presumably
built from (`source_checkout_inferred_not_binary_attestation`): a stale binary from an earlier build of
the same tree would look identical. The tool states which of the two it had rather than adding
build-attestation machinery.

### Model bytes are checked before the model is loaded

`run.py baseline` verifies both GGUF files against `manifests/models.json` (size and SHA-256) *before*
starting llama-server. A mismatch - including a file with the correct name and the correct size but a
different conversion - gives `run_completion_status: blocked_preflight` and the server is never started.
`run.py smoke` performs the same check and continues as an explicitly labelled unverified-model
diagnostic. The `--mock-vlm` path loads no model and therefore never hashes multi-GB files.

Hashes are reused only for a file whose size, mtime, inode and device are unchanged (cache in
`~/.cache/a2-edgelog/model_hashes.json`, override with `EDGELOG_MODEL_HASH_CACHE`); `.sha256` sidecars written
by other tools are not trusted as evidence. The post-run `model_artifacts` entries reuse the verified
hashes and set `model_files_changed_during_run` if a file changed while the run was in progress.

### Live camera capture

`CameraSource` captures through ffmpeg's Linux V4L2 input, so `run.py baseline --camera` is refused with
the reason on macOS and Windows, and on the Pi/Linux when the selected `--device` does not exist or
`ffmpeg`/`v4l2-ctl` are missing. No macOS capture adapter is claimed or faked. A live session that
produces zero frames is recorded as `terminated` with the capture failure, never as a completed run with
balanced accounting over no frames. Physical camera acceptance is still pending: the Pi webcam is
unplugged, so no live run has been executed.

## 2. Build the pinned runtime on macOS or Linux

Prerequisites: Git, CMake 3.14+ and a C/C++ compiler. On macOS the Command Line Tools are enough
(`xcode-select --install`); on Debian/Ubuntu `sudo apt-get install -y git cmake build-essential libssl-dev`.

```bash
# show the plan (commit, patch, flags, paths) without touching anything:
python3 scripts/build_llama.py --dry-run

# CPU build for this host:
python3 scripts/build_llama.py --backend cpu

# macOS GPU build, as a separate checkout and binary:
python3 scripts/build_llama.py --backend metal
```

What the helper guarantees:

* The commit comes from `manifests/models.json` (`620d2225cc436ab0b001e3200e590e3b286ef9ab`) and the
 approved `patches/llama.cpp/0001-mtmd-stage-timing.patch` is applied once, idempotently.
* Each platform/backend pair uses its own checkout (`third_party/llama.cpp-mac-cpu`,
 `third_party/llama.cpp-mac-metal`, `third_party/llama.cpp-linux-cpu`, ...). It never checks out over,
 resets or reconfigures the Pi/Windows checkout `third_party/llama.cpp`, and it stops if a checkout
 contains changes that are not from the approved patch.
* `--platform pi` and `--platform pc` are refused: the Pi keeps `scripts/setup_pi.sh`, Windows keeps its
 documented Visual Studio/CMake steps (section 6).
* A CPU build is configured with `-DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_CUDA=OFF`, so a CPU run cannot
 be reported as accelerated; a Metal build adds `-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON`.
* Text-only build evidence is written to `third_party/build_evidence/<platform>-<backend>/`
 (`build.json`, `CMakeCache.txt`, `llama_cpp_commit.txt`, `llama_cpp_patches_sha256.txt`,
 `toolchain_versions.txt`) with the executable sizes, SHA-256s, `--version` output and the
 `llama-server --list-devices` backend list. `third_party/` is not in Git: keep binaries out of the
 repository and copy only the small JSON into `manifests/build/` if a reviewer asks for it.

Measured on this Mac (Apple M1 Max, macOS 15.6.1, Apple clang 17.0.0, CMake 3.26.1):

| Backend | `llama-server --list-devices` | Notes |
|---|---|---|
| `cpu` | `Available devices: (none)` | no GPU/BLAS backend linked |
| `metal` | `MTL0: Apple M1 Max (49152 MiB)`, `BLAS: Accelerate` | GPU backend present |

The offline Metal shader compiler (`xcrun metal`) ships only with the full Xcode installation. It is not
required here: `GGML_METAL_EMBED_LIBRARY=ON` embeds the shader source and the Metal framework compiles it
at runtime. The helper prints that note instead of claiming a toolchain it did not use.

## 3. Get verified model files onto the host

The baseline GGUF pair is never produced by a host build. There are now three routes, all ending in the
same check against `manifests/models.json`:

1. **Import files you already have** (below).
3. **Convert locally** and let verification decide — which currently still fails for the decoder
 (section 3's conversion note).

```bash
# check files that are already in place (no network, no package installation):
bash scripts/prepare_models.sh --model-root "$HOME/EdgeLog_models" --verify-only

# publish a copied candidate only if it matches manifests/models.json exactly:
python3 scripts/import_models.py --model-root "$HOME/EdgeLog_models" \
 --candidate "$HOME/incoming/qwen3.5-2b-bf16.gguf" --note "copied from the Pi"

# or point at a staging folder (hidden/partial transfer names are skipped):
python3 scripts/import_models.py --model-root "$HOME/EdgeLog_models" \
 --candidate-dir "$HOME/EdgeLog_models/import_pi5" --dry-run
```

`import_models.py` identifies a candidate by size **and** SHA-256, not by filename, so a renamed or
freshly converted file cannot slip in. It refuses a file whose size is still changing, copies through a
`.importing` staging name, re-hashes the copy before replacing the target, writes the `.sha256` file and
appends an `imports.json` record. A candidate that does not match is left untouched and reported; the
frozen hashes in `manifests/models.json` are read only.

Full download and conversion (`bash scripts/prepare_models.sh --model-root "$HOME/EdgeLog_models"`) is
unchanged and still blocked for the decoder: see the
note in [REPRODUCE.md](REPRODUCE.md). Native Mac and Linux conversions of
this source revision both produce a decoder hash that the frozen manifest rejects, so a fresh conversion
is a diagnostic candidate, not a baseline artifact. The per-element difference below was measured on the
**macOS** conversion; the Linux difference is so far established by hash only.

### Diagnosing a conversion that does not match

```bash
python3 scripts/compare_gguf.py \
 "$HOME/EdgeLog_models/gguf/qwen3.5-2b-bf16.gguf" \
 "$HOME/EdgeLog_models/gguf/qwen3.5-2b-bf16.partial.gguf" \
 --report "$HOME/EdgeLog_models/diagnostics/decoder_canonical_vs_native_mac.json"
```

This reads both files locally and reports header/metadata differences, per-tensor SHA-256s and, for the
tensors that differ, how many elements differ with the largest absolute/relative difference and a few
example values (F32, F16 and BF16 are decoded). Run here against the frozen decoder and the rejected
native-Mac conversion, it found identical metadata and tensor tables, 319 of 335 tensors byte-identical,
and 32 differing float32 elements confined to `blk.<n>.ssm_a`: 16 of those 18 tensors differ, `blk.13` and
`blk.21` match (largest absolute difference 5.96e-08, about one float32 ULP). Long metadata arrays are summarized by length and digest
instead of being dumped, examples are capped, and nothing is modified. Keep reports and candidates under
`~/EdgeLog_models/diagnostics/`, outside Git.

## 4. Run the harness on a host

Host prerequisites are PyYAML and Pillow (`requirements-host.txt`); Pillow is required, not optional,
because the official input preflight inspects real image data. On the Pi they come from apt
(`python3-yaml`, `python3-pil`, installed by `scripts/setup_pi.sh`) so they belong to the system Python
that runs `run.py`.

```bash
# S0 image smoke, host diagnostic (two describe + two people images by default):
python3 run.py smoke --model-dir "$HOME/EdgeLog_models/gguf"

# smaller diagnostic: one image per prompt, Metal backend:
python3 run.py smoke --backend metal --describe-images data/smoke/synthetic_page.jpg \
 --people-images data/smoke/synthetic_person_1.jpg --note "host portability check"

# pipeline check with no model at all (mock VLM, clearly labelled diagnostic):
python3 run.py baseline --stream data/manifests/streams/campus_dryrun_20261016.json --mock-vlm 0.2

# host config/parsing/integrity checks:
python3 -m unittest discover -s tests -v
python3 run.py validate-config configs/b0_teacher.yaml
python3 run.py validate-config --expect-invalid configs/invalid/*.yaml
PYTHONPATH=src python3 -m data.compose --audit
```

If the executable or the models are missing, the harness now says which one and what to do:

```text
Missing files:
 .../third_party/llama.cpp-mac-cpu/build/bin/llama-server
 /Users/you/EdgeLog_models/gguf/qwen3.5-2b-bf16.gguf

llama-server for mac/cpu is not built at .../llama.cpp-mac-cpu/build/bin/llama-server.
 build it: python3 scripts/build_llama.py --backend cpu
 or point at an existing build: --server-bin /path/to/llama-server
Baseline model files are not in /Users/you/EdgeLog_models/gguf.
 verify copied originals: bash scripts/prepare_models.sh --model-root "/Users/you/EdgeLog_models" --verify-only
 publish a verified candidate: python3 scripts/import_models.py --model-root "/Users/you/EdgeLog_models" --candidate <file>
 or point at another folder: --model-dir /path/to/gguf
```

Keep `--max-tokens` at its default for any run whose answers will be read. A lowered cap is a diagnostic
convenience: if a response is truncated (`finish_reason = length`), the harness records the truncation and
that answer is not baseline-quality evidence. The two repeat requests that prove the prompt cache is off
are deliberately sent with `max_tokens=16` by `src/smoke_client.py` and always finish with `length`; they
are cache evidence, not answers.

Measured on this Mac with the verified frozen pair (host diagnostics, never Pi evidence): the Metal build
loaded the model in 4.0 s and answered the two images in 12.0 s and 6.1 s (4/4 requests completed,
sampling and cache-off verified, thinking blocks present), generating 545 and 302 tokens at 49.8 and
53.8 tokens/s.

The CPU build is much slower, but no CPU answer was ever completed, so treat CPU durations as an
open question rather than a measurement: the interrupted CPU run loaded the model in 5.0 s, encoded the
image in 2.59 s, decoded 300 image tokens in 80.5 s and then generated 238 tokens at 1.39 tokens/s before
it was stopped by hand. Scaling the *observed* Metal answer lengths (302-545 tokens) at that rate
suggests a few minutes of CPU generation per answer; the 4096-token cap is the worst case, not a typical
answer, and thinking length varies per image. Allow time generously for a CPU host check, or use the
Metal build for interactive work.

## 5. Get a reviewed revision onto the Pi (standard Git)

The Pi fetches from GitHub itself. The integrator has configured and tested a dedicated **read-only**
deploy key that stays on the Pi (`~/.ssh/edgelog_github_readonly`, repository-local `core.sshCommand` with
`IdentitiesOnly`, `BatchMode`, pinned host key): the Pi can read branches once they are pushed and cannot
push. No key, token or password is copied between machines.

On the Pi, from the checkout (the operator runs these):

```bash
cd ~/edgelog
git fetch --no-tags origin main
git status --porcelain --untracked-files=no # must be empty before switching
git checkout --detach <reviewed-sha> # or: git merge --ff-only origin/main
git rev-parse HEAD # must equal the reviewed revision
```

Every run records `code_commit`, so sync before any measured run and check that both machines report the
same commit. Ignored paths on the Pi (`third_party/`, `results/`, `~/models`, `~/data`) are untouched by a
checkout; keep the models and data outside Git as before. If the working tree is dirty, commit or stash on
a branch rather than forcing a checkout over someone's work.

Source updates still go through reviewed PRs: the Mac pushes, the Pi only reads. An explicit manual
`git bundle` transfer remains available as an operator-only fallback for a specific reviewed target; this
repository deliberately ships **no** generic sync helper (see the orchestration `PI_SYNC_DECISION.md` and
`sync-helper.review.txt`).

## 6. Windows notes (unchanged)

The Windows path is untouched: build llama.cpp at the same commit with the same patch into
`third_party\llama.cpp\build-win` (Release), keep models in `D:\EdgeLog_models\gguf` and prepare them with
`.\scripts\prepare_models.ps1`. `run.py` keeps the `pc` defaults, so existing PC transcripts stay
reproducible. A host executable is always rebuilt for its own OS and architecture; the GGUF files are
portable between machines that run the same pinned runtime.

## 7. What CI checks, and what it deliberately does not

Workflows live in `.github/workflows/`. None of them downloads model weights or runs inference.

| Workflow | Runs | What it proves |
|---|---|---|
| `ci.yml` lint | every push and pull request | `ruff check .` finds no syntax errors, undefined names or redefinitions |
| `ci.yml` tests | Ubuntu 24.04, Python 3.11, 3.12 and 3.13 | full unit suite, B0 config accept and reject, ledger validation, passage audit, shell syntax, helper plan and help paths, mock gate smoke test |
| `ci.yml` windows | Windows Server 2022, Python 3.12 | portable model-file integrity, replay preflight and run-guard suites, B0 config accept and reject |
| `runtime-build.yml` | when the runtime, patch or manifest changes | the pinned llama.cpp CPU runtime builds natively on Linux and `runtime_identity.describe_runtime` confirms its commit, the approved timing patch and that a CPU build advertises no accelerator |
| `codeql.yml` | pushes, pull requests, weekly | static security analysis of the Python code |
| `secret-scan.yml` | pushes and pull requests | gitleaks over the full history |
| `dependency-review.yml` | pull requests | no new dependency with a high severity advisory |
| `commit-attribution.yml` | pull requests | new commits carry no AI assistant credit, see `AGENTS.md` |

The decoder hash issue from section 3 is not a CI job. A fresh native conversion that fails the frozen hash is a
failed check, and the hashes in `manifests/models.json` are never relaxed to make it pass.

Read the results differently. The test job is about this repository's Python. `runtime-build.yml` is real Linux
build evidence for the pinned runtime. The Windows job covers only the portable host scope and does not assert
that Linux camera, POSIX hook, model-download or Windows inference paths work on Windows. None of them is Pi
evidence, and none of the automatic jobs runs the model.
