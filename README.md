# Edge Attire Logger

[![CI](https://github.com/ahmedjawedaj/edge-attire-logger/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmedjawedaj/edge-attire-logger/actions/workflows/ci.yml)
[![CodeQL](https://github.com/ahmedjawedaj/edge-attire-logger/actions/workflows/codeql.yml/badge.svg)](https://github.com/ahmedjawedaj/edge-attire-logger/actions/workflows/codeql.yml)
[![Secret scan](https://github.com/ahmedjawedaj/edge-attire-logger/actions/workflows/secret-scan.yml/badge.svg)](https://github.com/ahmedjawedaj/edge-attire-logger/actions/workflows/secret-scan.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Release](https://img.shields.io/github/v/release/ahmedjawedaj/edge-attire-logger?include_prereleases)](https://github.com/ahmedjawedaj/edge-attire-logger/releases)

**Edge AI system that detects people and logs what they wear in about one second on a Raspberry Pi 5.**
Fine-tuned 0.8B vision-language model, llama.cpp and YOLO, privacy-first with no faces and no cloud.
A fixed camera watches a doorway. When a new person appears, EdgeLog describes what they are wearing with a
small vision-language model that runs fully on the device, and posts one structured record. No cloud, no
faces, no identities.

```json
{"person": "P1", "upper": "grey", "lower": "black", "outerwear": "none", "bag": "absent", "glasses": "absent"}
```

## Why this is hard

A camera produces 15 to 30 frames per second. An unmodified 2B parameter vision-language model needs 13 to 19
seconds per person on a Pi 5. If you send it every frame, the queue grows forever and records arrive long after
the person has left. Edge Attire Logger (EdgeLog in code and docs) makes the model call rare and cheap:

1. a **person gate** (INT8 YOLO detector, tracker, re-identification) decides *when* a description is needed,
2. a **crop** sends only the person to the model, not the full frame,
3. a **0.8B model fine-tuned with LoRA** answers in six single-token words instead of free-form JSON,
4. a **quantised GGUF build served by llama.cpp** with a pinned prompt cache keeps one call under a second.

## Results on a Raspberry Pi 5 (8 GB, CPU only)

| Path | Time per new person | Notes |
|---|---|---|
| Baseline VLM (Qwen3.5-2B, full frame) | 13 to 19 s | the starting point |
| **VLM path** (0.8B LoRA, 96x192 crop plus head strip) | **0.98 s mean, 1.02 s p95** per call, 1.33 s mean from first seen to posted | 32 of 32 visitors logged, 0 false records, 1 duplicate |
| Fast path (no VLM, distilled attribute network) | 0.47 s median, 0.67 s max | colour accuracy about 80 percent upper, 75 percent lower on Market-1501 |

Clothing accuracy of the VLM path on an 11 minute test video of eight held-out people, first record per visit:

| Model | Upper | Lower | Outerwear | Bag | Glasses | Overall |
|---|---|---|---|---|---|---|
| Original LoRA | 41.2 | 32.4 | 88.2 | 91.2 | 67.6 | 64.1 |
| Fine-tuned (run A, 8 dev people) | 50.0 | 56.2 | 96.9 | 100 | 75.0 | 75.6 |
| **Fine-tuned (run B, 11 dev people)** | 53.1 | 56.2 | 100 | 100 | 90.6 | **80.0** |

**Honest limits.** The target was 90 percent and it was not reached. The remaining errors are colour (grey for
white or blue, pink for red). The test set has eight distinct outfits, so the 95 percent interval is about
plus or minus 12 points. Development labels were produced by the author and not by independent annotators.
Glasses and hat are unreliable for people shorter than about 70 pixels. Read [docs/RESULTS.md](docs/RESULTS.md)
before quoting any number.

![Accuracy per model and latency per path on a Raspberry Pi 5](docs/images/results.png)

## How it works

```mermaid
flowchart LR
    CAM[Camera or video] --> MG[Motion and quality gate]
    MG --> DET[Person detector<br/>YOLO INT8 320]
    DET --> TRK[Tracker and merge]
    TRK --> RID{New person?<br/>re-id store}
    RID -- already logged --> SKIP[Suppress duplicate]
    RID -- new --> CROP[Best crop<br/>body plus head strip]
    CROP --> VLM[llama-server<br/>Qwen3.5-0.8B LoRA Q4_K_M]
    VLM --> PARSE[Parse and validate]
    PARSE --> SINK[(records.jsonl)]
    PARSE --> DASH[Live dashboard]
```

Details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The story of how it got from 13 seconds to one
second, including what was tried and dropped, is in [docs/PROCESS.md](docs/PROCESS.md).

## Quick start (any laptop, no GPU, no model download)

```bash
git clone https://github.com/ahmedjawedaj/edge-attire-logger.git
cd edge-attire-logger
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-host.txt
python -m unittest discover -s tests                 # about two minutes
python run.py validate-config configs/b0_teacher.yaml
make mock-gate                                       # gate, tracker and dashboard with a mock model
```

Run the dashboard from a video with the real detector and a model server:

```bash
python scripts/fetch_yolo_onnx.py                    # exports the detector, needs ultralytics
llama-server -m edgelog-vlm.gguf --mmproj mmproj-q8_0.gguf -t 4 -c 4096 -np 1 \
  -cram 256 -ctxcp 4 --jinja --chat-template-file training/v3.jinja \
  --n-gpu-layers 0 --no-mmproj-offload --reasoning-format none --temp 0.0 --port 8082
VLM_PROMPT=v3 VLM_FOVEA=1 python -m scripts.video_run clip.mp4 detector.onnx out/run \
  --short --merge --serial --hits 2 --fps 4 --max-wait 8 --server http://127.0.0.1:8082
```

`-cram 256 -ctxcp 4` is required. Without it the server grew to 6 GB and was killed after about 120 images.
Model weights are not in this repository, see [docs/MODELS.md](docs/MODELS.md) for the list and hashes and [docs/REPRODUCE.md](docs/REPRODUCE.md) for the training and
GGUF build recipe and [docs/PLATFORM_RUNTIME.md](docs/PLATFORM_RUNTIME.md) for Pi, Mac, Linux and Windows setup.

## Models

| Model | What it is | Size | Result |
|---|---|---|---|
| **VLM, run B** | Qwen3.5-0.8B with a LoRA adapter, GGUF Q4_K_M, plus a Q8_0 vision projector | 464 MB and 116 MB | 80.0 overall, 0.99 s per call on a Pi 5 |
| VLM, run A | Same recipe, fewer development people | 464 MB | 75.6 overall |
| Original VLM | Same recipe, public data only | 464 MB | 64.1 overall |
| Attribute network | MobileNetV3-small distilled from ResNet-50, no VLM | 8.7 MB | 0.47 s median per person |

Weights are not stored in Git. Hashes, training details and licence notes for every model are in
[docs/MODELS.md](docs/MODELS.md).

## Notebooks and training

| Notebook | Opens in | What it does |
|---|---|---|
| [`01_lora_qwen35_2b_vision_colab`](notebooks/01_lora_qwen35_2b_vision_colab.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmedjawedaj/edge-attire-logger/blob/main/notebooks/01_lora_qwen35_2b_vision_colab.ipynb) | First vision LoRA fine-tune on Qwen3.5-2B (T4) |
| [`02_merge_lora_to_gguf_colab`](notebooks/02_merge_lora_to_gguf_colab.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmedjawedaj/edge-attire-logger/blob/main/notebooks/02_merge_lora_to_gguf_colab.ipynb) | Merge an adapter and write a quantised GGUF |
| [`03_merge_lora_project_llamacpp_gguf_colab`](notebooks/03_merge_lora_project_llamacpp_gguf_colab.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmedjawedaj/edge-attire-logger/blob/main/notebooks/03_merge_lora_project_llamacpp_gguf_colab.ipynb) | Same, using the pinned llama.cpp commit |

The 0.8B fine-tune and the distilled attribute network were trained on a Kaggle T4 pair (about 55 minutes) with
[`training/kaggle_vlm_lora.py`](training/kaggle_vlm_lora.py) and [`training/kaggle_kd.py`](training/kaggle_kd.py).
`training/build_vlm_script.py` turns them into a single-paste Kaggle notebook. Steps are in
[docs/REPRODUCE.md](docs/REPRODUCE.md).

## Hardware

Raspberry Pi 5 (8 GB) with the official active cooler and 27 W supply, and a USB camera (a Logitech C930e was
used). CPU only, no accelerator. The model server runs on four threads, and `-cram 256 -ctxcp 4` keeps its memory
bounded.

## Repository layout

| Path | What is there |
|---|---|
| `src/` | Pipeline: gate, tracker, re-id, VLM clients, parser, scheduler, evaluation, dataset tooling |
| `scripts/` | Entry points: video runs, live monitor, dashboard demo, benchmarks, model preparation |
| `training/` | LoRA and distillation training scripts, label builders, the chat template used for serving |
| `notebooks/` | Colab notebooks for LoRA fine-tuning and GGUF conversion |
| `configs/` | Frozen baseline config, optimised experiment configs, deliberately invalid configs used as tests |
| `experiments/` | Experiment ledger: every change is measured against the previous accepted version |
| `manifests/` | Pinned model hashes and the llama.cpp commit and patch the runtime must match |
| `dashboard/` | Live view of the camera, the model calls and the re-id decisions |
| `tests/` | About 850 unit and integration tests, all runnable without a Pi, camera or weights |
| `docs/` | Architecture, process, results, evaluation, platform and scoring documentation |

## Evidence and reproducibility

- Every experiment is a config with a hash. Invalid configs are part of the test suite.
- The runtime is pinned to a llama.cpp commit plus a small timing patch, and CI checks the identity of the build.
- Scoring rules are written down before the runs ([docs/SCORING_POLICY.md](docs/SCORING_POLICY.md)) and thresholds
  were fixed on development people, never on the test people.
- Latency numbers are measured on the Pi. Host timings are labelled diagnostics and never compared with Pi timings.

## Privacy and data

EdgeLog never stores faces or identities. Re-identification keeps a short-lived appearance vector in memory to
avoid logging the same visitor twice. Live camera use requires `--consent-confirmed`. Training and evaluation
data come from public research datasets and are not redistributed here:
see [docs/DATASETS.md](docs/DATASETS.md) for licences and required citations.

## Contributing and security

Pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first. Report vulnerabilities privately as
described in [SECURITY.md](SECURITY.md).

## License

Code is released under the [MIT License](LICENSE). Datasets and model weights keep their own licences, listed in
[docs/DATASETS.md](docs/DATASETS.md).
