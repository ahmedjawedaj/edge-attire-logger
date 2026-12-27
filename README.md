# Edge Attire Logger

[![CI](https://github.com/ahmedjawedaj/edge-attire-logger/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmedjawedaj/edge-attire-logger/actions/workflows/ci.yml)
[![CodeQL](https://github.com/ahmedjawedaj/edge-attire-logger/actions/workflows/codeql.yml/badge.svg)](https://github.com/ahmedjawedaj/edge-attire-logger/actions/workflows/codeql.yml)
[![Secret scan](https://github.com/ahmedjawedaj/edge-attire-logger/actions/workflows/secret-scan.yml/badge.svg)](https://github.com/ahmedjawedaj/edge-attire-logger/actions/workflows/secret-scan.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Release](https://img.shields.io/github/v/release/ahmedjawedaj/edge-attire-logger?include_prereleases)](https://github.com/ahmedjawedaj/edge-attire-logger/releases)

**Edge AI system that detects people and logs what they wear in about one second on a Raspberry Pi 5.**
Fine-tuned vision-language models, llama.cpp and YOLO, privacy-first with no faces and no cloud.
A fixed camera watches a doorway. When a new person appears, a small model describes the clothes and posts one structured record. A larger model checks
the answer when nobody is in view. Everything runs on the four CPU cores of the Pi.

![Recommended setup on a Raspberry Pi 5: 0.80 s from first seen to record for a new person, 2.2 s in a crowd where it was 11 s before, 87.3 percent right details on the test video and 89.3 in the crowds, 32 of 32 visits logged, 2.7 W board power](docs/images/numbers.png)

[Download the models](https://drive.google.com/drive/folders/12NqUyMwfox4-6DKAnKHYEoPbfgBA8C07) ·
[All results and limits](docs/RESULTS.md) ·
[Run it](#run-it-on-a-raspberry-pi-5) ·
[Quick start on a laptop](#quick-start-any-laptop-no-gpu-no-model-download) ·
[Older versions](docs/HISTORY.md)

## Latest results, 27 December 2026

Two models share the work. The **0.8B answers at once**, the **2B checks** the answer later and replaces it. Both run on a small server of our own
([`native/`](native/)) that makes one call 1.7 times faster than `llama-server`, with the same accuracy.

| Raspberry Pi 5, mean of four starts of the videos | V15, one model | **Recommended: 0.8B and 2B check** |
|---|---:|---:|
| Right details, 11 minute video, 8 people | 86.7 | **87.3** |
| Right details, four crowded clips, 98 people | 86.2 | **89.3** |
| Gain over V15, all people together | | **+2.4** (95% interval +0.6 to +4.3) |
| New person, first seen to record, median | 1.10 s (one run) | **0.80 s** |
| The same in a crowd, median and 95th percentile | 11.0 s, 14.8 s | **2.2 s, 4.0 s** |
| Somebody who comes back | 0.33 s (one run) | 0.34 s |
| Visits logged | 32 of 32, 90 to 92 of 98 in the crowds | 32 of 32, 90 to 92 of 98 in the crowds |
| One model call | 0.77 s | 0.45 s, the check 2.9 s |
| Board power, memory of the model servers | 2.2 W, 1.5 GB | 2.7 W, 3.8 GB |

![Left: right details on 180 labelled visits rise from 70.7 for run B to 86.6 for the 0.8B and 87.9 for the 2B check. Right: waiting time falls from 13 to 19 s in the first version to 0.80 s, and in a crowd from 11 to 2.2 s](docs/images/results.png)

**With a live camera** (Logitech C930e at 1920x1080, first test in a room, 27 December): first answer after 1.28 s (median), slowest 2.98 s, 12 records. This is a first
test with three people, so it shows that the setup works and not how accurate it is.

**The 90 percent target is not proven.** Two setups had one run with 90.6 and 91.9, and then 85 to 88 when other frames of the same video were picked.
So every setup is now judged by four starts.

## What we found out: a larger model repeats the mistakes of a smaller one

It is common to let a large model check a small one. We trained four models that differ only in size and in who wrote the colour labels, twice each, and asked what the 2B says when the
0.8B is wrong:

![When both models learned from the same machine labels, the 2B repeats 73 percent of the wrong colours and corrects 16 percent. A 2B taught by human labels repeats 29 and corrects 56 percent](docs/images/label_source.png)

**A check helps most when the checking model learned from other labels.** The effect is large on PA-100K (+33 and +35 points more repeated mistakes with the same labels, two trainings)
and smaller on our own cameras (+9.5 and +5.1) and on Market-1501 (+2.1, not proven, and +4.6). Better labels also beat size there: the 0.8B with human labels has 78.8 percent of the
colours right, the 2B with machine labels 67.8. Rules, intervals and limits are in [docs/RESULTS.md](docs/RESULTS.md).

## What the model writes

The model itself answers with three tokens: upper colour, lower colour, and one letter that stands for outerwear, bag,
glasses and hat together. There are 40 letters, one per combination.

```text
grey black A
```

The client turns that into a validated record (simplified here, the sink adds ids and timestamps). The person
index comes from the tracker, not from the model:

```json
{"person_index": 0, "attributes": {"upper_colour": "grey", "lower_colour": "black", "outerwear": "none", "bag": "absent", "glasses": "absent"}}
```

There is no JSON generation. The format is learned in fine-tuning, and a small token grammar makes sure that no part of
the answer is skipped. Any word outside the allowed lists is flagged as a schema violation and is never silently repaired
([docs/MODEL_OUTPUT.md](docs/MODEL_OUTPUT.md)).

## See it work

![Dashboard while people walk through a doorway](docs/media/demo_door.gif)

The dashboard during the 11 minute test video. Yellow means waiting for the model, green means posted. Each card on
the right is one record. [MP4](docs/media/demo_door.mp4)

![One person through the system](docs/media/pipeline_steps.png)

The demo and this picture were made with run B, an older version that answered in six words. The steps are the same today, with three tokens and the check at the end.

**Our own recording**, three people at an office door, never used for training:

![Dashboard on our own recording](docs/media/demo_own.gif)

<details>
<summary>A group in a shop aisle, and the fix for logging the same person many times</summary>

Tracking pauses during a model call, so people in a group could be logged again after every pause. Now only one person is
described per pause. The picture below is a cloud replay (22 records before, 9 after). On the Pi the gain on this clip is
small: 11 records before and 10 after, for 6 people. Since then `--group` logs 90 to 92 of 98 people in the crowded clips, with 12 repeats.

![Dashboard with five people in a shop aisle](docs/media/demo_store.gif)

![Records before and after the fix](docs/media/duplicate_fix.png)

</details>

Heads are blurred in everything published here. The videos were replayed on a cloud CPU, so the times on screen are not
Pi times. All 32 test visits of V14, how stable the score is, and what was run where: [docs/EVIDENCE.md](docs/EVIDENCE.md).
Footage credits: [docs/media/CREDITS.md](docs/media/CREDITS.md).

## Why this is hard

A camera produces 15 to 30 frames per second. The unoptimised 2B parameter vision-language model (16 bit, full frame, thinking on)
needs about 640 seconds for one frame on a Pi 5, and our early quicker version still took 13 to 19 seconds per person. If you send it every frame, the queue grows forever and records arrive long after
the person has left. Edge Attire Logger (EdgeLog in code and docs) makes the model call rare and cheap:

1. a **person gate** (INT8 YOLO detector, tracker, re-identification) decides *when* a description is needed,
2. a **crop** sends only the person to the model, not the full frame,
3. a **0.8B model fine-tuned with LoRA** answers in three tokens instead of free-form JSON,
4. a **quantised GGUF build on a small llama.cpp server** ([`native/`](native/)) keeps one call at 0.45 s,
5. a **2B model checks** the answers when nobody is in view, so nobody waits for it.

## Honest limits

- The test video has eight people in eight outfits, the crowded clips 25 different people. That is too few to rank setups that are close to each other.
- The gain of the 2B check is proven in the crowds and not on the video. In a crowd the corrected answer comes after 54 s (median).
- Trouser colour is the weakest attribute. Glasses and hat are unreliable for people shorter than about 70 pixels. Nobody in the video has a labelled bag.
- Groups are much better and not solved. 6 to 8 of 98 people in the crowded clips got no record, and there were about 12 repeats.
- Errors on the 180 visits guided some of the trainings, so those scores are probably a little high.
- Development labels were produced by the author, and the crowd answer key was drafted with an AI assistant. No independent annotator has checked them.
- Video tests run in real time on the Pi. There is no long test with a camera in a real doorway yet.

Read [docs/RESULTS.md](docs/RESULTS.md) before quoting any number.

## The journey: from 13 seconds to one

![Flow chart of the project stages. Baseline 2B model at 13 to 19 s per person, then a person gate with one call per visit, then two branches: a fast path with no VLM at 0.47 s, and a cheaper 2B call at 2.5 s that leads to a 0.8B LoRA model at 0.90 s, six words at 0.97 s, an image-only prompt at 0.85 s, camera-style crops that raise accuracy from 65.6 to 80.0 percent on 32 visits, and the three token answer at 0.74 s that raises accuracy from 70.7 to 79.9 percent on 180 visits, better labels with a head locator at 0.77 s, V15 at 84.3 percent, and today a 0.8B at 0.45 s with a 2B check](docs/images/journey.png)

Diagram source: [docs/diagrams/readme_journey.mmd](docs/diagrams/readme_journey.mmd). The command to regenerate the image is on its first line.

| Stage | What changed | Time per person | What it taught us |
|---|---|---|---|
| 1. First version | Qwen3.5-2B, full frames, free-form JSON, no prompt cache | 13 to 19 s | The queue grows without bound when the model is slower than people arrive. |
| 2. Person gate | YOLO detector, tracker and re-identification decide when to call the model, one call per visit | calls become rare | Empty scenes cost nothing and overload becomes a counted event, not a backlog. |
| 3. Cheaper call | Send the person crop, quantise to Q4_K_M with a Q8_0 projector, pin llama.cpp, short answers | 2.5 s per call on the 2B model | Image tokens and decode dominate the cost. |
| 4. Fast path | MobileNetV3-small distilled from ResNet-50, no VLM at all | 0.47 s median | Fast, but weak on glasses, no outerwear and colour only about 80 percent. Kept as an alternative. |
| 5. Small model | Qwen3.5-0.8B with LoRA, five then six one-word answers | 0.90 to 0.97 s per call | A 0.8B model can hold the format and reach one second on four CPU cores. |
| 6. Recall | Image-only prompt, oversampled rare positives, smaller output head, probability thresholds for glasses, hat and coat | 0.85 s per call | Glasses recall rose from 0.51 to 0.71 at no latency cost. |
| 7. Real camera crops (run B) | Foveated head strip, per-field loss masking, strong augmentation, crops of development people | 0.99 s per call, 1.34 s from first seen to posted | Accuracy on the test video went from 65.6 to 75.6 to 80.0 percent. |
| 8. Three tokens (run F) | One letter for the last four attributes, outerwear and bags learned from 9,000 other people | 0.74 s per call, 1.07 s median from first seen to posted | Crops of 13 people taught the model the people and not the clothes. Many different people fixed it. |
| 9. Better labels and a head locator (run H) | A small pose model places the head strip, more glasses examples, repainted clothes, corrected colour labels, tracks compared by looks | 0.77 s per call, 1.09 s median from first seen to posted | 72.5 to 81.9 percent on the test video at the same speed. In groups the tracker was the problem and not the model. |
| 10. Averaged trainings and group mode (V15) | The average of two trainings, detection never pauses in a group | 0.77 s per call, 1.10 s, in a crowd 11 s | Averaging two trainings beats their mean by 2.3 points at no cost. 92 of 98 people logged and not 73. |
| 11. Own server and a 2B check (now) | One pass for text and picture, Q4_0, a 2B that checks when nobody is in view, half of the 0.8B trained on human labels | **0.45 s per call, 0.80 s, in a crowd 2.2 s** | A check repeats mistakes if both models learned from the same labels. One run of a video ranks nothing. |

Problems that cost the most time, and the fixes:

- **Memory.** The server grew to 6 GB and was killed after about 120 images. Two flags, `-cram 256 -ctxcp 4`,
  keep it flat at 1.6 GB.
- **Power and heat.** An under-voltage crash was fixed with the official 27 W supply. Throttling fell from 98 to
  0 percent after the cooler pads were re-seated and the case lid taken off.
- **Quantisation.** Dynamic INT8 broke the attribute network, so that model ships in FP32, while the YOLO detector
  runs INT8 at 320 pixels.
- **Wrong labels from augmentation.** Cropping to the upper body while keeping the lower colour label taught the
  model to say "not visible". Loss is now masked per field.
- **Rejected options.** A zero-shot CLIP teacher, SmolVLM (its fixed 512 pixel input made the vision step slower)
  and larger crops (0.2 s more with no colour gain).

The full engineering log is in [docs/PROCESS.md](docs/PROCESS.md), older versions and their tables are in [docs/HISTORY.md](docs/HISTORY.md), and the measurements are in
[docs/RESULTS.md](docs/RESULTS.md), [docs/VLM_PATH.md](docs/VLM_PATH.md) and [docs/FAST_PATH.md](docs/FAST_PATH.md).

## How it works

![Flow chart of the pipeline. Camera or video, motion and quality gate, person detector, tracker and merge, then a re-id check. A person already logged is suppressed as a duplicate. A new person goes to best crop, llama-server, parse and validate, then records.jsonl and the live dashboard](docs/images/how_it_works.png)

Diagram source: [docs/diagrams/readme_how_it_works.mmd](docs/diagrams/readme_how_it_works.mmd). The command to regenerate the image is on its first line.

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

## Run it on a Raspberry Pi 5

1. Build llama.cpp at the pinned commit and the small server, see [docs/REPRODUCE.md](docs/REPRODUCE.md).
2. Download the four files of the [recommended setup](https://drive.google.com/drive/folders/12NqUyMwfox4-6DKAnKHYEoPbfgBA8C07), and `pose_int8_160.onnx` and `osnet_x0_25_msmt17.onnx` from the
   [older folder](https://drive.google.com/drive/folders/1Oihcti42nMce3-lQW1PbLq86K2rKmCFv). `python scripts/fetch_yolo_onnx.py` exports the person detector. Hashes are in [docs/MODELS.md](docs/MODELS.md).
3. Start both servers and the camera:

```bash
LD_LIBRARY_PATH=./fast_encoder ./edge_vlm_server edgelog-vlm08x-Q4_0.gguf mmproj08x-q8_0.gguf 8082 4 &
LD_LIBRARY_PATH=./fast_encoder ./edge_vlm_server edgelog-vlm02s-Q4_0.gguf mmproj-qwen3.5-2b-q8_0.gguf 8083 4 &
export VLM_PROMPT=v5 VLM_FOVEA=1 VLM_HEAD=pose_int8_160.onnx VLM_THR="glasses=0.5,hat=0.5,coat=0.5,bag=0.5"
python -m scripts.video_run camera:0 detector.onnx out/live --short --serial --looks osnet_x0_25_msmt17.onnx --reid osnet_x0_25_msmt17.onnx \
  --motion --group --second-look 0.5 --check-server http://127.0.0.1:8083 --check-size 192x384 --check-two \
  --hits 2 --fps 4 --server http://127.0.0.1:8082 --camera-size 1920x1080 --edge-wait 2 --consent-confirmed
```

A video file works in place of `camera:0`. `--dashboard FOLDER` shows the run live in the browser. `llama-server` works too and is slower, its command is in [docs/REPRODUCE.md](docs/REPRODUCE.md).
Everybody in view of a camera must have agreed, that is what `--consent-confirmed` confirms.

## Models, training and data

| What | Where | Who can open it |
|---|---|---|
| **The two models of the recommended setup**, picture encoders, checksums | [Google Drive folder](https://drive.google.com/drive/folders/12NqUyMwfox4-6DKAnKHYEoPbfgBA8C07) | Anyone, for research use only |
| Models of runs F and H (V13 and V14), vision projector, LoRA adapters, checksums | [Google Drive folder](https://drive.google.com/drive/folders/1Oihcti42nMce3-lQW1PbLq86K2rKmCFv) | Anyone, for research use only |
| Training notebook on Kaggle | [Kaggle notebook](https://www.kaggle.com/code/ahmedjawed/notebookbda2a2b89e) | Invited people only, because its input data has pictures of people |
| Training code | [`training/`](training/) and [docs/REPRODUCE.md](docs/REPRODUCE.md) | Anyone |
| Datasets, licences and citations | [docs/DATASETS.md](docs/DATASETS.md) | Anyone, the datasets are not copied here |

| Model | What it is | Size | Result |
|---|---|---|---|
| **Recommended: 0.8B `08x`** | Average of the LoRA changes of runs H and Q, GGUF Q4_0 for the server in `native/`, own vision projector (`VLM_PROMPT=v5`) | 436 MB and 116 MB | 86.6 on 180 visits, 0.45 s per call |
| **Recommended: 2B check `02s`** | Average of runs J and K, GGUF Q4_0, checks the answers of the 0.8B | 1,071 MB and 365 MB | 87.9 on 180 visits, 2.9 s per call. Both together: 87.3 on the test video, 89.3 in the crowds, mean of four starts |
| VLM, V15 | Average of the LoRA changes of runs H and L, own vision projector (`VLM_PROMPT=v5`). Not in the download folder yet | 464 MB and 116 MB | 84.3 on 180 visits, 86.9 on the test video, 0.77 s per call |
| VLM, run H (V14) | Qwen3.5-0.8B with a LoRA adapter, GGUF Q4_K_M, plus a Q8_0 vision projector (`VLM_PROMPT=v5`) | 464 MB and 116 MB | 82.8 on 180 visits, 81.9 on the test video, 0.77 s per call on a Pi 5 |
| VLM, run F | Same size, head strip cut from the top of the box (`VLM_PROMPT=v4`) | 464 MB | 79.9 on 180 visits, 72.5 on the test video, 0.74 s per call |
| Attribute network | MobileNetV3-small distilled from ResNet-50, no VLM | 8.7 MB | 0.47 s median per person |

Weights are not stored in Git. The training data is for research use only, so the weights are too. Hashes, training details and licence notes for every model, also the older ones, are in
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
used). CPU only, no accelerator. Both model servers together need 3.8 GB of memory.

## Repository layout

| Path | What is there |
|---|---|
| `src/` | Pipeline: gate, tracker, re-id, VLM clients, parser, scheduler, evaluation, dataset tooling |
| `scripts/` | Entry points: video runs, live monitor, dashboard demo, benchmarks, model preparation |
| `native/` | The small model server for the Pi, on top of llama.cpp |
| `training/` | LoRA and distillation training scripts, label builders, the chat template used for serving |
| `notebooks/` | Colab notebooks for LoRA fine-tuning and GGUF conversion |
| `configs/` | Frozen baseline config, optimised experiment configs, deliberately invalid configs used as tests |
| `experiments/` | Experiment ledger: every change is measured against the previous accepted version |
| `manifests/` | Pinned model hashes and the llama.cpp commit and patch the runtime must match |
| `dashboard/` | Live view of the camera, the model calls and the re-id decisions |
| `tests/` | About 900 unit and integration tests, all runnable without a Pi, camera or weights |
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
