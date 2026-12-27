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

![Four results of V14 on a Raspberry Pi 5. 32 of 32 visits logged, 81.9 percent of answers match the label, 1.09 s median from first seen to record, 2.7 W board power](docs/images/numbers_v14.png)

**New on 26 December: V15 and the group mode.** V15 is the average of two trainings of the same small model. Measured on
the Raspberry Pi 5, the 180 visits on a PC with the same model files:

| | V14 | **V15** |
|---|---:|---:|
| Right details, 180 labelled visits | 82.5 | **84.3** |
| Right details, 11 minute video, first answer / after a second look | 82.5 / 83.1 | **86.9 / 86.2** |
| Invented details on the video | 5 of 72 | **0 of 72** |
| Crowded clips, people logged of 98 | 69 to 74 | **92** with `--group`, 73 without |
| Crowded clips, repeats | 14 to 22 | **12** with `--group`, 17 without |
| Model call, new person from first seen to record | 0.77 s, 1.11 s | 0.77 s, 1.10 s |
| Right details on the video with a check by a 2B model (`--check-two`) | 82.5 to 83.8 | 87.7, mean of four starts (85.6 to 90.6) |
| The same video and starts without the check | not run | 86.7 (83.1 to 88.8) |

With `--group` the camera is never ignored while the model runs, so people are not missed. In a crowd their records come later, after about 11 s
and not 2.4 s ([details and limits](docs/RESULTS.md)). The picture below and the per-visit pages show V14.

[Download the models](https://drive.google.com/drive/folders/1Oihcti42nMce3-lQW1PbLq86K2rKmCFv) ·
[Models, training and data](#models-training-and-data) ·
[Every test visit](docs/EVIDENCE.md) ·
[All results](docs/RESULTS.md) ·
[Quick start](#quick-start-any-laptop-no-gpu-no-model-download)

**Eight people it was tested on.** The first visit of each one. 33 of 40 answers match the label, and the 7 that do not are
marked with a red cross. Label is the right answer, Model is what the Pi wrote:

![Table for each of the eight test people with the label and the answer of the model. Two people have all five answers right, five have one mistake and one has two](docs/media/test_people.png)

Four of the seven are trouser colours, two are shades of a top (pink called red, grey called black) and one is a hoodie that is
not there. The labels were not changed to hide any of them. All 32 visits are in [docs/EVIDENCE.md](docs/EVIDENCE.md).

| Version | Model | Answers right, 32 visits | First seen to record, median | Power |
|---|---|---|---|---|
| **V15** (average of runs H and L, on `main`), with `--reid --motion --group` | Qwen3.5-0.8B with LoRA | **86.9** | 1.10 s for a new person, 0.33 s for a returning one | 2.23 W |
| V14 (run H) | Qwen3.5-0.8B with LoRA | 81.9 | 1.09 s | 2.72 W |
| V13 (run F) | Qwen3.5-0.8B with LoRA | 72.5 | 1.10 s | 2.76 W |
| **V10**, main system of the project | Qwen3.5-2B with LoRA, code in a separate repository | **86.3** | 2.25 s over all records, 5.3 s when the model is needed | 2.83 W |

The project has two model sizes. V10 uses the 2B model and is the most accurate. This repository holds the extension with the smaller
0.8B model, which answers about five times sooner. V14 is 4 points less accurate on this video, V15 is level with V10, and eight people are too few to
tell 86.9 from 86.3. V10's crop size and quantisation were chosen on crops of
these same eight people, so its figure may be optimistic ([docs/RESULTS.md](docs/RESULTS.md)). In four crowded clips with 98 people, the looks check raised the people logged
from 58 to 72 and cut repeats from 20 to 16.

**Returning people.** With `--reid`, V14 recognises people who come back and reuses their answer: 19 of 24 returns on the test video, 0 wrong,
a record after 0.33 s instead of about 1.1 s, 27 model calls instead of 63 and 2.58 W ([details](docs/RESULTS.md)). In the crowded clips one of two matches was wrong.

**Motion check.** With `--motion` the person detector runs only when something moves or somebody is in view. On the same video it skips 74 percent of
the detector runs, the records stay the same and the power falls from 2.58 to 2.27 W. `--dashboard` shows the run live in the browser.

**Fast answer, then a check.** With `--check-server` a 2B model checks every answer when nobody is in view. The first record still comes after about
1.1 s. With V15 and `--check-two` the check sees two pictures of a person. One run of the 11 minute video gave 90.6 percent, but that was a lucky start. With the video
started at four different frames the mean is 87.7 with the check and 86.7 without it, so there is no proven gain on the video. In the crowded clips the
check does help: 90.2 percent and not 86.2, mean of the same four starts. With both models on the small server in `native/` a person in a crowd gets a
record after about 2 s and not 11 s, the crowds have 89.3 percent and the power is 2.7 W ([the recommended setup](docs/RESULTS.md)). With `llama-server` the check costs 4.6 GB of memory and 3.4 W, without a check it is 2.2 W. [Download these two models](https://drive.google.com/drive/folders/12NqUyMwfox4-6DKAnKHYEoPbfgBA8C07).

**What a larger model can and cannot correct.** When both models learned from the same machine-made colour labels, the 2B repeats 73 percent of the wrong
colours of the 0.8B and corrects 16 percent. A 2B taught by human labels corrects 56 percent (PA-100K test pictures, repeated with a second training). On our own cameras the
effect is smaller ([details and limits](docs/RESULTS.md)).

**More tests of V14 on the Pi, 24 December.** Detector thresholds from 0.35 to 0.85 all log 32 of 32 visits, with 81.2 to 81.9 percent
right at 2.78 to 2.87 W. In a darkened copy of the video all 32 visits are still logged, with 68.1 percent right at first and 72.5 after the second look.
Looking 8 instead of 4 times per second gives a first record after 0.94 s, but only 76.9 percent right, so it is not used.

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

The demo and this picture were made with run B, which answered in six words. Run H uses the same steps and three tokens.

**Our own recording**, three people at an office door, never used for training:

![Dashboard on our own recording](docs/media/demo_own.gif)

<details>
<summary>A group in a shop aisle, and the fix for logging the same person many times</summary>

Tracking pauses during a model call, so people in a group could be logged again after every pause. Now only one person is
described per pause. The picture below is a cloud replay (22 records before, 9 after). On the Pi the gain on this clip is
small: 11 records before and 10 after, for 6 people. Repeats in groups are not solved yet.

![Dashboard with five people in a shop aisle](docs/media/demo_store.gif)

![Records before and after the fix](docs/media/duplicate_fix.png)

</details>

Heads are blurred in everything published here. The videos were replayed on a cloud CPU, so the times on screen are not
Pi times. All 32 test visits, how stable the score is, and what was run where: [docs/EVIDENCE.md](docs/EVIDENCE.md).
Footage credits: [docs/media/CREDITS.md](docs/media/CREDITS.md).

## Why this is hard

A camera produces 15 to 30 frames per second. The unoptimised 2B parameter vision-language model (16 bit, full frame, thinking on)
needs about 640 seconds for one frame on a Pi 5, and our early quicker version still took 13 to 19 seconds per person. If you send it every frame, the queue grows forever and records arrive long after
the person has left. Edge Attire Logger (EdgeLog in code and docs) makes the model call rare and cheap:

1. a **person gate** (INT8 YOLO detector, tracker, re-identification) decides *when* a description is needed,
2. a **crop** sends only the person to the model, not the full frame,
3. a **0.8B model fine-tuned with LoRA** answers in three tokens instead of free-form JSON,
4. a **quantised GGUF build served by llama.cpp** with a pinned prompt cache keeps one call under a second.

## Results on a Raspberry Pi 5 (8 GB, CPU only)

| Path | Time per new person | Notes |
|---|---|---|
| Unoptimised baseline (Qwen3.5-2B, 16 bit, full frame) | 640 s per frame | the starting point of the project |
| First version of this repository (Qwen3.5-2B) | 13 to 19 s | the starting point here |
| **VLM path** (0.8B LoRA, run H, 96x192 crop plus head strip) | **0.77 s mean, 0.83 s max** per call, 1.09 s median and 1.97 s max from first seen to posted | 32 of 32 visits logged, 0 false records, 2 extra records for real people who are not in the labels, 2.72 W, 53 J per record |
| Fast path (no VLM, distilled attribute network) | 0.47 s median, 0.67 s max | colour accuracy about 80 percent upper, 75 percent lower on Market-1501 |

Clothing accuracy on **180 labelled visits, 28 outfits and four camera views**, crops cut with the detector the Pi runs:

| Model | Upper | Lower | Outerwear | Bag | Glasses | Overall | Every value counted equally | Pi seconds per call |
|---|---|---|---|---|---|---|---|---|
| Always the commonest answer | 31.7 | 40.0 | 86.7 | 100 | 71.1 | 65.9 | | |
| Run B | 43.1 | 66.2 | 78.2 | 97.9 | 65.9 | 70.7 | 70.2 | 0.93 |
| Run F | 79.7 | 69.7 | 90.8 | 96.8 | 62.3 | 79.9 | 73.6 | 0.74 |
| **Run H** | 80.8 | 69.1 | 92.5 | 99.0 | 72.2 | **82.8** | **77.1** | **0.77** |
| **V15** | 79.1 | 73.5 | 91.0 | 99.3 | 80.4 | **84.7** | **79.4** | **0.77** |

The rows of run H and V15 use two corrected glasses labels
([`glasses_corrections_v1.json`](data/manifests/clothing/glasses_corrections_v1.json)). With the original labels run H scores 82.6 and V15 84.3,
and run F scores 80.3 with the corrected ones.

The 11 minute test video, live on the Raspberry Pi 5:

| Model | Overall | Glasses | Upper | Lower | Invented details |
|---|---|---|---|---|---|
| Run B | 80.0 | 90.6 | 53.1 | 56.2 | 1 of 72 |
| Run F | 72.5 | 71.9 | 56.2 | 59.4 | 14 of 72 |
| Run H | 81.9 | 93.8 | 75.0 | 53.1 | 4 of 72 |
| **V15** | **86.9** | 100 | 75.0 | 68.8 | 0 of 72 |

Groups, live on the Raspberry Pi 5, four crowded clips with an answer key (98 people, one run each):

| Setting | People logged | Repeats | Median wait |
|---|---|---|---|
| Without the looks check | 58 | 20 | 1.7 s |
| With the looks check (`--looks`) | 72 | 16 | 2.0 s |
| **V15 with `--looks --reid --group`** | **92** | **12** | 10.6 s |

**Honest limits.**

- The target was 90 percent. The small model alone does not reach it. With the 2B check the crowded clips have 90.2, the video 87.7 (eight people, mean of four starts) and the 180 visits about 88. The lead of run H over run F on the 180 visits is 2.4 points, with a 95
  percent interval of -0.4 to 5.3, so it is likely and not proven.
- The errors on these visits guided the training of runs F, G and H, so their scores are probably a little high.
- The test video has eight people in eight outfits. That is too few to rank models that are close to each other.
- Outerwear is worn by three people, and nobody carries a bag ([docs/BENCHMARK.md](docs/BENCHMARK.md)).
- Trouser colour is the weakest attribute, 69 percent on the test video with V15.
- Errors on the same 180 visits guided the training of run L, so the lead of V15 of 1.8 points (interval 0.2 to 3.5) is probably a little high.
- Groups are much better and not solved. With `--group` 6 of 98 people in the crowded clips got no record and there were 12 repeats.
- Development labels were produced by the author. The crowd answer key was drafted with an AI assistant. No independent
  annotator has checked them.

Glasses and hat are unreliable for people shorter than about 70 pixels. Read [docs/RESULTS.md](docs/RESULTS.md)
before quoting any number.

![Accuracy per model and latency per path on a Raspberry Pi 5](docs/images/results.png)

## The journey: from 13 seconds to one

![Flow chart of the project stages. Baseline 2B model at 13 to 19 s per person, then a person gate with one call per visit, then two branches: a fast path with no VLM at 0.47 s, and a cheaper 2B call at 2.5 s that leads to a 0.8B LoRA model at 0.90 s, six words at 0.97 s, an image-only prompt at 0.85 s, camera-style crops that raise accuracy from 65.6 to 80.0 percent on 32 visits, and the three token answer at 0.74 s that raises accuracy from 70.7 to 79.9 percent on 180 visits, and better labels with a head locator at 0.77 s that reach 82.8 percent](docs/images/journey.png)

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

### Where we are now

- **Working:** one new person is described in about one second on a Raspberry Pi 5, fully on the device. On the
  11 minute test video 32 of 32 visits were logged with no false records.
- **Accuracy:** V15 scores 84.3 percent on 180 labelled visits and 86.9 live on the test video. The 90 percent target
  is reached only in the crowded clips and only with the 2B check (90.2), not on the video and not on the 180 visits. Trouser colour is the weakest attribute.
- **Limits:** one person at a time, because there is one decode slot on four cores. When four people appear at once, the
  last one is posted after about 4.5 s. In crowds `--group` logs 92 of 98 people, about 11 s after they appear, with 12 repeats.
  Glasses and hat are unreliable below about 70 pixels of person height.
- **Second look:** `--second-look 0.5` describes a person again when nobody else is waiting. It added 2.4 points on the 180
  visits and nothing on the live test video, so it is optional and off by default.
- **Next:** a shorter call for groups, and training pictures of half-hidden people.

The full engineering log is in [docs/PROCESS.md](docs/PROCESS.md) and the measurements are in
[docs/VLM_PATH.md](docs/VLM_PATH.md), [docs/FAST_PATH.md](docs/FAST_PATH.md) and [docs/RESULTS.md](docs/RESULTS.md).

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

Run the dashboard from a video with the real detector and a model server:

```bash
python scripts/fetch_yolo_onnx.py                    # exports the detector, needs ultralytics
llama-server -m edgelog-vlm08l-h4.gguf --mmproj mmproj08-q8_0.gguf -t 4 -c 4096 -np 1 \
  -cram 256 -ctxcp 4 --jinja --chat-template-file training/v3.jinja \
  --n-gpu-layers 0 --no-mmproj-offload --reasoning-format none --temp 0.0 --port 8082
export VLM_PROMPT=v5 VLM_FOVEA=1 VLM_HEAD=pose_int8_160.onnx VLM_THR="glasses=0.5,hat=0.5,coat=0.5,bag=0.5"
python -m scripts.video_run clip.mp4 detector.onnx out/run --short --serial --looks osnet_x0_25_msmt17.onnx \
  --second-look 0.5 --hits 2 --fps 4 --max-wait 8 --server http://127.0.0.1:8082
```

Add `--reid osnet_x0_25_msmt17.onnx --motion --group` for people who come back, less power and groups.

`-cram 256 -ctxcp 4` is required. Without it the server grew to 6 GB and was killed after about 120 images.
The model files are in a [public Drive folder](https://drive.google.com/drive/folders/1Oihcti42nMce3-lQW1PbLq86K2rKmCFv), for research use only. See [docs/MODELS.md](docs/MODELS.md) for the list and hashes and [docs/REPRODUCE.md](docs/REPRODUCE.md) for the training and
GGUF build recipe and [docs/PLATFORM_RUNTIME.md](docs/PLATFORM_RUNTIME.md) for Pi, Mac, Linux and Windows setup.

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
| VLM, run B | Six word answer (`VLM_PROMPT=v3`), no Fashionpedia | 464 MB | 70.7 on 180 visits, 80.0 on the test video, 0.93 s per call |
| VLM, run A | Same recipe, fewer development people | 464 MB | 75.6 on the test video |
| Original VLM | Same recipe, public data only | 464 MB | 65.6 on the test video |
| Attribute network | MobileNetV3-small distilled from ResNet-50, no VLM | 8.7 MB | 0.47 s median per person |

Weights are not stored in Git. The training data is for research use only, so the weights are too. Hashes, training details and licence notes for every model are in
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
| `tests/` | About 820 unit and integration tests, all runnable without a Pi, camera or weights |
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
