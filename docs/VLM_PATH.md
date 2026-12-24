# VLM-only path on the Raspberry Pi 5

Goal: describe each new person with a vision language model only (no attribute-model shortcut) and keep the time per person under 1.5 s on the Pi, ideally 1 s.
The fast path in `docs/FAST_PATH.md` stays as a separate option and is not the answer to this goal.

## Model (v2, current)
Qwen3.5-0.8B, LoRA fine-tuned (r 16, alpha 32, language layers only) to answer in six single-token words:
`upper lower outerwear bag glasses hat`, for example `black grey none yes no no`.
Colours: black white grey brown red orange yellow green blue purple pink multi other, plus unk (unknown) and nv (not visible).
Outerwear: none coat hoodie jacket other unk nv. Only none, coat and unk are labelled, so hoodie and jacket are never produced.
bag, glasses, hat: no yes unk.
Training data: Market-1501 train plus 20000 PA-100K crops, 32,936 items, crops at 96x192. Labels come from `training/build_vlm_labels_v2.py` (outerwear and hat added to the v1 labels).
Label counts: outerwear unk 19994, none 12363, coat 579. hat yes 1151, no 31785. bag yes 18030, no 14906. glasses no 22424, unk 6961, yes 3551.
Training script: `training/kaggle_vlm_lora.py` (Kaggle T4, 4117 steps at batch 8, 27 minutes).
Served by llama.cpp `llama-server` as Q4_K_M (529 MB, `edgelog-vlm08c-q4_k_m.gguf`, sha256 3d1d9f8c...7261) with the base `mmproj` (q8_0). Client: `src/short_vlm_client.py`.

Server flags: `-t 4 -c 4096 -np 1 --n-gpu-layers 0 --no-mmproj-offload --reasoning-format none --temp 0.0`.
Request: system prompt `Describe the person. Reply: upper lower outerwear bag glasses hat.`, thinking off, `max_tokens` 10, `cache_prompt` true.
The reply starts with an empty think block, so the client reads the text after the last `</think>`.
`hat` is returned in `response["extra"]["hat"]`. It is not in the shared five-field schema (`src/clothing_schema.py`), adding it is a team decision.

## Held-out accuracy (Kaggle eval, 96x192 v2)
Accuracy on 3000 PA-100K validation crops, with positive recall and precision (accuracy alone hides misses because most crops are negative).
| Attribute | positives | recall | precision |
|---|---|---|---|
| bag | 1867 | 0.82 | 0.88 |
| glasses | 538 | 0.41 | 0.67 |
| coat (outerwear) | 179 | 0.51 | 0.68 |
| hat | 123 | 0.38 | 0.78 |

Market-1501 test (n about 320): upper 0.854, lower 0.746, bag 0.775. PA-100K val bag accuracy 0.82, glasses 0.84. No unparsed answers.
On the 54 hand-labelled Pi crops: upper 45/54, lower 31/43. The v1 model (5 words) got 48/54 and 33/43, so the extra outerwear and hat words cost a little colour accuracy, within noise for this sample size.

Honest reading: bags are good. Glasses and hats are the weak spots. PA-100K crops are small and blurry, and glasses and hats are a few pixels at 96x192, so recall is about 40 percent. The model prefers saying no, so what it flags is mostly right but it misses many.

## Crop size
| Model | Per call on the Pi (fresh images) | Colour on Pi crops |
|---|---|---|
| 0.8B v2, 96x192 | 0.97 s (prompt about 0.55 s, decode about 0.40 s) | 45/54, 31/43 |
| 0.8B v2, 128x256 | 1.18 s | 45/54, 32/43 |
| 0.8B v1, 96x192 | 0.90 s | 48/54, 33/43 |
| 0.8B v1, 64x128 | 0.74 s | 47/54, 30/43 |
| 2B v1, 128x256 | 2.53 s | not rerun |

The bigger crop did not help colour and cost 0.2 s, so 96x192 is the default (`VLM_SIZE`).

## Full pipeline on the Pi 5 (YOLOv8n int8 320, tracker, merge gate, 0.8B v2 at 96x192)
`python -m scripts.video_run clip detector.onnx out/run --short --merge --serial --fps 4` (the defaults are now `--hits 2` and `--max-wait 8`).
| Clip | people logged | dropped | VLM call | first seen to logged, sorted |
|---|---|---|---|---|
| store aisle, 40 s, up to 6 in frame | 8 | 0 | 0.99 s | 1.10, 1.28, 1.29, 1.29, 1.29, 1.29, 1.31, 1.91 |
| classroom, 40 s, 4 in frame | 4 | 0 | 0.97 to 1.04 s | 1.35, 2.33, 3.33, 4.31 |
| vtest, 8 in frame at once | 38 | 0 | 0.97 to 1.35 s | median 3.07, first 9 at or under 1.45, max 7.38 |

What this says:
- One person at a time: 0.97 to 1.0 s for the VLM, and 1.1 to 1.3 s from first seen to logged. That meets the 1.5 s goal (7 of 8 in the store clip).
- A group arriving together is logged one person per VLM call, so the Nth person waits about N seconds. The classroom clip logged 1.35, 2.33, 3.33 and 4.31 s. This is the single decode slot on four CPU cores, not a gate problem.
- Nobody is lost any more. With the old defaults (`--max-wait 1.0`) the classroom clip dropped three of four people as expired.
- `--serial` pauses detection while a VLM job runs, so the detector and the VLM do not fight over the cores. It cut the store median from 1.77 s to 1.47 s with 3 hits.
- `--hits 2` instead of 3 saves about 0.25 s per person.

## Server flags (required)
Run `llama-server` with `-cram 256 -ctxcp 4` as well as `-np 1`. The defaults (`--cache-ram` 8192 MiB, 32 context checkpoints per slot on this hybrid model) grew the server to 6 GB and the kernel killed it after about 120 unique images. With the two flags the server stays at 1.6 GB (flat over 1112 calibration calls).

## Group throughput on one Pi (measured)
| Slots | Per person | Group of 4 finishes at |
|---|---|---|
| `-np 1` | 0.96 s | 0.97, 1.93, 2.9, 3.86 s |
| `-np 2` | 0.91 s | in pairs |
| `-np 4` | 0.75 s | all four at about 3.0 s |

More slots help a group by about 22 percent and make the first person later, so use `-np 1`. Time per call at 96x192: vision encode 139 ms, image tokens 169 ms, remaining prompt 245 ms, decode of 6 to 7 tokens about 392 ms. Vision work is compute bound and does not batch. A group of N therefore costs about N times 0.9 s on this CPU, and only the first person is under 1.5 s. SmolVLM was rejected because its fixed 512 px input makes the vision step slower than Qwen's 72 patches.

## Recall thresholds for glasses, hat, coat (measured on the Pi)
The client asks the server for token probabilities and flips an absent answer to present when P(yes) reaches a threshold. This costs no latency and needs no retraining (`max_tokens` is now 6). Measured on 1112 PA-100K test crops never used in training (glasses 429, hat 216, bag 395, coat 150 positives, 500 random negatives):

| Attribute | AUC | Argmax recall | Threshold 0.25 recall | Threshold 0.15 recall |
|---|---|---|---|---|
| glasses | 0.869 | 0.506 | 0.709 | 0.800 |
| hat | 0.895 | 0.412 | 0.574 | 0.620 |
| coat | 0.960 | 0.447 | 0.687 | 0.787 |
| bag | 0.851 | 0.684 | 0.808 | 0.871 |

Precision at realistic prevalence falls as recall rises (glasses 0.64 at argmax, 0.49 at 0.25, 0.41 at 0.15). Defaults are 0.25 for glasses, hat and coat, and 0.5 for bag. Override with `VLM_THR="glasses=0.15,hat=0.15"` or turn off with `VLM_THR=off`. Hat stays the weakest field.

## v3 model (recommended): `edgelog-vlm08d-h4.gguf`
Same LoRA recipe at 96x192, with three changes: a minimal image-only prompt (no system text, served with `--chat-template-file v3.jinja`), rare positives oversampled in training (hat x3, glasses x1 extra, coat x2), and the tied output head re-quantised to Q4_K (`llama-quantize --token-embedding-type q4_k`, 464 MB, sha256 208cfbd1...7657). Run the server with `-cram 256 -ctxcp 4 -np 1 --jinja --chat-template-file v3.jinja` and the client with `VLM_PROMPT=v3`.

| Measure on the Pi 5 | v2 (`08c`) | v3 (`08d`, small head) |
|---|---|---|
| Time per call (6 tokens) | 0.92 s | 0.85 s |
| Upper / lower colour on 54 hand crops | 45 / 31 of 43 | 45 / 29 of 43 |
| Glasses recall at argmax (371 unseen crops) | 0.48 | 0.55 |
| Hat recall at argmax | 0.34 | 0.52 |
| Coat recall at argmax | 0.37 | 0.69 |
| Bag recall at argmax | 0.66 | 0.61 |
| AUC glasses / hat / coat / bag | 0.870 / 0.874 / 0.954 / 0.843 | 0.861 / 0.838 / 0.962 / 0.859 |

The smaller head alone costs nothing in accuracy (AUC within 0.005 on the same crops) and saves about 35 ms. The shorter prompt saves only about 50 ms, less than the 120 ms expected, because the text tokens around the image are prefilled in small slow batches. The remaining time is six decode steps (about 320 ms), vision encode (139 ms) and image tokens (170 ms). Lower body colour on the 43 labelled crops is two crops worse, which is within noise but not better.

Pipeline with v3 (`--short --merge --serial --hits 2 --fps 4 --max-seconds 40 --max-wait 8`): store aisle 8 logged and 0 dropped (median 1.16 s, max 1.65 s), classroom 4 and 0 (median 2.94 s, max 3.8 s), eight-person clip 44 and 0 (median 1.85 s, max 3.6 s). Colour fields match the v2 runs on store and classroom.

Known weakness: on the eight-person clip people are only about 70 px tall and the model says glasses for 28 of 44 of them (v2 said 18 of 38). That is not believable, glasses cannot be seen at that size. The threshold step is therefore skipped on crops under 100 px tall (`VLM_THR_MIN_H`), but the model's own answer is still unreliable there. Treat glasses and hat as valid only for people close enough to the camera.

## Tried and rejected: colours from the fast path
Sending the fast path's two colour words as the start of the VLM's answer cuts a call from six generated words to four (747 to 667 ms on a cloud CPU) and leaves glasses, bag, hat and coat level on 1112 PA-100K crops. Replayed on the 32 test visits it scored 69.4 against 80.6 for run B alone, with lower colour 28.1 against 59.4. The fast path reads dark blue as black and light trousers as grey under this corridor's light. It is not in the code.

## Pauses and people logged twice
With `--serial`, detection stops while a VLM call runs. Before this change the whole queue was described in one pause, tracks expired after 1 s without a frame, and everybody was logged again. A store clip with about 5 people produced 18 cards.

* One person is described per pause, then a fresh frame is read.
* `PersonGate(max_blind=3)`: someone seen in the latest frame keeps the track through a pause of up to 3 s.
* `MergingGate` compares a new track with the latest look of an old one as well as the first.

Simulated on 8 clips (first 60 s) with calls of 0.75, 0.85 and 1.0 s, against the tracker without pauses. "Missed" counts people seen in at least 6 frames who got no card.

| | Cards | Logged twice | Missed |
|---|---|---|---|
| Before | 435 | 258 | 13 |
| After | 216 | 46 | 22 |

Most of what is left is one crowded street clip (24 logged twice, 17 missed). The matching settings were chosen on these same clips. When several people appear in the same instant the last one waits longer, because a frame is read between people: on the classroom clip in the cloud the longest wait went from 3.5 to 5.9 s in one run and from 3.5 to 2.5 s in another.

On the Pi with run B, the longest classroom wait went from about 4.15 to 5.0 s, the store aisle from 11 to 10 records for 6 people, and the 11 minute test video gave the same 33 answers. So the simulated drop in repeats does not carry over fully: the Pi uses the INT8 detector at 320 pixels, which loses people more often. On the crowded street clip, three runs gave 68 to 79 records before and 57 to 67 after, and the longest wait went from about 5.5 to 4.1 s. Missed people were not counted there.

## Open items
- Group throughput is bounded by the CPU: a group of N costs about N times 0.85 s, so only the first person is under 1.5 s. Ideas still open: a smaller crop for people far from the camera, and marking glasses and hat as unknown below a minimum crop height.
- Outerwear has only 579 coat labels. Hoodie and jacket have no labels, so they are never output.

## Changes made on the Pi
`pip install` of `opencv-python-headless` and `onnxruntime` (system python, `--break-system-packages`). Files in `~/models`: `edgelog-vlm08c-q4_k_m.gguf` (current), `edgelog-vlm08b-q4_k_m.gguf` (v2 at 128x256), `edgelog-vlm08-q4_k_m.gguf` (v1), `base08-q4_k_m.gguf`, `mmproj08-q8_0.gguf`, `edgelog-vlm-q4_k_m.gguf` (2B).
