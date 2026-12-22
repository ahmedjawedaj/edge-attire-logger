# Results

All latency numbers are measured on a Raspberry Pi 5 (8 GB, CPU only, 4 threads). Accuracy numbers come from the
test passage described below. Read the limits at the end before quoting anything.

## VLM path, fine-tuned (llama.cpp, Qwen3.5-0.8B LoRA, Q4_K_M, foveated 96x256 input)

Test video: 667.6 s, 32 visits by eight people not used for training or tuning. Scoring takes the first record
per visit and compares it with the official clothing labels. Thresholds are fixed at 0.5.

| Model | Upper | Lower | Outerwear | Bag | Glasses | Overall |
|---|---|---|---|---|---|---|
| Original LoRA | 41.2 | 32.4 | 88.2 | 91.2 | 67.6 | 64.1 |
| Run A (8 development people) | 50.0 | 56.2 | 96.9 | 100 | 75.0 | 75.6 |
| Run B (11 development people) | 53.1 | 56.2 | 100 | 100 | 90.6 | 80.0 |

| Latency and logging | Run A | Run B |
|---|---|---|
| Visits logged | 32 of 32 | 32 of 32 |
| Duplicate records | 1 | 1 |
| False records | 0 | 0 |
| Model call, mean | 0.979 s | 0.987 s |
| Model call, p95 | about 1.02 s | about 1.02 s |
| First seen to posted, mean | 1.33 s | 1.33 s |
| First seen to posted, max | 2.24 s | 2.24 s |

## Fast path, no VLM

| Clip | Median | p95 | Max | Logged |
|---|---|---|---|---|
| Test clip, up to 8 people in frame | 0.47 s | 0.55 s | 0.67 s | 27 |
| Store aisle | 0.56 s | 0.61 s | 0.61 s | 11 |
| Classroom | 0.70 s | 0.72 s | 0.72 s | 4 |

Attribute accuracy of the shipped ensemble on Market-1501 test: colour upper 80.3, lower 74.6. On 54
hand-labelled crops: 85.2 upper, 93.0 lower. PA-100K test: glasses present precision 84 percent on 5 percent of
people, bag present 81 percent on 25 percent. Outerwear is always unknown.

## Limits

- **Sample size.** The test set has eight distinct outfits. The 95 percent interval on any single accuracy is
  about plus or minus 12 points. Runs A and B are not distinguishable beyond that.
- **Labels.** Development labels were produced by the author, not by independent annotators.
- **Target.** The goal was 90 percent. It was not reached. Remaining errors are colour: grey for white, black or
  blue, and pink for red.
- **Distance.** Glasses and hat are unreliable for people shorter than about 70 pixels.
- **Another published figure.** A different internal model line reports 86.3 percent on the same task. Its
  training data script was not available, so it could be partly in-sample and is not verified here.
- **Fast path on other clips.** The store aisle logged 11 people against 7 on a cloud run because a different
  detector splits tracks differently. Whether the extra records are repeats was not checked by eye.
- **Hardware.** No result here was produced with a live camera in a deployed setting.
