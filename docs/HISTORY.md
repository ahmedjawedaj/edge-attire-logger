# Older versions

What the README showed for the versions before the recommended setup of 27 December 2026. The numbers are unchanged. The current ones are in the
[README](../README.md) and in [RESULTS.md](RESULTS.md). Every live score of the 11 minute video here is one run, and one run moves by several points
when other frames of the same video are picked.

## V14 and V15

![Four results of V14 on a Raspberry Pi 5. 32 of 32 visits logged, 81.9 percent of answers match the label, 1.09 s median from first seen to record, 2.7 W board power](images/numbers_v14.png)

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
and not 2.4 s ([details and limits](RESULTS.md)). The picture below and the per-visit pages show V14.

## The eight test people, V14

**Eight people it was tested on.** The first visit of each one. 33 of 40 answers match the label, and the 7 that do not are
marked with a red cross. Label is the right answer, Model is what the Pi wrote:

![Table for each of the eight test people with the label and the answer of the model. Two people have all five answers right, five have one mistake and one has two](media/test_people.png)

Four of the seven are trouser colours, two are shades of a top (pink called red, grey called black) and one is a hoodie that is
not there. The labels were not changed to hide any of them. All 32 visits are in [docs/EVIDENCE.md](EVIDENCE.md).

## All versions on the 11 minute video

| Version | Model | Answers right, 32 visits | First seen to record, median | Power |
|---|---|---|---|---|
| **V15** (average of runs H and L, on `main`), with `--reid --motion --group` | Qwen3.5-0.8B with LoRA | **86.9** | 1.10 s for a new person, 0.33 s for a returning one | 2.23 W |
| V14 (run H) | Qwen3.5-0.8B with LoRA | 81.9 | 1.09 s | 2.72 W |
| V13 (run F) | Qwen3.5-0.8B with LoRA | 72.5 | 1.10 s | 2.76 W |
| **V10**, main system of the project | Qwen3.5-2B with LoRA, code in a separate repository | **86.3** | 2.25 s over all records, 5.3 s when the model is needed | 2.83 W |

The project has two model sizes. V10 uses the 2B model and is the most accurate. This repository holds the extension with the smaller
0.8B model, which answers about five times sooner. V14 is 4 points less accurate on this video, V15 is level with V10, and eight people are too few to
tell 86.9 from 86.3. V10's crop size and quantisation were chosen on crops of
these same eight people, so its figure may be optimistic ([docs/RESULTS.md](RESULTS.md)). In four crowded clips with 98 people, the looks check raised the people logged
from 58 to 72 and cut repeats from 20 to 16.

**More tests of V14 on the Pi, 24 December.** Detector thresholds from 0.35 to 0.85 all log 32 of 32 visits, with 81.2 to 81.9 percent
right at 2.78 to 2.87 W. In a darkened copy of the video all 32 visits are still logged, with 68.1 percent right at first and 72.5 after the second look.
Looking 8 instead of 4 times per second gives a first record after 0.94 s, but only 76.9 percent right, so it is not used.

## Tables by model

Clothing accuracy on **180 labelled visits, 28 outfits and four camera views**, crops cut with the detector the Pi runs:

| Model | Upper | Lower | Outerwear | Bag | Glasses | Overall | Every value counted equally | Pi seconds per call |
|---|---|---|---|---|---|---|---|---|
| Always the commonest answer | 31.7 | 40.0 | 86.7 | 100 | 71.1 | 65.9 | | |
| Run B | 43.1 | 66.2 | 78.2 | 97.9 | 65.9 | 70.7 | 70.2 | 0.93 |
| Run F | 79.7 | 69.7 | 90.8 | 96.8 | 62.3 | 79.9 | 73.6 | 0.74 |
| **Run H** | 80.8 | 69.1 | 92.5 | 99.0 | 72.2 | **82.8** | **77.1** | **0.77** |
| **V15** | 79.1 | 73.5 | 91.0 | 99.3 | 80.4 | **84.7** | **79.4** | **0.77** |

The rows of run H and V15 use two corrected glasses labels
([`glasses_corrections_v1.json`](../data/manifests/clothing/glasses_corrections_v1.json)). With the original labels run H scores 82.6 and V15 84.3,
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
