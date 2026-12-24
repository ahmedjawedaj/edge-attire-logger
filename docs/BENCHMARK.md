# Visit benchmark

The 11 minute test video has 32 visits and eight outfits. That is too few to compare models. This benchmark uses every
ChokePoint visit the team has labelled: **180 visits, 28 outfits, four camera views.** Script:
[`scripts/bench_visits.py`](../scripts/bench_visits.py).

## Result for run B

Percent correct. Nothing was tuned on these visits before this run.

| Visits | Count | Outfits | Upper | Lower | Outerwear | Bag | Glasses | Overall | 95% interval |
|---|---|---|---|---|---|---|---|---|---|
| 11 minute test video | 32 | 8 | 44.1 | 52.8 | 96.9 | 100 | 70.9 | 72.9 | 65 to 79 |
| Portal 1 entering, other people | 24 | 6 | 33.3 | 56.2 | 99.0 | 99.0 | 81.2 | 73.8 | 66 to 84 |
| Portal 1 leaving | 32 | 8 | 35.2 | 78.9 | 93.0 | 97.7 | 51.6 | 71.2 | 63 to 79 |
| Portal 2 entering | 44 | 11 | 51.4 | 72.2 | 59.1 | 99.4 | 73.9 | 71.9 | 65 to 79 |
| Portal 2 leaving | 48 | 12 | 50.6 | 64.6 | 64.6 | 99.0 | 56.2 | 67.6 | 58 to 76 |
| **All new visits** | 148 | 21 | 43.9 | 68.6 | 74.7 | 98.8 | 64.5 | **70.7** | 65 to 76 |
| **All** | 180 | 28 | 44.0 | 65.8 | 78.6 | 99.0 | 65.6 | **71.1** | 66 to 75 |

If "unknown" outerwear counts as wrong when something is worn, the last two rows are 68.5 and 68.6.

The test video scores 80.0 on the Pi and 72.9 here. The model is the same. The crops differ slightly, and
[EVIDENCE.md](EVIDENCE.md) shows that small box changes move this score between 72 and 77.

## Same crops on the Raspberry Pi 5

Run B answered the same 719 crops on the Pi: **71.1 percent** on all visits and 70.9 on the new ones, so the cloud number
holds on the board. The two machines gave the same answer in 96 to 100 percent of cases, depending on the attribute.

One call took 0.93 s on average, 95 percent were under 0.94 s and the slowest was 1.07 s. That is one call after the other
with nothing else running. In the live pipeline the mean is 0.99 s. There was no throttling, the highest temperature read
at the end was 69.7 C, and the whole system used about 1.3 GB of memory.

## How much of this is skill

Labels are not evenly spread, so a dummy that always gives the commonest answer already scores well. `score` prints two
checks for this.

| Run B | New visits | All visits |
|---|---|---|
| Score above | 70.7 | 71.1 |
| Dummy that always gives the commonest answer | 68.9 | 65.9 |
| Run B, every label value counted equally | 72.7 | 70.9 |

- **Bags are not tested here.** Not one of the 180 visits has a bag. The bag column only shows that false alarms are rare.
- **Outerwear has three people who wear any.** One coat, one hoodie, one jacket. Run B notices something on nearly every
  crop of them, but also on 28 percent of the new crops where nothing is worn.
- On the 11 minute test video the dummy scores 65.0 and run B scores 80.0 on the Pi.

## Where it fails

Counts are crops, four per visit, new visits only.

- **Patterned uppers.** The label says multicolour on 192 crops and the model never says it. It answers white (90), red
  (68) or black (31).
- **Grey uppers.** 13 of 64 right, 47 called white.
- **Outerwear.** Hoodies and jackets are never named. The model says "unknown" on 63 of 64, and also on 149 of 528 crops of
  people who wear neither.
- **Glasses.** 149 of 448 missed, 61 of 144 false.
- **Brown trousers.** 30 of 64 right, 29 called white.

## How it works

1. The real person gate runs on the original frames at 4 frames per second, needs two hits, and keeps the better of the
   two crops. The first crop whose box holds the labelled person's eyes is scored.
2. Each visit is run at four start phases, because a camera can catch a person at any moment.
3. Scoring is the same as in [EVALUATION.md](EVALUATION.md). Upper colour is skipped for four labels that say "unknown".
4. The interval resamples whole outfits, not visits, because four visits in the same clothes are not independent.

## Tried without retraining

- **Calibration.** Shifting the answer probabilities per class, set on other people, gave about 3 points. One outerwear
  threshold gave +3.6 on outerwear with an interval of -1.3 to +8.1. Not proven, so not in the code.
- **More looks at the same person.** Averaging the first record with three later crops of the visit, 0.5 to 1.5 s apart,
  gave +2.5 overall with an interval of -0.3 to +5.0. Not proven either, and it costs three more calls per person.

## Later training runs

New visits, percent. Same crops, same scoring.

| Model | Score | Every value counted equally | Upper | Outerwear | Glasses | Pi seconds per call |
|---|---|---|---|---|---|---|
| Run B | 70.7 | 72.7 | 43.9 | 74.7 | 64.5 | 0.93 |
| Run C, adds camera crops of 13 other people | 77.0 | 67.9 | 82.0 | 91.0 | 48.1 | not timed |
| Run D, glasses not taught on those crops | 80.2 | 66.4 | 79.5 | 89.4 | 68.9 | 0.93 |
| Run E, one token for the last four attributes | **81.8** | 67.9 | 82.8 | 89.2 | 73.0 | 0.75 |
| **Run F**, outerwear from Fashionpedia | 81.0 | **78.5** | 83.0 | 91.7 | 61.1 | **0.74** |

Runs D and E look good and were rejected. Both answer "none" for nearly every hoodie and jacket, which scores well because
89 percent of the new visits wear neither. The camera crops contain one hoodie person and two jacket people, so the models
learned the people and not the clothes. Glasses failed the same way in run C.

Run F does not learn outerwear from the camera crops. It uses 9,077 crops from Fashionpedia, where every garment is
labelled. It notices 97 percent of the jackets and 69 percent of the hoodies, with 7 percent false alarms.

**Against run B with the Pi's own detector** (INT8 at 320 pixels, all crops cut again):

| | Run B | Run F | Difference, interval by person |
|---|---|---|---|
| 148 new visits | 70.6 | 80.5 | +9.8 (5.8 to 14.1) |
| All 180 visits | 70.7 | 79.9 | +9.1 (5.6 to 12.8) |
| 11 minute video people, four start moments | 71.2 | 77.2 | +6.0 (-3.4 to 16.5) |
| 11 minute video, one live pass on the Pi | 80.0 | 72.5 | |

On the live pass run F loses on bags (78.1 against 100) and glasses (71.9 against 90.6). Most of the bag errors are one man
with a white cord printed across his shirt.

**On other people.** 450 Fashionpedia validation images, never used in training. They are photos from the same dataset as
the training crops, so expect less on a camera.

| Found / false alarms, percent | Outerwear | Bag | Glasses | Hat |
|---|---|---|---|---|
| Run B | 81 / 28 | 60 / 20 | 36 / 10 | 38 / 2 |
| Run F | 95 / 13 | 75 / 7 | 78 / 3 | 87 / 1 |

On 520 pedestrian crops from PA-100K the two are close: bags 69 / 15 against 72 / 15, glasses 73 / 14 against 73 / 11, hats
41 / 2 against 38 / 0.

## Limits

- **Detector.** Unless a table says otherwise, the crops were cut with the FP32 detector at 640 pixels. The live pipeline
  on the Pi uses the INT8 detector at 320, which changes the scores by less than one point.
- **Labels.** `attributes_suite_agreed41_v1.json` (two annotators agree) plus `attributes_previewer_v1.json` (four keys
  added and two replaced by a team member). The two replaced labels matter: with the original ones the Pi result on the
  test video would be 81.9 and not 80.0.
- **Split.** Twelve of the sixteen people are the official test subjects of `split_v1.json`. The other four are in the
  test video. None were used for training.
- **No longer blind.** The failures above guide the next training run. The people stay out of training, but a later model
  is designed with these errors in mind.
- **Four camera views in one building.** It is not evidence for other places.

## Reproduce

Download ChokePoint P1E, P1L, P2E and P2L from https://zenodo.org/records/815657 with the ground truth archive, unpack each
recording to `frames/<recording>/`, start llama-server as in the README, then:

```bash
python -m scripts.bench_visits crops frames groundtruth yolov8n.onnx out/bench
python -m scripts.bench_visits ask out/bench runB --server http://127.0.0.1:8080
python -m scripts.bench_visits score out/bench runB
```
