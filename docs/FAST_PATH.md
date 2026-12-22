# Fast path: no VLM per person

The group path logs each person without calling the VLM. A detector, a tracker and a small student
network replace the 13 to 19 s VLM call with a few milliseconds.

## Parts

| Part | How | Cost |
|---|---|---|
| Person detection | YOLOv8n ONNX, INT8 at 320 on the Pi, FP32 640 for accuracy | about 40 ms per frame on the Pi (INT8 320) |
| Tracking | `PersonGate(best_crop=True)`, 3 hits to confirm | negligible |
| Duplicate merge | `MergingGate`: a re-found track with the same clothing near where an old one ended keeps the old id | negligible |
| Upper and lower colour | two-student ensemble (Market-1501 labels), pixel reader `src/fast_colour.py` as fallback | about 3 to 5 ms |
| Glasses and bag | same student network, "unknown" when unsure | included |
| Outerwear | not predicted, always `unknown` | none |

`FastClient` has the same `describe(jpeg)` contract as `VLMClient`, so the parser, sink and dashboard are unchanged.

## Commands

```bash
# one video
python -m scripts.video_run clip.mp4 models/detectors/yolov8n_int8_320.onnx out/run --fast --attrs models/attrs2 --merge --fps 4

# live group camera with the dashboard (5 fps sampling keeps first-seen-to-post under a second)
python -m scripts.live_gate_monitor --group --fast --attrs models/attrs2 --camera --consent-confirmed \
 --max-fps 5 --onnx-model models/detectors/yolov8n_int8_320.onnx

# dashboard from a video, no camera
python -m scripts.dashboard_demo clip.mp4 detector.onnx /tmp/live --attrs models/attrs2
python -m dashboard.app --live-dir /tmp/live --port 8090

# compare gate settings deterministically, with a contact sheet to count people by eye
python -m scripts.track_count clip.mp4 detector.onnx --sheet sheet.jpg

# retrain the hard-label student (about 25 min on 2 CPU cores)
python training/train_attrs2.py --pa-n 30000 --epochs 6
# distilled student: build a single-file notebook script, run it on a GPU (Kaggle T4 took 55 min), download student_kd.pt
python training/build_kaggle_script.py market_attr.json /tmp/kd_single.py
# export the shipped ensemble of both students (put student_kd.pt in /tmp/attr2kd/attrs2.pt, add meta.json beside it)
PYTHONPATH=. python training/finalize_attrs2.py --ckpt /tmp/attr2kd --ens /tmp/attr2 --out models/attrs2
```

`models/` is git-ignored, so `models/attrs2` travels as a separate archive.
Training data: Market-1501 (images from Hugging Face `Lekim89/market1501`, attributes from github.com/vana77/Market-1501_Attribute) and PA-100K (`tuandunghcmut/PA-100K`).

## Latency (measured)

First detection to log post, `hits=3`, `max_wait=1.5`, 4 fps sampling.

On the Pi 5 (4 cores, 8 GB, CPU 36 to 45 C), final build: INT8 320 detector (about 41 to 51 ms), shipped ensemble, merge, back-to-back describe worker, 4 fps, first 60 s of each clip, 0 dropped:

| Clip | Latency median / p95 / max | Logged | Most people in frame |
|---|---|---|---|
| street scene (vtest) | 0.47 / 0.55 / 0.67 s | 27 | 8 |
| store aisle | 0.56 / 0.61 / 0.61 s | 11 | 6 |
| classroom | 0.70 / 0.72 / 0.72 s | 4 | 4 |

Every logged person was posted in under 1 s on the Pi (worst case 0.72 s). The store aisle logged 11 on the Pi against 7 on the cloud run, because the INT8 320 detector and the FP32 640 detector split tracks differently. I did not check by eye whether the extra four are repeats.

Earlier Pi 5 numbers with the first model (pixel colours plus a first student), kept for reference:

| Clip | Detector | Latency median / p95 / max | Logged |
|---|---|---|---|
| CAVIAR corridor | INT8 320 | 0.52 / 0.60 / 0.60 s | 4 |
| store aisle | INT8 320 | 0.55 / 0.59 / 0.59 s | 8 |
| classroom | INT8 320 | 0.62 / 0.77 / 0.77 s | 4 |
| street scene (vtest) | INT8 320 | 0.45 / 0.65 / 0.67 s | 25, 0 dropped |
| street scene (vtest) | FP32 640 | 0.69 / 0.94 / 0.95 s | 29 |

On the cloud CPU (2 cores) with the final ensemble, merge and the back-to-back describe worker, FP32 640 detector (about 70 ms), 4 fps, 60 s per clip:

| Clip | Latency median / p95 / max | Logged | Dropped |
|---|---|---|---|
| street scene (vtest), up to 10 people in frame | 0.47 / 0.57 / 0.67 s | 28 | 0 |
| store aisle | 0.59 / 0.68 / 0.68 s | 7 | 0 |
| classroom (4 to 5 seated people) | 0.69 / 0.91 / 0.91 s | 5 | 0 |

The floor is the confirm step: 3 hits at 4 fps is 0.5 s. Before the worker change, people who appeared in the same frame were described one per frame, so a group of four arriving together lost one (classroom: 4 logged, 1 dropped). The worker now drains the queue back to back (`src/group_replay.py`).

## Accuracy (measured)

* **Colour, Market-1501 test, 1867 upper and 1896 lower labelled crops.** Pixel reader alone 50.3 percent upper and 50.8 lower. Hard-label student 78.3 and 72.8. Distilled student 80.7 and 74.1. Shipped ensemble of both 80.3 and 74.6. Market labels one colour per body half from a fixed list, a colour the list lacks counts as wrong, so these are floors. Test identities are different people from training, but the cameras are the same six.
* **Colour, 54 hand-labelled crops from the online test videos** (`data/colour_eval`, `python -m scripts.colour_eval`, labels assigned by me by eye and lenient, each lists every acceptable colour name): pixel reader 74.1 upper and 88.4 lower, hard-label student with pixel fallback 77.8 and 90.7, shipped ensemble with pixel fallback 85.2 and 93.0. The set is small, a crop is about 2 points, so the Market numbers are the ones to trust.
* **Distillation.** The teacher is a ResNet-50 (ImageNet weights, 256x128 input) trained 10 epochs on Market-1501 train plus 60000 PA-100K images on a Kaggle T4 (`training/kaggle_kd.py`). Teacher alone: Market 83.8 upper and 73.4 lower, PA-100K val glasses accuracy 88.0 and bag 77.8. The MobileNetV3-small student trained 20 epochs on the hard labels plus the specification's soft outputs (temperature 2) reaches 81.1 and 72.1 on a 2706-crop Market subset, glasses 76.2 and bag 71.2. The gain over the hard-label student is about 2 points on colour. The student does not reach the teacher, a small network at 128x64 cannot hold all of it.
* **Glasses and bag, PA-100K test (6000 images), shipped ensemble.**
 * glasses: "present" fires on 5 percent of people at 84 percent precision (base rate 24 percent). "absent" fires on 53 percent at 92 percent precision. The rest is `unknown`.
 * bag: "present" fires on 25 percent at 81 percent precision (base rate 47 percent). "absent" fires on 8 percent at 89 percent precision.
 * long coat and hat are not usable (long coat present 68 percent precision on 1 percent of people, hat 56 percent on 1 percent), so outerwear stays `unknown`.
 * Glasses from a whole-body crop at 128x64 is the weakest attribute. In the classroom clip the man wearing glasses is logged `absent`, and in a side-on street crop a person is logged `present` without visible glasses. A face crop would be needed for reliable glasses, that is not built.
 * PA-100K crops are low resolution. These numbers are on PA-100K, not on our cameras.
* **A zero-shot CLIP teacher was tried first and dropped.** ViT-B/32 got 61 percent upper and 38 percent lower on the 54 crops, and glasses and bag AUC of 0.68 and 0.71 on PA-100K. The supervised ResNet-50 teacher above replaced it.
* **Dynamic INT8 on the student was not used.** In the first version it moved probabilities by 0.48 on average and ran 3 times slower on CPU. The students ship as FP32 (about 2 ms per crop for the pair). The detector is INT8.
* **Duplicate logs.** Counted by eye on contact sheets (`scripts/track_count.py --sheet`). Store aisle: 7 logged for 8 distinct people in the first 60 s, no duplicates. vtest, first 60 s: 28 logged, about 2 to 3 look like repeats of the same person. The merge removes 1 of them at the default setting and wrongly merges none that I could see. An earlier note here said store aisle logged 8 for about 5 people. That was wrong, the clip has 8 or more people.

## Not measured

* A real camera. The user tests that.
* The Pi was measured on the final build (table above) on vtest, store aisle and classroom only. CAVIAR and the FP32 640 detector were not re-run on the final build.
* The 2B VLM on the same clips for the attributes the fast path leaves `unknown`.
* Accuracy on a camera far from Market's (high angle, fisheye, night). The two CAVIAR "Meet" clips are an overhead fisheye view where people are tiny (detector recall 0.02 to 0.08), so they say nothing about a normal camera.

## Test status

`python -m unittest tests.test_fast_colour tests.test_track_merge tests.test_group_live tests.test_group_replay` passes.
`python -m unittest discover -s tests` shows 112 failures and errors (B0 baseline prompt-file hash mismatch in `characterize_pipeline`). The same failures occur on the base commit `d3f88a2`, before this work.
