# Evidence

What was run, on which machine, and what came out. Pictures and videos have heads blurred. The model always saw the original pixels.

| Item | Machine | Source |
|---|---|---|
| Accuracy table and visit list below | Raspberry Pi 5, 8 GB, CPU only | 667.6 s ChokePoint test video, 32 visits, 8 people |
| `test_people.png`, `pipeline_steps.png` | same Pi run | same |
| `demo_door`, `demo_store`, `demo_own` videos | cloud CPU, 2 threads | ChokePoint, Intel sample videos, our own recording |
| Box shift test, group clips, `duplicate_fix.png` | cloud CPU, 2 threads | as named |

The videos were recorded with the duplicate fix. Times shown inside the videos are from the cloud CPU. The Pi numbers are in the visit list.

## Every visit of the 11 minute test, on the Pi

Final model (run B), first record of each visit, no visit left out. **Bold** is wrong. 128 of 160 answers match, 80.0 percent.

| Visit | Person | Second | Upper | Lower | Outerwear | Bag | Glasses | Match | VLM s | Seen to posted s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0021 | 17.3 | **black** (label blue) | grey | none | absent | absent | 4/5 | 0.98 | 1.29 |
| 2 | 0024 | 48.3 | **white** (label grey) | black | none | absent | **absent** (label present) | 3/5 | 1.00 | 1.32 |
| 3 | 0025 | 68.3 | multicolour | **white** (label grey) | none | absent | absent | 4/5 | 0.99 | 1.31 |
| 4 | 0022 | 76.3 | black | **black** (label grey) | coat | absent | absent | 4/5 | 0.97 | 1.29 |
| 5 | 0023 | 90.9 | **black** (label grey) | **blue** (label grey) | none | absent | absent | 3/5 | 0.98 | 1.30 |
| 6 | 0026 | 113.3 | **white** (label pink) | blue | unknown (label jacket, counted right) | absent | present | 4/5 | 0.99 | 1.30 |
| 7 | 0027 | 134.7 | **blue** (label grey) | blue | none | absent | present | 4/5 | 0.99 | 1.30 |
| 8 | 0020 | 153.6 | grey | **grey** (label white) | none | absent | present | 4/5 | 1.01 | 1.32 |
| 9 | 0024 | 185.6 | **white** (label grey) | **grey** (label black) | none | absent | present | 3/5 | 1.02 | 1.34 |
| 10 | 0022 | 201.6 | black | **black** (label grey) | unknown (label coat, counted right) | absent | **present** (label absent) | 3/5 | 0.98 | 1.30 |
| 11 | 0021 | 223.5 | blue | **blue** (label grey) | none | absent | absent | 4/5 | 0.96 | 1.27 |
| 12 | 0025 | 241.6 | **black** (label multicolour) | grey | none | absent | absent | 4/5 | 0.99 | 1.30 |
| 13 | 0023 | 266.7 | grey | grey | none | absent | absent | 5/5 | 1.00 | 1.32 |
| 14 | 0026 | 279.5 | **red** (label pink) | blue | unknown (label jacket, counted right) | absent | present | 4/5 | 1.06 | 1.37 |
| 15 | 0027 | 301.9 | grey | blue | none | absent | present | 5/5 | 0.97 | 1.29 |
| 16 | 0020 | 312.5 | grey | **grey** (label white) | none | absent | present | 4/5 | 0.97 | 1.29 |
| 17 | 0021 | 328.5 | blue | **blue** (label grey) | none | absent | absent | 4/5 | 0.96 | 1.28 |
| 18 | 0026 | 339.2 | **red** (label pink) | blue | unknown (label jacket, counted right) | absent | present | 4/5 | 0.99 | 1.30 |
| 19 | 0027 | 369.3 | grey | blue | none | absent | present | 5/5 | 0.97 | 1.28 |
| 20 | 0020 | 378.7 | **white** (label grey) | white | none | absent | present | 4/5 | 1.00 | 1.32 |
| 21 | 0024 | 405.3 | **white** (label grey) | black | none | absent | **absent** (label present) | 3/5 | 0.98 | 1.30 |
| 22 | 0023 | 437.9 | grey | grey | none | absent | absent | 5/5 | 0.96 | 1.30 |
| 23 | 0022 | 453.1 | black | **black** (label grey) | coat | absent | absent | 4/5 | 1.03 | 1.35 |
| 24 | 0025 | 476.5 | multicolour | **white** (label grey) | none | absent | absent | 4/5 | 0.99 | 1.32 |
| 25 | 0021 | 505.3 | blue | **blue** (label grey) | none | absent | absent | 4/5 | 0.99 | 1.31 |
| 26 | 0025 | 537.3 | multicolour | **white** (label grey) | none | absent | absent | 4/5 | 0.98 | 1.31 |
| 27 | 0020 | 564.3 | grey | white | none | absent | present | 5/5 | 0.99 | 1.31 |
| 28 | 0024 | 576.3 | **white** (label grey) | black | none | absent | present | 4/5 | 0.97 | 1.30 |
| 29 | 0023 | 592.5 | **black** (label grey) | grey | none | absent | absent | 4/5 | 0.98 | 1.31 |
| 30 | 0022 | 602.1 | black | **black** (label grey) | coat | absent | absent | 4/5 | 1.01 | 1.34 |
| 31 | 0026 | 631.7 | **red** (label pink) | blue | unknown (label jacket, counted right) | absent | present | 4/5 | 0.98 | 1.31 |
| 32 | 0027 | 640.3 | **blue** (label grey) | blue | none | absent | present | 4/5 | 0.98 | 1.31 |

How to read it:

- **Colour is the weak part.** Upper is right in 17 of 32 visits and lower in 18.
- **Bag is not really tested.** No person in this video has a labelled bag, so 32 of 32 only shows there were no false alarms.
- **Outerwear is generous.** The scoring rule accepts any answer other than none when a coat or jacket is worn. In 5 of those 8 visits the model said unknown. Counting them as wrong gives 123 of 160, 76.9 percent.
- **33 records for 32 visits.** The extra record at second 76 is a second man walking the other way, checked in the frame. He is not in the ground truth. Earlier versions of this page called him a duplicate.

## How stable is the score?

The same 32 visits were cut again from the original dataset frames, once with the Pi's boxes and eight times with every box edge moved by a random amount of up to 5 percent. Same model, cloud CPU.

| Crops | Overall |
|---|---|
| Saved by the Pi run (80.0 on the Pi) | 80.6 |
| Original frames, same boxes | 74.4 |
| Original frames, shifted boxes, eight runs | mean 74.3, lowest 71.9, highest 76.9 |

The answer stayed the same in all nine versions for upper colour in 53 percent of visits, lower colour 50, glasses 44, outerwear 78 and bag 97. So 80.0 is what the Pi measured, and about 74 is the fairer expectation for a new recording of the same people. Taking the most common answer of the nine did not help (74.4).

A full replay of the 11 minute video on the cloud CPU, with a different build of the same detector, logged 32 of 32 visits with 34 records and no false record, and scored 74.4 with the code before and after the duplicate fix. In that replay the first record of visit 4 is the man walking the other way, which costs some of its points.

## Other clips

These have no ground truth labels, so they show behaviour and not accuracy.

| Clip | People | Records | Median seen to posted |
|---|---|---|---|
| `demo_own`, our own recording at an office door | 3 | 3 | 1.07 s |
| `demo_store`, shop aisle, first 45 s | 5 | 7 | 1.22 s |

In our own recording the first man is logged as black, black, glasses present, which is right. The second gets unknown for both colours. The third wears a cream striped shirt and blue jeans and is logged as white and blue.

In the shop aisle two people are logged twice, with the fix. On the first minute of the same clip the old code gives 22 records and the fixed code 9 on the cloud CPU.

**The Pi shows a much smaller gain.** It uses a smaller INT8 detector and logs 11 records before the fix and 10 after, for 6 people. It costs time when four people appear at once: the last of them is posted after about 5.0 s and not 4.15 s, see the correction in [RESULTS.md](RESULTS.md). The 11 minute test video gives the same 33 answers and 80.0 percent with both.

## Reproduce

1. Download ChokePoint P1E S1 to S4 from https://zenodo.org/records/815657 and keep camera C1.
2. Build the test video from `data/manifests/passages_candidates_v1.csv`: people 0020 to 0027, an empty doorway of 5 to 30 s before each visit, `random.Random(0)`.
3. Start llama-server and run `scripts.video_run` as in the README, with `VLM_THR="glasses=0.5,hat=0.5,coat=0.5,bag=0.5"`.
