# Evidence

What was run, on which machine, and what came out. Pictures and videos have heads blurred. The model always saw the original pixels.

| Item | Machine | Source |
|---|---|---|
| Accuracy table and visit list below | Raspberry Pi 5, 8 GB, CPU only | 667.6 s ChokePoint test video, 32 visits, 8 people |
| `people_v14.jpg`, `test_people.png` | same Pi run | same |
| `pipeline_steps.png` | Raspberry Pi 5, run B | same video, run of 23 December 2026 |
| `demo_door`, `demo_store`, `demo_own` videos | cloud CPU, 2 threads | ChokePoint, Intel sample videos, our own recording |
| Box shift test, group clips, `duplicate_fix.png` | cloud CPU, 2 threads | as named |

The videos were recorded with the duplicate fix. Times shown inside the videos are from the cloud CPU. The Pi numbers are in the visit list.

## Every visit of the 11 minute test, on the Pi

Run H, the model on `main`, 24 December 2026. First record of each visit, no visit left out. **Bold** is wrong. 131 of 160
answers match, 81.9 percent.

| Visit | Person | Second | Upper | Lower | Outerwear | Bag | Glasses | Match | VLM s | Seen to posted s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0021 | 17.3 | blue | grey | none | absent | absent | 5/5 | 0.79 | 1.12 |
| 2 | 0024 | 48.3 | grey | black | none | absent | present | 5/5 | 0.76 | 1.09 |
| 3 | 0025 | 68.3 | multicolour | **white** (label grey) | none | absent | absent | 4/5 | 0.76 | 1.09 |
| 4 | 0022 | 76.3 | black | **black** (label grey) | coat | absent | absent | 4/5 | 0.77 | 1.09 |
| 5 | 0023 | 90.9 | **black** (label grey) | grey | **hoodie** (label none) | absent | absent | 3/5 | 0.77 | 1.10 |
| 6 | 0026 | 113.3 | **red** (label pink) | blue | jacket | absent | present | 4/5 | 0.77 | 1.09 |
| 7 | 0027 | 134.7 | grey | **not visible** (label blue) | none | absent | present | 4/5 | 0.76 | 1.09 |
| 8 | 0020 | 153.6 | grey | **grey** (label white) | none | absent | present | 4/5 | 0.77 | 1.09 |
| 9 | 0024 | 185.6 | grey | black | none | absent | present | 5/5 | 0.76 | 1.08 |
| 10 | 0022 | 201.6 | black | **black** (label grey) | coat | absent | absent | 4/5 | 0.76 | 1.07 |
| 11 | 0021 | 223.5 | blue | grey | none | absent | absent | 5/5 | 0.78 | 1.09 |
| 12 | 0025 | 241.6 | multicolour | **white** (label grey) | none | absent | absent | 4/5 | 0.76 | 1.08 |
| 13 | 0023 | 266.7 | **black** (label grey) | grey | none | absent | absent | 4/5 | 0.76 | 1.08 |
| 14 | 0026 | 279.5 | **red** (label pink) | blue | coat (label jacket, counted right) | absent | present | 4/5 | 0.79 | 1.11 |
| 15 | 0027 | 301.9 | grey | blue | none | absent | **absent** (label present) | 4/5 | 0.77 | 1.08 |
| 16 | 0020 | 312.5 | grey | **grey** (label white) | none | absent | present | 4/5 | 0.78 | 1.10 |
| 17 | 0021 | 328.5 | blue | **brown** (label grey) | **hoodie** (label none) | absent | absent | 3/5 | 0.77 | 1.10 |
| 18 | 0026 | 339.2 | **red** (label pink) | blue | coat (label jacket, counted right) | absent | present | 4/5 | 0.79 | 1.11 |
| 19 | 0027 | 369.3 | grey | **not visible** (label blue) | none | absent | present | 4/5 | 0.76 | 1.08 |
| 20 | 0020 | 378.7 | grey | **grey** (label white) | **hoodie** (label none) | absent | **absent** (label present) | 2/5 | 0.79 | 1.11 |
| 21 | 0024 | 405.3 | grey | black | none | absent | present | 5/5 | 0.76 | 1.08 |
| 22 | 0023 | 437.9 | **black** (label grey) | grey | none | absent | absent | 4/5 | 0.77 | 1.10 |
| 23 | 0022 | 453.1 | black | **black** (label grey) | coat | absent | absent | 4/5 | 0.76 | 1.08 |
| 24 | 0025 | 476.5 | multicolour | **white** (label grey) | none | absent | absent | 4/5 | 0.77 | 1.10 |
| 25 | 0021 | 505.3 | blue | grey | none | absent | absent | 5/5 | 0.77 | 1.09 |
| 26 | 0025 | 537.3 | multicolour | **white** (label grey) | none | absent | absent | 4/5 | 0.78 | 1.10 |
| 27 | 0020 | 564.3 | grey | **grey** (label white) | none | absent | present | 4/5 | 0.76 | 1.08 |
| 28 | 0024 | 576.3 | grey | black | none | absent | present | 5/5 | 0.76 | 1.08 |
| 29 | 0023 | 592.5 | **black** (label grey) | grey | **hoodie** (label none) | absent | absent | 3/5 | 0.76 | 1.08 |
| 30 | 0022 | 602.1 | black | **not visible** (label grey) | coat | absent | absent | 4/5 | 0.76 | 1.07 |
| 31 | 0026 | 631.7 | **red** (label pink) | blue | coat (label jacket, counted right) | absent | present | 4/5 | 0.83 | 1.15 |
| 32 | 0027 | 640.3 | grey | blue | none | absent | present | 5/5 | 0.76 | 1.07 |

How to read it:

- **Colour is the weak part.** Upper is right in 24 of 32 visits and lower in 17. 16 of the 29 misses are four pairs of close
  colour names that repeat on every visit: pink and red (0026), grey and black (0023), white and grey (0020 and 0025). The labels
  were not changed.
- **Bag is not really tested.** No person in this video has a labelled bag, so 32 of 32 only shows there were no false alarms.
- **Outerwear is generous.** The scoring rule accepts any answer other than none when a coat or jacket is worn. In 3 of those 8 visits the model named another garment. Counting them as wrong gives 128 of 160, 80.0 percent.
- **34 records for 32 visits.** The extra records at seconds 76 and 303 are two second men, checked in the frames. They are not in the ground truth. Earlier versions of this page called the first one a duplicate and showed the visits of run B.

## How stable is the score?

This test was made with run B and was not repeated for run H. The same 32 visits were cut again from the original dataset frames, once with the Pi's boxes and eight times with every box edge moved by a random amount of up to 5 percent. Same model, cloud CPU.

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
