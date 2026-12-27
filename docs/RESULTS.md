# Results

All latency numbers are measured on a Raspberry Pi 5 (8 GB, CPU only, 4 threads). Accuracy numbers come from the
test passage described below. Read the limits at the end before quoting anything.

## VLM path, fine-tuned (llama.cpp, Qwen3.5-0.8B LoRA, Q4_K_M, foveated 96x256 input)

Test video: 667.6 s, 32 visits by eight people not used for training or tuning. Scoring takes the first record
per visit and compares it with the official clothing labels. Thresholds are fixed at 0.5 for runs A and B.
The original LoRA used 0.25 for glasses, hat and coat. An earlier version of this page gave it 64.1, which counted
all 34 of its records and not the first record of each of the 32 visits.

| Model | Upper | Lower | Outerwear | Bag | Glasses | Overall |
|---|---|---|---|---|---|---|
| Original LoRA | 43.8 | 34.4 | 90.6 | 90.6 | 68.8 | 65.6 |
| Run A (8 development people) | 50.0 | 56.2 | 96.9 | 100 | 75.0 | 75.6 |
| Run B (11 development people) | 53.1 | 56.2 | 100 | 100 | 90.6 | 80.0 |

| Latency and logging | Run A | Run B |
|---|---|---|
| Visits logged | 32 of 32 | 32 of 32 |
| Duplicate records | 0 | 0 |
| Extra records (a real second man, not in the labels) | 1 | 1 |
| False records | 0 | 0 |
| Model call, mean | 0.979 s | 0.987 s |
| Model call, p95 | 1.017 s | 1.028 s |
| First seen to posted, mean | 1.33 s | 1.34 s |
| First seen to posted, max | 2.24 s | 2.24 s |

Run B draws 2.9 W on average over the video, about 59 J per record. Most of that is the board waiting for people.

### How far to trust the 80.0

- **71.1 on a larger set.** On 180 labelled visits with 28 outfits and four camera views, run B scores 71.1, interval 66
  to 75. See [BENCHMARK.md](BENCHMARK.md).
- **Expect about 74 on a new recording of the same people.** With every box edge moved by up to 5 percent, run B scores 71.9 to 76.9,
  74.3 on average ([EVIDENCE.md](EVIDENCE.md)).
- **76.9 with strict outerwear.** In 5 of the 8 visits with a coat or jacket the model said unknown, which the
  scoring rule accepts.
- **Bags are not really tested.** Nobody in the video has a labelled bag.

### Groups, on the Pi

Run B with `--serial`, first 60 s of each clip. "Before" describes the whole queue in one pause, "after" describes one
person per pause.

| Clip | People | Records before / after | Median before / after | Max before / after |
|---|---|---|---|---|
| 11 minute test video, whole | 32 visits | 33 / 33 | 1.28 / 1.27 s | 2.22 / 2.35 s |
| Classroom, three runs | 4 | 4 / 4 | 3.19 to 3.37 / 3.75 to 3.77 s | 4.13 to 4.31 / 5.02 to 5.06 s |
| Store aisle | 6 | 11 / 10 | 1.24 / 1.24 s | 1.83 / 1.25 s |
| Busy street, three runs | up to 8 in view | 68 to 79 / 57 to 67 | 1.99 to 2.03 / 1.18 to 1.98 s | 4.85 to 5.84 / 4.04 to 4.14 s |

The test video scores 80.0 both ways, with the same 33 answers. Times are first seen to posted.
Nothing was dropped in any run. The store aisle numbers repeated within 0.1 s.

**Correction.** This table used to show the classroom wait falling from 4.15 to 2.64 s. That was wrong. The second run sent
the same four crops to the same server, so its answers came from the prompt cache in 0.43 s and not 0.94 s. With a fresh
server for every run the fix makes a group of four wait about 0.8 s longer, because it reads a frame between people. The
other clips had no cached answers.

On the busy street there are
still far more records than people, so repeats in crowds are reduced and not solved. That clip has no labels, so missed
people are not counted.

## Run H and the looks check, on the Pi (24 December 2026)

One run per row, real time, never throttled. The accuracy counts the first record of each of the 32 visits.

| 11 minute test video | Run F | Run H | Run H with `--looks` |
|---|---|---|---|
| Visits logged | 32 of 32 | 32 of 32 | 32 of 32 |
| Records | 34 | 34 | 34 |
| Overall | 72.5 | 81.9 | 81.9 |
| After the second look | not used | 81.9 | 81.9 |
| Invented details, first record | 14 of 72 | 4 of 72 | 4 of 72 |
| First seen to posted, median / max | 1.10 / 2.14 s | 1.09 / 1.97 s | 1.08 / 2.03 s |
| Model call, mean | 0.78 s | 0.77 s | 0.76 s |
| Board power / energy per record | 2.76 W / 54 J | 2.72 W / 53 J | 2.80 W / 55 J |
| Model server memory, peak | 1,455 MB | 1,455 MB | 1,455 MB |

The two extra records are real second men who are not in the labels. Files were being copied to the board during the first 220 s
of the run F row, so its power is the mean of the last 450 s, and its times are slightly worse than in the earlier run (0.74 s per
call, 1.07 s median).

| Crowded clip | People | Without: logged / repeats | `--looks`: logged / repeats | `--crowd 3`: logged / repeats |
|---|---|---|---|---|
| Door | 24 | 14 / 8 | 20 / 6 | 18 / 6 |
| Corridor | 25 | 13 / 6 | 16 / 3 | 19 / 4 |
| Door, second camera | 24 | 15 / 2 | 17 / 5 | not run |
| Corridor, second camera | 25 | 16 / 4 | 19 / 2 | not run |
| **All** | **98** | **58 / 20** | **72 / 16** | |

`--crowd 3` keeps detecting while the model runs. On the Pi it makes people wait 5 to 6 s and dropped 11 people from the queue, so
`--looks` is the setting for groups. Three joins were made in these clips, two right and one wrong. The hard negative stream (141 s,
nobody in view, lights, shadows and moving objects) gave 0 records.

### Returning people (`--reid`), on the Pi, 24 December

Eight people walk past four times each. 24 of the 32 visits are returns.

| 11 minute test video | `--looks` | `--looks --reid` |
|---|---:|---:|
| Visits logged | 32 of 32 | 32 of 32 |
| Returns recognised / wrong person / described again | not used | 19 / 0 / 5 |
| Model calls, first and second looks | 63 | **27** |
| First seen to record, new person | 1.08 s | 1.11 s |
| First seen to record, returning person | 1.08 s | **0.33 s** |
| Right details, first answer / after the second look | 81.9 / 81.9 | 82.5 / 83.1 |
| Board power, energy per record | 2.80 W, 55 J | 2.58 W, 51 J |

The accuracy gain is one to two answers of 160 and proves nothing. Re-ID saves calls and time.

In the four crowded clips 74 of 98 people were logged with 14 repeats (72 and 16 without `--reid`, within the difference between runs). There
were two matches. One was right. One was wrong: two men in light shirts, likeness 0.81, and the second man got no record.

A match needs a likeness of 0.80 and a lead of 0.05 over the next person. On 180 labelled visits with 134 returns, replayed one by one:

| Rule | Right | Wrong person | Described again |
|---|---:|---:|---:|
| 0.75, the older rule | 107 | 28 | 7 |
| 0.80 | 118 | 5 | 14 |
| **0.80 and a lead of 0.05 (used)** | 114 | **1** | 20 |

A match with the person of the latest record writes no record at all, so since 25 December it needs 0.85. In one crowd run two people had been lost
by such matches at 0.81. With the new limit the 180 visits give 114 right, 0 wrong and 21 described again, and the repeated crowd run had no wrong match.

The rule was chosen on these 180 visits and on the same video, so a new door can give other numbers.

### Motion check (`--motion`), on the Pi, 24 December

| 11 minute test video | `--looks --reid` | `--looks --reid --motion` |
|---|---:|---:|
| Detector runs | 2450 | **625** |
| Visits logged, records | 32 of 32, 34 | 32 of 32, 34 |
| Returns recognised / wrong person | 19 / 0 | 19 / 0 |
| Right details, first answer / after the second look | 82.5 / 83.1 | 82.5 / 83.1 |
| Board power, energy per record | 2.58 W, 51 J | **2.27 W, 45 J** |

One run each. A person who stands still when the program starts is found by the regular check every two seconds.

### Fast answer, then a check by the 2B (`--check-server`), on the Pi, 25 December

Run J is the recipe of run H with Qwen3.5-2B. It is more accurate and needs 1.74 s per call instead of 0.77 s. Alone it is too slow for
groups. With `--check-server` run H answers first, and run J describes the same picture again when nobody is in view. Its answer replaces
the first one, also for people who come back later.

| On the Raspberry Pi 5 | Run H | Run J alone | Run H, checked by run J |
|---|---:|---:|---:|
| 180 labelled visits, single pictures, right details | 82.0 | **85.5** (+3.5, interval 1.8 to 5.4) | the check gives the run J answer |
| 11 minute video, 8 people: first answer / final answer | 82.5 / 83.1 | 82.5 / 82.5 | 81.2 / 82.5 |
| Four crowded clips: people logged of 98 | 69 to 74 | 36 | 70 and 71 (two runs) |
| Crowded clips, right details: first answer / final answer | | | 86.5 / **90.9** and 86.4 / **91.1** |
| First seen to record, new person, video | 1.11 s | 2.08 s | 1.10 s, corrected after 4.7 s |
| Board power on the video | 2.27 W | 2.29 W | 2.40 W |
| Peak memory of the model servers | 1.5 GB | 3.0 GB | 4.4 GB |

- The gain in the crowds is above zero in both runs (intervals by person 0.8 to 8.0 and 1.8 to 7.5), mostly in outerwear. The crowd clothing
  key was drafted with an AI assistant and has not been checked by a second person.
- The 11 minute video shows no gain. It has eight people, and with `--reid` one wrong colour counts for all visits of a person.
- In a crowd nobody is corrected until the view is empty, here after 40 s or more.
- Mixing the probabilities of both models was no better than run J alone (85.1 against 85.5).
- The rules for these tests were written down before the results were read.

### V15: averaged model and group mode (`--group`), on the Pi, 26 December

V15 is the average of two LoRA trainings of the same 0.8B model, half of the change of run H and half of the change of run L. Run L is run H with
the picture encoder trained as well and with doorway light on the repainted people. Size, call time and settings are those of run H.

The 180 visits were answered on a PC with the model files that run on the Pi, everything else is measured on the Pi.

| 180 labelled visits, right details | One picture | With a second look | Against run H, one picture |
|---|---:|---:|---|
| Run H (V14) | 82.5 | 84.4 | |
| Run L | 83.2 | not run | +0.7, interval -1.6 to 2.9 |
| **Average of H and L (V15)** | **84.3** | **86.2** | **+1.8, interval 0.2 to 3.5** |
| Average of runs F, G, H and L | 83.6 | not run | not better than V15 |

`--group` changes what happens from two people in view. Before, the person detector stopped during every model call, about 30 looks in a 23 second
clip, and whoever passed in a pause was never seen. Now it keeps looking, nobody is dropped from the queue, a new person must be seen three times and
not two, and somebody who was lost for a moment is joined at a likeness of 0.74 and not 0.80. The settings were chosen in a simulation of two of the
four clips.

| Raspberry Pi 5, V15, same night | Without `--group` | `--group` |
|---|---:|---:|
| Four crowded clips: people logged of 98 | 73 | **92** |
| Repeats | 17 | **12** |
| Door, corridor (used to choose the settings) | 18 of 24, 17 of 25 | 24 of 24, 21 of 25 |
| Second cameras (not used for that) | 20 of 24, 18 of 25 | 24 of 24, 23 of 25 |
| First seen to record in a crowd, median / 95th percentile | **2.4 / 4.7 s** | 10.6 / 15.9 s |
| Right details in the crowds | 86.9 | 87.8 |
| 11 minute video: visits logged | 32 of 32 | 32 of 32 |
| Returns recognised / wrong person / described again | 19 / 0 / 5 | 19 / 0 / 5 |
| Right details, first answer / after the second look | 86.9 / 86.2 | 86.9 / 86.2 |
| Invented details | 0 of 72 | 0 of 72 |
| First seen to record, new person / returning person | 1.12 / 0.33 s | 1.10 / 0.33 s |
| Board power, energy per record | 2.32 W, 46 J | 2.23 W, 45 J |

- Run H with the same options has 82.5 / 83.1 on the video and 5 invented details of 72.
- The price of `--group` is the wait. In a crowd a record comes after about 11 s and not 2.4 s. A person who is alone is not affected.
- The second cameras show the same people as the first ones from another side, so they are not fully independent.
- In the video one of two men who are not in the labels got no record with `--group`, because he was not seen three times.
- One of three checkable matches of `--reid` in the crowds was wrong in the `--group` run, one of two in the other run.
- `--group` was run three times on the crowded clips (once without and twice with a check model). It gave 92 people and 12 repeats every time. The other
  columns are one run each. The rules for these tests were written down before the results were read.

Tried in the same night and not used: a brightened picture (82.6 against 82.5), the best picture of the whole walk in a crowd (86.7 against 86.8), a second
stored picture in a crowd (87.0 against 86.8), and run N, a model with a shorter prompt (83.4, call 0.08 s shorter, 73 of 98 people logged).

### V15 with a check by a 2B that sees two pictures (`--check-two`), on the Pi, 26 December

The check model is now the average of two 2B trainings, run J (96x192 pictures) and run K (the same with 192x384 pictures), used at 192x384. With
`--check-two` it also sees the picture of the second look. Colours come from the first picture, outerwear, bag, glasses and hat from both.

| 180 labelled visits, right details | One picture | Two pictures |
|---|---:|---:|
| Run J, 1.7 s per picture | 85.5 | **87.9** (+2.5, interval 1.4 to 3.6) |
| Run K, 5.2 s | 86.9 | not run |
| Run M, run J with the picture encoder trained, 1.7 s | 85.1 | not run |
| Average of J and M, 1.7 s | 86.5 | not run |
| **Average of J and K**, 5.1 s | **87.7** (+2.2 over run J, interval -0.1 to 4.3) | not run |
| Average of K and O, 5.1 s | **89.9** (+2.2 over the average of J and K, interval 0.2 to 4.8) | not run |

Run O is run K with the picture encoder trained as well, on three quarters of the pictures.

| Raspberry Pi 5, V15 with `--group` | No check | Check by the average of J and K | Check by run K | Check by the average of K and O |
|---|---:|---:|---:|---:|
| 11 minute video, right details, final | 86.2 | **90.6 and 90.6** (two runs) | 86.2 | 89.4 |
| Visits logged, returns recognised / wrong | 32 of 32, 19 / 0 | 32 of 32, 19 / 0 | 32 of 32, 19 / 0 | 32 of 32, 19 / 0 |
| Crowds, people logged of 98, repeats | 92, 12 | 92, 12 | 92, 12 | 92, 12 |
| Crowds, right details, first answer / after the check | 87.8 | 88.6 / 91.8 (interval of the gain 0.8 to 5.8) | 88.2 / **92.3** (2.0 to 6.4) | 88.2 / 91.2 (0.7 to 5.7) |
| First seen to record, new person on the video | 1.10 s | 1.10 s, corrected after 14.8 s | 1.12 s, corrected after 14.8 s | 1.11 s, corrected after 14.6 s |
| Board power, energy per record on the video | 2.23 W, 45 J | 3.4 to 3.5 W, 70 J | 3.5 W, 70 J | 3.4 W, 68 J |
| Peak memory of the model servers | 1.5 GB | 4.6 GB | 4.6 GB | 4.6 GB |

- **Both runs of the video saw the same frames, so 90.6 is one result and not two. It did not hold with other frames, see the next section.**
- 90.6 percent is 145 of 160 answers, on eight people. The 15 wrong answers in the records are colours of five people, for example a grey shirt called black
  in all four visits. With so few people the value for new people can be several points lower. The 180 visits say 88 percent, and they include these eight.
- Run K got the same test and has 86.2. The difference to 90.6 is the trouser colour of three people, so the lead of the average is not proven on this video.
- The average of K and O is the best 2B on the 180 visits, but not on the Pi. It had to reach 90.6 on the video and 91.8 in the crowds to replace the average
  of J and K, and it has 89.4 and 91.2. So the average of J and K stays the check. On the video the difference is the trousers of one person in three visits.
- With `--reid` a corrected answer is reused when somebody comes back, so one correction can count up to four times.
- Before the test 92.7 in the crowds was asked for, the value of an earlier run with 69 people. 91.8 with 92 people misses it. On the 66 people that both runs
  logged the earlier run has 92.4 and this one 90.6.
- In a crowd nobody gets a second look, so the check sees one picture there, and it comes 90 s after the person (median).

### One run is not enough: four starts of the same videos, on the Pi, 27 December

The system looks at every 8th picture of a video. We started the same videos 0, 2, 4 and 6 pictures later, so that it sees other frames of the same walks.
Right details of the final answers, all runs with `--group`:

| First picture | 0 | +2 | +4 | +6 | Mean |
|---|---:|---:|---:|---:|---:|
| Video, V15 | 86.2 | 88.8 | 83.1 | 88.8 | 86.7 |
| Video, V15 with the check by the average of J and K | 90.6 | 85.6 | 86.9 | 87.5 | 87.7 |
| Crowds, V15 | 87.3 | 86.7 | 86.8 | 84.0 | 86.2 |
| Crowds, V15 with the check by the average of J and K | 91.3 | 89.9 | 90.0 | 89.4 | **90.2** |

- The gain of the check is +0.9 points on the video (95% interval -1.3 to +3.1, 8 people) and **+3.6 in the crowds** (+1.3 to +5.8, 25 people).
  All people together: +2.9 (+1.1 to +4.7). The check helps, but the gain is in the crowds.
  The gains are counted over all answers. The table is the mean of the five details, so its differences are a little different (4.0 in the crowds).
- One and the same system scores between 83.1 and 88.8 on the video, only because other frames are picked. A single run of the video cannot rank two
  setups that are a few points apart. **Every other live score of the video on this page is a single run and has the same limit.**
- Every run logged 32 of 32 visits on the video, and 90 to 92 of 98 people in the crowds.
- An answer "trousers not visible" is left out of the score. Counted as an error, the crowds have 83.2 without and 87.3 with the check.
- The crowd scores at the first start are 0.5 lower than in the table above. They were computed again with rebuilt scoring code, and we did not find the reason.

### Fast answer and 2B check, both on the small server (`native/`), on the Pi, 27 December

The 0.8B is now the average of run H and run Q. The 2B check is the same average of J and K as above, stored as Q4_0. With it, one call takes 2.9 s and
not 5.2 s, and it has 87.9 percent on the 180 visits (87.7 before). We also tried two setups with a new small 2B, the average of run J and run Y (96x192 pictures,
human colour labels in run Y, 0.98 s per call). All runs with `--group`, mean of the four starts from the last section:

| Raspberry Pi 5 | Video, right details | Crowds, right details | Crowds, first record, median / 95th percentile | Gain over V15, all people (95% interval) | Power on the video |
|---|---:|---:|---:|---|---:|
| V15 | 86.7 | 86.2 | 11.0 / 14.8 s | | 2.2 W |
| V15, check by J and K, `llama-server` | 87.7 | 90.2 | 11.2 / 15.2 s | +2.9 (+1.1 to +4.7) | 3.4 W |
| **0.8B of H and Q, check by J and K, `native/`** | 87.3 | 89.3 | **2.2 / 4.0 s** | **+2.4 (+0.6 to +4.3)** | 2.7 W |
| 0.8B of H and Q, check by the small 2B, `native/` | 88.8 | 87.8 | 2.3 / 4.6 s | +1.9 (-0.4 to +4.1) | 2.3 W |
| Small 2B alone, `native/` | 89.7 | 87.8 | 11.8 / 18.3 s | +2.1 (-0.2 to +4.3) | 2.3 W |

- On the video a new person gets a record after 0.80 s with the recommended setup and somebody who comes back after 0.34 s (median, 53 and 80 records of the four starts,
  the slowest 5 percent of new people wait more than 2.3 s).
- **The third row is the recommended setup.** It is proven better than V15 and a person in a crowd gets a record after about 2 s and not 11 s. The corrected answer
  comes after 7.5 s on the video and 54 s in the crowds (median, before 14.6 and 95 s). The two servers need 3.8 GB of memory and not 4.6.
- Between the four setups below V15 no difference in accuracy is proven. The gain of the check by J and K is in the crowds (+3.0, interval +0.9 to +5.3), not on the
  video (+0.6, interval -3.1 to +3.4).
- Every run logged 32 of 32 visits on the video and 90 to 92 of 98 people in the crowds.
- The small 2B has 89.1 percent on the 180 visits. We trained both of its parents again and averaged them in the same way, and got 87.7. So 88.4 is the fair value,
  +1.8 over the 0.8B (interval -0.4 to +4.0). An average beats the mean of its two parents by 2.3 points (interval 1.2 to 3.5). Averaging all four gives 88.1, no more.
- The two models of the recommended setup are in the [download folder](https://drive.google.com/drive/folders/12NqUyMwfox4-6DKAnKHYEoPbfgBA8C07). The small 2B is not released.

Run H on the Pi with other settings, full 11 minute video, `--looks` and second look on, 24 December:

| Setting | Visits | Records | First record, median | Right, first / second look | Power |
|---|---|---|---|---|---|
| Detector threshold 0.35 | 32 of 32 | 34 | 1.08 s | 81.9 / 81.9 | 2.80 W |
| **Detector threshold 0.50 (used)** | 32 of 32 | 34 | 1.08 s | 81.9 / 81.9 | 2.80 W |
| Detector threshold 0.70 | 32 of 32 | 33 | 1.08 s | 81.9 / 81.9 | 2.87 W |
| Detector threshold 0.85 | 32 of 32 | 33 | 1.09 s | 81.2 / 80.6 | 2.78 W |
| 8 frames per second instead of 4 | 32 of 32 | 36 | 0.94 s | 76.9 / 80.6 | 3.14 W |
| Video darkened (gamma 2.2, 55 percent brightness) | 32 of 32 | 34 | 1.09 s | 68.1 / 72.5 | 2.63 W |

In the dark video one of the two extra records is a real repeat of the same man. With 8 frames per second the picture is taken about
0.3 s earlier. The boxes are not smaller, so why the score drops is open.

### Does a larger model correct a smaller one that was taught the same mistakes? (27 December)

The colours of our 20,000 PA-100K training pictures were written by a ResNet-50. Of these labels 65.3 percent (tops) and 74.2 percent (trousers) agree with
human annotators ([UPAR](https://github.com/speckean/upar_dataset)). So we trained four models. Only the size and the source of these colour labels differ:
L (0.8B) and O (2B) with the machine labels, Q (0.8B) and R (2B) with the human labels. Then we trained all four again from another random start.

What happens to the wrong colours of the small model when the large model looks at the same picture? PA-100K test pictures, first and second training:

| Wrong colours of | Large model repeats the mistake, machine labels | Large model repeats the mistake, human labels | Large model is right, machine labels | Large model is right, human labels |
|---|---|---|---|---|
| Small model with machine labels | **72.7, 72.4 %** | 29.2, 30.0 % | 15.5, 15.5 % | **56.0, 56.2 %** |
| Small model with human labels | 45.5, 41.6 % | **68.3, 69.4 %** | **25.7, 31.0 %** | 22.1, 22.1 % |

Pairs with the same label source repeat this many points more mistakes than pairs with different sources (95 percent interval over people):

| Test pictures | First training | Second training |
|---|---|---|
| PA-100K (1,346 and 671 people), fixed as the main test before | **+33.1** (+30.3 to +36.0) | **+35.1** (+30.9 to +39.3) |
| Market-1501 (509 and 293 people) | +2.1 (-0.5 to +4.8) | +4.6 (+1.5 to +7.8) |
| Our own visits (16 people) | +9.5 (+3.3 to +17.7) | +5.1 (+0.6 to +9.9) |

- **A check by a larger model helps most when it learned from other labels.** With the same labels it mostly repeats the mistake.
- **Better labels beat size on PA-100K.** Right colours: 0.8B machine 65.8, 2B machine 67.8, 0.8B human 78.8, 2B human 79.3 percent. On our own visits size matters more: all
  fields 83.0 and 83.2, 88.0 and 88.5, 86.0 and 85.7, 90.2 and 89.8 percent.
- Limits: the human training labels and the PA-100K test labels come from the same annotators, so a part of the large effect there can be their habits. On Market-1501 the
  models hardly differ, because its training labels were the same in all four.
- In the live system the 2B with human labels (R) did not beat the check in use (02s, machine labels): 91.2 against 90.6 percent on the video and 88.5 against 91.3 in the crowds, one run each. So 02s stays.
- The rule was written before the answers were read. The second training used the first 1,000 of the 2,000 public pictures.

### Waiting for a picture that is not cut off (`--edge-wait 2`), on the Pi, 26 December

With a camera close to people, the first picture often shows only part of a person. With `--edge-wait 2` the system
prefers a picture that is not cut at the left, right or top edge. If there is none, it waits up to 2 seconds, or until
the person is gone. A record that is still cut off says so (`cut_off`). Feet out of view do not count as cut.

The rule for accepting this was written before the runs. V15 in group mode, one run each.

**Normal camera distance: nothing changes.** Recorded video 32 of 32 visits and 86.2 percent, crowds 87.8 percent, the
same as without it.

**Close view**, made from the same video by enlarging the middle half of the picture:

| | Without | With `--edge-wait 2` |
|---|---|---|
| Visits found | 32 of 32 | 32 of 32 |
| Records | 34 | 32 |
| Records with a cut picture | 29 | 4 |
| People recognised when they come back | 10 | 13 |
| Wrongly recognised | 0 | 2 |
| Answers right | 69.4 percent | 66.9 percent |
| Time to record, median and 95 percent | 1.09 s, 1.15 s | 1.40 s, 3.23 s |

It gives cleaner records and finds more returning people, but it is slower, made two wrong matches and does not make the
answers better. It is off by default. The close view is an enlarged video, not a second camera, and trousers are
mostly out of view in it, which is why its answers are far lower than at normal distance.

### A faster server for the same models (`native/`), on the Pi, 27 December

`llama-server` reads the text before the picture, the picture and the text after it one after the other. The small server in `native/` reads
them in one pass, reuses the first text, and keeps the weights of the picture encoder in the CPU's fast layout. The model is stored as Q4_0
instead of Q4_K_M. The accuracy rules were written before the runs.

| 180 labelled visits, one picture at a time | `llama-server`, Q4_K_M | `native/`, Q4_0 | Difference in accuracy |
|---|---:|---:|---|
| 0.8B, average of run H and run Q, 96x192 | 86.7 percent, 0.76 s | 86.6 percent, **0.45 s** | -0.1, interval -0.5 to 0.5 |
| 2B, run R, 192x384 | 90.1 percent, 5.17 s | 90.2 percent, **2.93 s** | +0.1, interval -0.6 to 0.8 |

The whole system with the 0.8B, `--group` and up to three looks for each person. The option for three looks brought no gain in accuracy with other frames (86.3 against 86.9 for V15, three new starts). It is in the code and off by default.

| Raspberry Pi 5 | `llama-server` | `native/` |
|---|---:|---:|
| Four crowded clips: first seen to record, median / 95th percentile | 10.4 / 15.8 s | **2.3 / 5.3 s** |
| People logged of 98, repeats | 92, 12 | 92, 12 |
| Right details in the crowds | 87.6 | 88.3 |
| 11 minute video: visits logged | 32 of 32 | 32 of 32 |
| Right details on the video | 91.9 (two runs) | 90.0 (one run) |

- The big gain is in crowds, where people wait in a queue for the model. A person who is alone gets a record after 0.35 s (median) with both servers.
- The video has eight people, so two points there are three answers of 160. The rule allowed two points for the mean of video and crowds, it lost 0.6.
- Run Q and run R are two newer trainings with human colour labels. Their own weights are not released, run Q only as a part of the average with run H.
- A 2B with small pictures (run J) at 0.98 s was tried in place of the 0.8B. It has 85.0 on the video and 88.1 in the crowds, and people wait 10 to 14 s.
  It is not used.
- The 2B of run R with 128x256 pictures takes 1.38 s but falls to 86.7 percent.

## Fast path, no VLM

Counts are records, not people. One person in a group can have several.

| Clip | Median | p95 | Max | Records |
|---|---|---|---|---|
| Test clip, up to 8 people in frame | 0.47 s | 0.55 s | 0.67 s | 27 |
| Store aisle | 0.56 s | 0.61 s | 0.61 s | 11 |
| Classroom | 0.70 s | 0.72 s | 0.72 s | 4 |

Attribute accuracy of the shipped ensemble on Market-1501 test: colour upper 80.3, lower 74.6. On 54
hand-labelled crops: 85.2 upper, 93.0 lower. PA-100K test: glasses present precision 84 percent on 5 percent of
people, bag present 81 percent on 25 percent. Outerwear is always unknown.

## Limits

- **Single runs.** The live score of the video moves by up to six points when other frames of the same video are picked.
- **Sample size.** The test set has eight distinct outfits. The 95 percent interval on any single accuracy is
  about plus or minus 12 points. Runs A and B are not distinguishable beyond that.
- **Labels.** Development labels were produced by the author, not by independent annotators.
- **Target.** The goal was 90 percent. It was not reached. Most errors are colour. In 20 of the 29
  colour mistakes the clothes are grey and the model says white, black or blue. Pink is called red.
- **Distance.** Glasses and hat are unreliable for people shorter than about 70 pixels.
- **The 2B system.** V10, the main system of the project, uses the 2B model and reports 86.3 percent on the same task. Its
  training script stops if a test person is in the labels, and the label file has none, so there is no sign of
  training on them. Its crop size and quantisation were chosen on crops of the same eight people, so the figure may
  be optimistic. It has not been reproduced here.
- **Fast path on other clips.** The store aisle logged 11 people against 7 on a cloud run because a different
  detector splits tracks differently. Whether the extra records are repeats was not checked by eye.
- **Hardware.** No result here was produced with a live camera in a deployed setting.

### More than two looks, on the Pi, 26 and 27 December

`--second-look 0.5 --max-looks 3 --mean-colours` shows the model up to three pictures of a person and averages all answers, colours included.
All runs with `--group`, 11 minute test video, 32 visits of 8 people, no check model. Every run logged 32 of 32 visits.

| 0.8B model | Up to two looks, colours of the first | Up to three looks, all averaged |
|---|---:|---:|
| V15 (runs H and L averaged) | 86.2 | 82.5 |
| Run Q (as run L, with human colour labels) | not run | 81.2 |
| Runs H and Q averaged | 88.8 | **91.9** |

- 91.9 against 86.2 is +5.6 points, 95% interval -1.2 to +13.1 over people. **It did not hold.** We started the same video 2, 4 and 6 frames later:

| First frame | 0 | +2 | +4 | +6 | Mean of the three new runs |
|---|---:|---:|---:|---:|---:|
| Runs H and Q averaged, up to three looks | 91.9 | 85.0 | 86.9 | 86.9 | 86.3 |
| V15, up to two looks | 86.2 | 88.8 | 83.1 | 88.8 | **86.9** |

- The difference is -0.6 points, 95% interval -8.3 to +8.1. More looks are not recommended, the option stays off.
- One and the same system scores 83.1 to 88.8 on this video, only because other frames are picked. A single run cannot rank two setups that are a few points apart.
- The same three looks made V15 worse. A recognised person gets a copy of the first answer, so one wrong colour moves several visits.
- In crowded clips no later look is taken, and nothing changes (87.6 against 87.8).

`--check-gate` checks only the answers that are likely to gain from the 2B model. It runs on the Pi, but its saving has not been measured yet.
