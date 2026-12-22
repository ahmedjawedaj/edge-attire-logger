# Experimental group replay

Run from the repository root with NumPy, OpenCV and ONNX Runtime installed.
Use an existing local llama-server with Qwen3.5-2B and its vision projector.
The replay manifest has stream_id, fps and frames with t (seconds) and path (relative JPEG).
Use a new, private output directory for each run. It contains identifiable crops.

```
python -m src.group_replay manifest.json frames yolov8n_int8_320.onnx out/run01 q4_k_m --max-wait 100
python -m scripts.group_stress yolov8n.onnx clips/*.mpg
python -m unittest tests.test_group_replay
```

The first command uses the baseline ReplaySource at 1×, an independent bounded
scheduler, the existing ONNX detector, cached system prompt, VLMClient and
RecordSink. B0 remains unchanged. Each high-confidence detection can start
a separate motion track. A second observation confirms it. Weaker boxes
can maintain tracks. The queue holds eight waiting crops and evicts the
oldest on overflow. The waiting deadline runs from first detection and
defaults to 10 seconds. It does not cancel active requests. Dispatch is
polled at frame boundaries and while draining. Each track gets at most
one attempt, without clothing identity merging. A returning person after
expiry can trigger again. Overlapping boxes can still merge at NMS or swap
tracks. Invalid or multiple descriptions for one crop are retained in
responses but excluded from records. This checks structure, not truth.

Join events.jsonl and jobs.jsonl to records.jsonl by job_id. The detector
timer includes JPEG read, decoding and crop encoding. The tracker timer
includes the queue update. First detection is later than or equal to physical
entry, so first_seen_to_post_s is a proxy. Raw source timestamps are retained.

## Pi 5 smoke test

The existing combined_P1E_S1_C1_3passages.mp4 was sampled every fifth frame
at 6 fps, 43 JPEGs replayed at 1×. YOLOv8n INT8 320 with the empty mock VLM
yielded 3 candidates and no records. Median and nearest-rank p95 detector
times were 41.35 and 50.00 ms, tracker times 0.053 and 0.073 ms.
With Qwen3.5-2B Q4_K_M, Q8_0 projector, 3 threads, 2048 context, 1 slot,
temperature 0, thinking disabled and max wait 100 seconds, all three
produced schema-valid records. Neither run dropped source frames.
Peak sampled CPU temperature during real replay was 64.45 °C.

| Confirmation video time (s) | VLM call (s) | First detection to post (s) |
|---:|---:|---:|
| 0.500 | 19.360 | 19.569 |
| 2.333 | 13.558 | 31.295 |
| 5.000 | 13.178 | 41.807 |

The queue grows during this burst. The 1-second goal remains unmet.

## Host CAVIAR stress test

The second command expects same-stem XML annotations. Every fifth frame at
25 fps is processed offline. Greedy one-to-one matching uses IoU ≥ 0.5.
A complete group frame matches every annotated object on a frame with at
least two. ID coverage counts sampled XML IDs matched by a candidate on
its confirmation frame. It does not measure continuity or attribute quality.

| Clip | Detector | Matched boxes | Complete group frames | Covered IDs |
|---|---|---:|---:|---:|
| EnterExitCrossingPaths1cor | INT8 320 | 212/278 | 18/77 | 4/5 |
| Meet_Crowd | INT8 320 | 0/234 | 0/63 | 0/4 |
| Meet_Split_3rdGuy | INT8 320 | 0/348 | 0/131 | 0/5 |
| EnterExitCrossingPaths1cor | 640 | 255/278 | 55/77 | 4/5 |
| Meet_Crowd | 640 | 7/234 | 0/63 | 1/4 |
| Meet_Split_3rdGuy | 640 | 7/348 | 0/131 | 0/5 |

Small overhead subjects remain a major failure mode. No detector settings
were tuned on the clips. There were no clothing labels or VLM calls here.

### Confidence sweep on the same sampled frames

These thresholds filter detections after NMS. The initial track threshold
stays at 0.65. Precision is undefined when there are no detections. The
last two columns count missed boxes among those shorter than 64 source pixels
and among those overlapping another XML box by at least 0.1 IoU. Overlap
is a proxy for possible occlusion. The categories can intersect. Comparing
these exports changes both resolution and quantization.

| Clip | Input | Score | Precision | Recall | Complete groups | Short misses | Overlap misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| EnterExitCrossingPaths1cor | 320 | 0.15 | 98.7% | 83.1% | 34/77 | 34/126 | 5/28 |
| EnterExitCrossingPaths1cor | 320 | 0.35 | 100.0% | 76.3% | 18/77 | 53/126 | 5/28 |
| EnterExitCrossingPaths1cor | 320 | 0.60 | 100.0% | 72.7% | 10/77 | 60/126 | 7/28 |
| Meet_Crowd | 320 | 0.15 | 66.7% | 1.7% | 0/63 | 230/234 | 113/113 |
| Meet_Crowd | 320 | 0.35 | — | 0.0% | 0/63 | 234/234 | 113/113 |
| Meet_Crowd | 320 | 0.60 | — | 0.0% | 0/63 | 234/234 | 113/113 |
| Meet_Split_3rdGuy | 320 | 0.15 | 33.3% | 0.6% | 0/131 | 346/348 | 30/30 |
| Meet_Split_3rdGuy | 320 | 0.35 | — | 0.0% | 0/131 | 348/348 | 30/30 |
| Meet_Split_3rdGuy | 320 | 0.60 | — | 0.0% | 0/131 | 348/348 | 30/30 |
| EnterExitCrossingPaths1cor | 640 | 0.15 | 76.3% | 92.4% | 57/77 | 11/126 | 4/28 |
| EnterExitCrossingPaths1cor | 640 | 0.35 | 86.4% | 91.7% | 55/77 | 12/126 | 4/28 |
| EnterExitCrossingPaths1cor | 640 | 0.60 | 100.0% | 87.4% | 46/77 | 21/126 | 5/28 |
| Meet_Crowd | 640 | 0.15 | 47.4% | 7.7% | 0/63 | 216/234 | 108/113 |
| Meet_Crowd | 640 | 0.35 | 43.8% | 3.0% | 0/63 | 227/234 | 113/113 |
| Meet_Crowd | 640 | 0.60 | 50.0% | 0.4% | 0/63 | 233/234 | 113/113 |
| Meet_Split_3rdGuy | 640 | 0.15 | 24.7% | 5.2% | 0/131 | 330/348 | 23/30 |
| Meet_Split_3rdGuy | 640 | 0.35 | 50.0% | 2.0% | 0/131 | 341/348 | 29/30 |
| Meet_Split_3rdGuy | 640 | 0.60 | 100.0% | 0.3% | 0/131 | 347/348 | 30/30 |

All 582 sampled annotations across the two Meet clips were under 64 pixels
tall. Even at 640 and 0.15, no group frame there had full coverage.
In the corridor, lowering the 640 threshold from 0.35 to 0.15 gained two
complete group frames at the cost of 10.1 percentage points of precision.
These are exploratory comparisons. No production defaults were changed.

Detector SHA-256 values for reproduction

- yolov8n_int8_320.onnx — 3a1b158b1c4e9c9aa038c37321e3c85ef394d61b962239b22b7530cbf36ca8c9
- yolov8n.onnx — 65158dad735be799c2466fa15e260c09558080bd530b42a8d0c3d1b419afd8b5

## Live and replay dashboard

Start the local dashboard and an explicitly selected group source from the
repository root. Keep the output private. It contains camera images and
model responses. The default localhost dashboard reads results/live_dashboard.
Use --live-dir on the dashboard and --out on the monitor for a separate run.

```
python dashboard/app.py --port 8090
python scripts/live_gate_monitor.py --group --camera --consent-confirmed --onnx-model models/detectors/yolov8n_int8_320.onnx --vlm-url http://127.0.0.1:8080 --vlm-timeout 90 --vlm-max-tokens 128
```

Camera mode uses the latest image from the independent capture thread.
Only confirm consent after obtaining it. The dashboard stream shows
sampled annotated frames. IDs refer to tracks during one run. The
group path bypasses legacy clothing-signature merging, diagnostic fallback,
inbox uploads and Re-ID. It requires the specified detector to load.
The recent list shows the latest 20 updated tracks and up to 2048 characters
of raw text. Full evidence is under group_runs by session. The queue deadline
includes confirmation time. Displayed queue delay starts when the job
enters the queue. Time to post starts with the first detection.

To test without a camera, use a manifest with JPEGs relative to its folder.
The mock supplies unknown values. Replace --mock with --vlm-url and a local
server address for real inference.

```
python scripts/live_gate_monitor.py --group --replay-manifest sample/manifest.json --onnx-model models/detectors/yolov8n_int8_320.onnx --mock
```

A separate Pi 5 smoke test of this command on the three-passage manifest at
1× with the 320 INT8 detector produced three mock records in 43 frames,
zero queue drops and zero source losses. This checks the dashboard data path.
It does not test a physical camera or VLM accuracy.

## Experimental model comparison

On the same three-passage replay with the same detector, the Qwen3.5-0.8B
Q4_0 decoder and Q8 projector used 6.763, 3.588 and 3.590 seconds per VLM
call. First detection to post took 6.972, 8.728 and 9.649 seconds. All three
records passed the schema. All three predicted white upper and white lower
clothing, inconsistent with visible colours. On the two passages with
diagnostic reference colours (0016 and 0019), the 2B version also missed
the colour pairs. These observations do not establish a test-set accuracy
rate. The smaller model was not promoted.

The same three passages with the Task8 LoRA 2B Q4_K_M decoder and Q8
projector took 15.753, 9.713 and 9.618 seconds per VLM call. First detection
to post took 15.962, 23.840 and 30.791 seconds. Predictions were pink/blue,
blue/blue and white/grey. The lower colours improved on passages 1 and 3
relative to plain 2B, but both multicolour tops were still missed. This
small diagnostic sample supports further evaluation only.
