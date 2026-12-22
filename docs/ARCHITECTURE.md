# Architecture

EdgeLog turns a video stream into one structured clothing record per new person. The design goal is a
bounded, predictable time from first seen to posted on an 8 GB Raspberry Pi 5 with no GPU.

## Pipeline

```mermaid
flowchart TB
    subgraph Capture
      CAM[Camera / video file] --> FS[frame_source / video_source]
      FS --> MG[live_motion_gate]
      MG --> FQ[frame_quality]
    end
    subgraph Gate
      FQ --> DET[gate.onnx_detector<br/>YOLO INT8 320]
      DET --> PG[person_gate<br/>tracks, hits, best crop]
      PG --> TM[track_merge<br/>re-found track keeps old id]
      TM --> RID[gate.reid<br/>appearance store, TTL window]
    end
    subgraph Describe
      RID -- new person --> IC[input_crop<br/>body 96x192 + head strip]
      IC --> Q[opt_queue<br/>bounded queue]
      Q --> VC[short_vlm_client]
      VC --> LS[llama-server<br/>Qwen3.5-0.8B LoRA Q4_K_M]
    end
    subgraph Output
      LS --> RP[record_parser + clothing_schema]
      RP --> RS[record_sink<br/>records.jsonl]
      RP --> DB[dashboard]
    end
```

## Components

| Component | Module | Responsibility |
|---|---|---|
| Motion and quality gate | `src/live_motion_gate.py`, `src/frame_quality.py` | Skip empty or blurred frames cheaply |
| Detector | `src/gate/onnx_detector.py` | Person boxes from an INT8 YOLO model at 320 px |
| Tracker and gate | `src/person_gate.py`, `src/gate/tracker.py` | Confirm a person after N hits, keep the best crop, one producer and one consumer |
| Merge | `src/track_merge.py` | A re-found track with the same clothing near where an old one ended keeps the old id |
| Re-identification | `src/gate/reid.py` | Short-lived appearance store so a visitor is logged once per visit |
| Crop | `src/input_crop.py`, `src/vlm_image_prep.py` | Send the person, not the frame. Foveated input stacks the body and a head strip |
| Queue | `src/opt_queue.py`, `src/in_flight_guard.py` | Bounded work, explicit overload behaviour, one call in flight |
| Model client | `src/short_vlm_client.py`, `src/vlm_client.py` | Short six-word answers or the full JSON baseline |
| Parser | `src/record_parser.py`, `src/clothing_schema.py` | Validate and preserve `unknown` and `not_visible` as answers, never repair |
| Sink | `src/record_sink.py`, `src/entry_to_post.py` | Append-only records and per-visit posting |
| Dashboard | `dashboard/` | Camera view, model calls, re-id skip decisions |
| Evaluation | `src/evaluation/`, `src/evaluator.py` | Scoring of records against labelled passages ([policy](SCORING_POLICY.md)) |

## Model interface

The VLM path asks for six single-token words, for example `black grey none yes no no`:
`upper lower outerwear bag glasses hat`. Colours are black, white, grey, brown, red, orange, yellow, green,
blue, purple, pink, multi, plus unknown and not visible. Short answers cut decode time to about 0.4 s and make
the output trivially parseable. Per-field thresholds (0.5 by default, overridable with `VLM_THR`) turn token
probabilities into present or absent.

## Frozen baseline and experiments

`configs/b0_teacher.yaml` is the baseline and is hash-pinned. Changing it is a test failure. Optimised
variants live in `configs/optimized/`, and `configs/invalid/` holds configs that must be rejected. The ledger
in `experiments/ledger.json` records each candidate, its parent, and the keep or discard decision.

## Failure behaviour

- The queue is bounded. Overload drops work visibly and counts it.
- Failed, truncated or unparseable calls stay in the evidence and count as misses.
- A hot or under-voltage Pi stops runs rather than producing misleading timings.
- Host runs are labelled diagnostics. Only Pi runs count as latency evidence.
