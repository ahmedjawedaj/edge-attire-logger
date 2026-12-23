# How EdgeLog was built

This is the engineering path from a 13 to 19 second baseline to about one second per person, including what
was tried and dropped. Numbers are measured on a Raspberry Pi 5 (8 GB, CPU only) unless stated.

## 1. Fix the baseline and measure it

The starting point is B0: Qwen3.5-2B in BF16 with an F16 vision projector, full frames, free-form JSON output,
prompt cache off, sampled at a fixed interval. It is frozen by hash so every later change has a fixed parent.
Characterisation showed the queue grows without bound when the model is slower than the arrival rate, and
that image tokens plus decode dominate the cost. A person took 13 to 19 seconds.

## 2. Reduce how often the model is called

- **Person gate.** Detector, tracker and re-identification replace interval sampling. Empty scenes cost nothing.
- **Anti-repeat.** One call per visit, a revisit cooldown, and a track merge for broken tracks
  ([LIVE_PERSON_GATE_V1.md](LIVE_PERSON_GATE_V1.md)).
- **Bounded queue.** Overload is an explicit, counted behaviour instead of a growing backlog.

## 3. Reduce the cost of each call

- **Crop** the person instead of sending the frame. Image tokens drop sharply.
- **Quantise** the decoder to Q4_K_M and the vision projector to Q8_0 (vision below F16 was proven to run).
- **Prompt cache** with a pinned llama.cpp commit and a timing patch that records vision-encode time.
- **Short answers.** Six words instead of JSON.

## 4. Two competing paths

**Fast path, no VLM** ([FAST_PATH.md](FAST_PATH.md)). Detector, tracker and a MobileNetV3-small attribute
network distilled from a ResNet-50 teacher. 0.47 s median per person, colour accuracy about 80 percent upper and
75 percent lower on Market-1501. Glasses are weak from a whole-body crop and outerwear is not predicted. A
zero-shot CLIP teacher was tried first and dropped. Dynamic INT8 broke the attribute network, so FP32 ships.

**VLM path** ([VLM_PATH.md](VLM_PATH.md)). Qwen3.5-0.8B fine-tuned with LoRA (rank 16, alpha 32, language layers
only) to answer in six words. About 0.85 to 1.0 s per call on the Pi. SmolVLM was rejected because its fixed
512 px input made the vision step slower.

## 5. Fine-tuning the VLM path

The first model scored 65.6 percent overall on the test video, mostly because of colour. Three causes were found
and fixed:

1. A crop augmentation cut crops to the upper body but kept the lower colour label, teaching the model to say
   "not visible". The loss is now masked per field.
2. Training crops were cleaner than camera crops. Strong augmentation on development crops was added.
3. Head detail was lost at 96x192. Foveated input stacks a 96x64 head strip above the body crop (24 image
   tokens, 96x256 total).

Training ran on a Kaggle T4 pair in about 55 minutes. Result: 75.6 percent with 8 development people and 80.0
percent with 11. The 90 percent goal was not met. See [RESULTS.md](RESULTS.md) for the table, the latency
figures and the caveats.

## 6. Verification habits that mattered

- Scoring rules and thresholds were fixed before looking at test people.
- Test people never appeared in training or tuning.
- Every claim carries its sample size and interval. With eight distinct outfits the 95 percent interval is
  about plus or minus 12 points, so small differences between runs are not evidence.
- Latency is measured end to end on the Pi, from first seen to posted, not only the model call.
- Failures are kept, not deleted.

## 7. What is next

More labelled colour data, white balance normalisation, and combining the first two or three crops of a visit.
None of these has been tried yet.
