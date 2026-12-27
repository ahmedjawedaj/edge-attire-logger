# Reproducing the models

Weights are not stored in this repository. This page lists the steps that produced the shipped VLM path.
Hashes of the prepared artifacts are pinned in `manifests/`.

## 1. Runtime

```bash
python scripts/build_llama.py --backend cpu --targets llama-server --jobs 4
```

This builds llama.cpp at the pinned commit with the small timing patch from `patches/llama.cpp`.
The identity check is part of CI (`runtime-build.yml`).

## 2. Base models

```bash
bash scripts/prepare_models.sh --dry-run     # shows the plan
bash scripts/prepare_models.sh               # downloads, converts and verifies
```

The base is Qwen3.5 (0.8B for the fast VLM path, 2B for the baseline). The decoder is quantised to Q4_K_M and
the vision projector to Q8_0.

## 3. LoRA fine-tune of the 0.8B model

Training needs a GPU, a Kaggle T4 pair was used (about 55 minutes).

```bash
python training/build_vlm_labels_v2.py        # builds the short-answer label set from the datasets in DATASETS.md
python training/build_vlm_script.py           # writes the Kaggle training script
```

Run F adds one notebook cell, [`training/kaggle_run_f_cell.py`](../training/kaggle_run_f_cell.py), between the output of
`build_vlm_script.py` and `main()`. It adds the Fashionpedia crops and the three token answer, and trains in about 48
minutes. Set `VLM_PROMPT=v4` when serving it.

Run H uses [`training/kaggle_run_g_cell.py`](../training/kaggle_run_g_cell.py) and then
[`training/kaggle_run_h_cell.py`](../training/kaggle_run_h_cell.py) in the same place. It needs `pose_int8_160.onnx`, CelebA and
ATR, and trains in about 61 minutes. Set `VLM_PROMPT=v5` and `VLM_HEAD=pose_int8_160.onnx` when serving it.

V15 is the average of run H and run L. Run L adds [`training/kaggle_run_l_cell.py`](../training/kaggle_run_l_cell.py) after the cell of run H.
Then merge both adapters half and half and convert the result, language part and projector. V15 needs its own projector.

```bash
python training/average_adapters.py Qwen3.5-0.8B merged adapter08l adapter08n
```

Settings of runs A to H: rank 16, alpha 32, language layers only, six single-word outputs (runs A and B), per-field loss masking, strong
crop augmentation, foveated 96x256 input. The notebooks in `notebooks/` convert the adapter and merge it into
a GGUF.

## 4. Serving

```bash
llama-server -m edgelog-vlm.gguf --mmproj mmproj-q8_0.gguf -t 4 -c 4096 -np 1 \
  -cram 256 -ctxcp 4 --jinja --chat-template-file training/v3.jinja \
  --n-gpu-layers 0 --no-mmproj-offload --reasoning-format none --temp 0.0 --port 8082
```

### Faster: the small server in `native/` (optional, CPU only)

It answers the same calls as `llama-server`, but only for the three token models (run F and later) with one picture per call. It reads the
picture and the text around it in one pass, reads the text before the picture only once, and keeps the picture encoder in the CPU's fast
layout. It listens on 127.0.0.1 only. It needs llama.cpp built at the pinned commit (step 1), with its shared libraries.

```bash
bash native/build_server.sh  third_party/llama.cpp ./edge_vlm_server
bash native/build_encoder.sh third_party/llama.cpp ./fast_encoder      # a private libmtmd, the llama.cpp build is not touched
llama-quantize --token-embedding-type q4_k merged-bf16.gguf edgelog-vlm-Q4_0.gguf Q4_0
LD_LIBRARY_PATH=./fast_encoder ./edge_vlm_server edgelog-vlm-Q4_0.gguf mmproj-q8_0.gguf 8082 4
```

Q4_0 is the format that the Pi's processor reads fastest. Make it from the full model, not from the Q4_K_M file. Then start
`scripts/video_run.py` (video file or live camera) as before with `--server http://127.0.0.1:8082`. Results are in [RESULTS](RESULTS.md).

The recommended setup runs two of these servers, the 0.8B on port 8082 and the 2B check on port 8083 (3.8 GB of memory together).
The four files are in the [download folder](https://drive.google.com/drive/folders/12NqUyMwfox4-6DKAnKHYEoPbfgBA8C07):

```bash
LD_LIBRARY_PATH=./fast_encoder ./edge_vlm_server edgelog-vlm08x-Q4_0.gguf mmproj08x-q8_0.gguf 8082 4 &
LD_LIBRARY_PATH=./fast_encoder ./edge_vlm_server edgelog-vlm02s-Q4_0.gguf mmproj-qwen3.5-2b-q8_0.gguf 8083 4 &
```

Then add `--group --second-look 0.5 --check-server http://127.0.0.1:8083 --check-size 192x384 --check-two`.

## 5. Fast path (optional)

```bash
python training/train_attrs2.py && python training/eval_student.py
```

Distils a ResNet-50 teacher into MobileNetV3-small. See [FAST_PATH.md](FAST_PATH.md).

## Live camera

Start the model server first (terminal 1), then the camera (terminal 2). Everybody in view must have agreed, because pictures are saved
in the output folder. Ctrl+C ends the run and prints a summary.

```bash
llama-server -m edgelog-vlm08s-h4.gguf --mmproj mmproj08s-q8_0.gguf -t 4 -c 4096 -np 1 -cram 256 -ctxcp 4 --jinja \
  --chat-template-file training/v3.jinja --reasoning-format none --temp 0.0 --port 8082

VLM_PROMPT=v5 VLM_FOVEA=1 VLM_HEAD=models/pose_int8_160.onnx VLM_THR="glasses=0.5,hat=0.5,coat=0.5,bag=0.5" \
python -m scripts.video_run camera:0 models/detectors/yolov8n_int8_320.onnx out/live --short --serial --second-look 0.5 \
  --looks models/osnet_x0_25_msmt17.onnx --reid models/osnet_x0_25_msmt17.onnx --motion --group --dashboard live \
  --hits 2 --fps 4 --camera-size 1280x720 --server http://127.0.0.1:8082 --model-id v15 --consent-confirmed
```

Use `scripts/video_run.py` for this model. `scripts/live_gate_monitor.py` sends the older JSON prompt, which the newer models were not trained for.

Tested on the Raspberry Pi 5 with a Logitech C930e at 800x600 on 26 December 2026. In 15 minutes 3,542 pictures were read, no job was dropped,
the first answer came 1.2 s after a person appeared (95% within 1.5 s) and the chip stayed at 47 degrees.

**Place the camera so that people are 2 to 3 metres away, with head and feet in the picture.** In this test the camera stood close to the people, and most
of them were cut off at an edge. Then the system does not recognise people who come back: about four people got 18 records and only one return
was found. Joining records of the same colours within 10 or 20 seconds is no way out, on the recorded videos it joined different people.

**Second test, 27 December, 1280x720, whole body in the picture, recommended setup of 08x and 02s.** The first answer came after 1.3 s (median) and the colours of all four people were
right, except dark red trousers that were called brown. Two things to know:

- **Keep mirrors and windows with reflections out of the picture.** 8 of 18 records were reflections.
- `--reid` compares mostly clothes. It found one of five returns of a person in cream clothes in front of a cream wall.

Set the camera to the mains frequency of your country, or lamps make stripes, and do not let it slow the shutter in the dark. For 50 Hz: `v4l2-ctl -d /dev/video0 -c power_line_frequency=1 -c exposure_dynamic_framerate=0`.
In a small room mount the camera on its side and add `--camera-rotate 90` or `270`. The turned picture is covered by tests but was not tried with a real camera yet.

## Recognise people who come back

`scripts/video_run.py` takes `--reid models/osnet_x0_25_msmt17.onnx`. Somebody who was described before gets the old answer without a
model call, see [`src/returning.py`](../src/returning.py). The vectors stay in memory and are gone when the program ends.

## Motion check and live dashboard

`--motion` runs the person detector only when something moved, when somebody is in view, and every two seconds. `--dashboard FOLDER` shows a run
in the browser. Start `python -m dashboard.app --live-dir FOLDER --port 8090` in a second terminal and open http://127.0.0.1:8090.
Both were tested on the Raspberry Pi 5 with run H. To see the page on another computer, forward the port:
`ssh -L 8090:127.0.0.1:8090 USER@PI`.

## Groups

`--group`, with `--serial --looks`, keeps looking while the model runs as soon as two people are in view, and drops nobody. In four crowded clips
92 of 98 people were logged and not 73. Their records come later, after about 11 s. One person alone is described as fast as before.

## Close cameras

`--edge-wait 2`, with `--looks`, waits up to 2 seconds for a picture that does not cut the person off at the left, right or top edge. Records that
are still cut carry `cut_off`. Use it when the camera is so close that people often do not fit in the picture. It is off by default, see [RESULTS](RESULTS.md).

## Check by a larger model

Start a second `llama-server` with the 2B model on port 8083 and the same template, then add `--check-server http://127.0.0.1:8083`. Both servers
together need about 4.6 GB of memory. The best results came from the average of two 2B adapters with `--check-size 192x384 --second-look 0.5 --check-two`,
the check model then sees both pictures of a person. The average is made with `training/average_adapters.py`, as for V15.

## More looks at one person

`--second-look 0.5 --max-looks 3 --mean-colours` takes up to three pictures of a person, half a second apart, while at most two people are in view,
and averages the answers. It is off by default. It brought no gain in the repeated tests, see [RESULTS.md](RESULTS.md).

## Known issues

Native Linux conversion of the pinned 2B source does not reproduce the frozen decoder hash exactly. The
difference was traced on macOS to 32 float values in 16 of 18 `ssm_a` tensors. A mismatch stays a failed
check and the manifest must not be edited to accept it.
