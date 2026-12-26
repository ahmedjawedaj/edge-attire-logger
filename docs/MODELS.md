# Models

Every model EdgeLog uses, what it is, and how it was measured. Weights are not stored in Git. Download them from the
[Google Drive folder](https://drive.google.com/drive/folders/1Oihcti42nMce3-lQW1PbLq86K2rKmCFv) (research use only), or rebuild them with [REPRODUCE.md](REPRODUCE.md).
Verify every file against the SHA-256 values below.

## Trained models

| Model | Role | Base | How it was made | Format and size | Result |
|---|---|---|---|---|---|
| `edgelog-vlm08s-h4.gguf` with `mmproj08s-q8_0.gguf` | **Current VLM, V15** | Qwen3.5-0.8B | Average of the LoRA changes of runs H and L ([`average_adapters.py`](../training/average_adapters.py)). Run L is run H plus LoRA on the picture encoder and doorway light ([`kaggle_run_l_cell.py`](../training/kaggle_run_l_cell.py)). `VLM_PROMPT=v5` | GGUF Q4_K_M as below, 463.7 MB, own projector Q8_0, 115.9 MB | 84.3 on 180 visits, 86.9 on the live test video, 0.77 s mean call |
| `edgelog-vlm08l-h4.gguf` | VLM of V14, run H | Qwen3.5-0.8B | LoRA r16 alpha 32, three token answer (`VLM_PROMPT=v5`), data of run F plus CelebA heads, about 1,750 ATR people repainted five times and corrected colour labels, head strip placed with a pose model | GGUF Q4_K_M, tied output head re-quantised to Q4_K, 463.7 MB | 82.8 on 180 visits, 81.9 on the live test video, 0.77 s mean call |
| `edgelog-vlm08j-h4.gguf` | VLM, run F | Qwen3.5-0.8B | LoRA r16 alpha 32, three token answer (`VLM_PROMPT=v4`), same input as run B, trained on Market-1501, 20,000 PA-100K crops, 9,077 Fashionpedia crops and camera crops of 13 development people | GGUF Q4_K_M, tied output head re-quantised to Q4_K, 463.7 MB | 79.9 on 180 visits, 72.5 on the live test video, 0.74 s mean call |
| `edgelog-vlm08f-h4.gguf` | VLM, run B | Qwen3.5-0.8B | LoRA r16 alpha 32, six one-word answers, foveated 96x192 body plus 96x64 head strip, trained on Market-1501, 20,000 PA-100K crops and crops of 11 development people | GGUF Q4_K_M, tied output head re-quantised to Q4_K, 463.7 MB | 80.0 overall, 0.99 s mean call on a Pi 5 |
| `edgelog-vlm08e-h4.gguf` | VLM, run A | Qwen3.5-0.8B | Same recipe, crops of 8 development people | GGUF Q4_K_M (h4), 463.7 MB | 75.6 overall, 0.98 s mean call |
| `edgelog-vlm08d-h4.gguf` | Original VLM | Qwen3.5-0.8B | LoRA r16 alpha 32, 96x192 crop, Market-1501 train plus 20,000 PA-100K crops, no development people | GGUF Q4_K_M (h4), 463.7 MB | 65.6 overall, 0.85 s per call alone |
| `mmproj08-q8_0.gguf` | Vision projector for all models except V15 | Qwen3.5-0.8B | Base projector, not trained, quantised to Q8_0 | GGUF Q8_0, 115.9 MB | shared by all runs |
| `adapter08{d,e,f,j,l}` | LoRA adapters behind the GGUF files | Qwen3.5-0.8B | PEFT LoRA r16 alpha 32 on `q,k,v,o,gate,up,down,in_proj_qkv,in_proj_z,out_proj` | safetensors, 40.9 MB each | merge with `notebooks/02_merge_lora_to_gguf_colab.ipynb` |
| `adapter` (2B) | First fine-tune, superseded | Qwen3.5-2B | PEFT LoRA r16 alpha 32, 128x256 crop | safetensors, 62.6 MB | too slow for one second per person |
| `attrs2_fp32.onnx` | Fast path attribute network | none (trained from ImageNet weights) | MobileNetV3-small distilled from a ResNet-50 teacher, 128x64 input, 12 colour classes and four yes/no heads (glasses, bag, long coat, hat) | ONNX FP32, 8.7 MB | colour 80.3 upper and 74.6 lower on Market-1501, 0.47 s median per person |

Test: eight held-out people in an 11 minute video, first record per visit, thresholds fixed at 0.5 on development
people. Eight outfits give a 95 percent interval of about plus or minus 12 points. See [RESULTS.md](RESULTS.md).

## SHA-256

| File | SHA-256 |
|---|---|
| `edgelog-vlm08s-h4.gguf` | `b09a1434786e6f207fe1f547992f2d3e682df2bb81ed23f11d1d921fa31ddc9f` |
| `mmproj08s-q8_0.gguf` | `247f6a047871e40f25a06f72662121af1e153d8ae0240d71c938550014c292af` |
| `adapter08n/adapter_model.safetensors` (run L) | `f889922e30abe1135b0386370dda256419d43decf9073a1ac810fbb219da1a36` |
| `edgelog-vlm08l-h4.gguf` | `2001d675be3ed3d76bfec53bb0a9f4cc6f89e92655c67c07636684e92623bd16` |
| `adapter08l/adapter_model.safetensors` | `d1f4479dae4ad8b31714272aa8792be2391c62875a6cb1fa05f75877298ef261` |
| `pose_int8_160.onnx` | `06d8a3e1584c249390c84c7ea242a3ad6c93424156e4f84400914358496d74d3` |
| `osnet_x0_25_msmt17.onnx` | `c6e7a662faaf29bfa30055d6ef8044619d87934437d1b0caf566eed0138bbb73` |
| `edgelog-vlm08j-h4.gguf` | `3f499b23538df0e4e543c9f346e6d4e767b9ba7e770845a1db995211339fa754` |
| `adapter08j/adapter_model.safetensors` | `757b05886438223a5ddec41ec8245f98104e1bc121c1e7f65c6266039dafb68f` |
| `edgelog-vlm08f-h4.gguf` | `95f574485fc1b7226d8a5d72297085896fbf220e4e54770342813855167e0f98` |
| `edgelog-vlm08e-h4.gguf` | `fe80f60ac016be8b2205e5c4dcb3f3a7a13c901974509c5fcf639868fe4d8d64` |
| `edgelog-vlm08d-h4.gguf` | `208cfbd12e522a72e7492b863daf51ccce6a62e5312e50038e0c6be023917657` |
| `mmproj08-q8_0.gguf` | `55d4dac732c2d07c526e15454af57a2f1cd71eb7e1963c224bbfe7875a55c5a6` |
| `adapter08f/adapter_model.safetensors` | `11726d51b675573a9a918bea90d0985653c28cfae343b419ed7438f2d8d6ca69` |
| `adapter08e/adapter_model.safetensors` | `3081c1d54e303557ff52d4a6590af76b3fb146b7b28c2bf8d267facb0ddaa9c4` |
| `adapter08d/adapter_model.safetensors` | `def08bba5c124d4d156fa1a3c1e6bd1e4710803ee65cb3056c81c03cdb38b126` |
| `adapter` (2B) `adapter_model.safetensors` | `af9636ee810d7327a94b4f82159e1c13b70397e6c4d6073c8689eb6fb2922d4e` |
| `attrs2_fp32.onnx` | `37e1b9bf6dd117362940848528b338fc2ea32dcb300f457b8129935c9c2623b3` |

## Third-party models used unchanged

| Model | Use | Licence |
|---|---|---|
| Qwen3.5-0.8B and Qwen3.5-2B | Base models for the LoRA runs | Apache-2.0 |
| YOLOv8n, exported to ONNX and quantised to INT8 at 320 px | Person detector | AGPL-3.0 (Ultralytics). Not distributed here, `scripts/fetch_yolo_onnx.py` exports it on your machine |
| YOLOv8n-pose, exported to ONNX and quantised to INT8 at 160 px | Finds the head for the head strip (`VLM_HEAD`) | AGPL-3.0 (Ultralytics) |
| OSNet x0.25, MSMT17 weights from torchreid, exported to ONNX | Compares what people look like (`--looks`) | MIT (torchreid) |
| ResNet-50 (ImageNet weights) | Distillation teacher only, not shipped | See torchvision |

## Licence notes

The trained weights are derived from Market-1501 and PA-100K, which are released for research use. Treat the
fine-tuned models as research-only. The code in this repository is MIT licensed, see [DATASETS.md](DATASETS.md) for
the dataset terms and required citations.

## Reproducibility limits

The original model (`08d`) can be rebuilt from public data. Runs A, B, F and H (`08e`, `08f`, `08j`, `08l`) also used crops of
development people that are not redistributed, so their exact weights cannot be rebuilt from this repository alone.
