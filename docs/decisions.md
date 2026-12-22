# Decisions, pins and open questions

Labels follow the project specification §1: T-REQ (teacher requirement), T-REC (teacher recommendation), TEAM (our choice).

## Pins

| Item | Value | Label | Date |
|---|---|---|---|
| llama.cpp commit | `620d2225cc436ab0b001e3200e590e3b286ef9ab` (v0.7.0 bump, 2026-10-15) | TEAM | 2026-10-15 |
| Model | `Qwen/Qwen3.5-2B` @ `15852e8c16360a2fea060d615a32b45270f8a8fc`, Apache-2.0, not gated | T-REQ size, TEAM family | 2026-10-15 |
| Converter | `convert_hf_to_gguf.py` from the same llama.cpp commit, bundled `gguf-py` | TEAM | 2026-10-15 |
| PC conversion env | conda `a2convert`: Python 3.11, torch 2.11.0+cpu, transformers 4.57.6, huggingface_hub 0.36.2 | TEAM | 2026-10-15 |

The same llama.cpp commit is used for conversion on the PC and for the runtime on the Pi.
Converter support at this commit: text model `conversion/qwen.py` (`Qwen3_5ForConditionalGeneration`),
vision mmproj `conversion/qwen3vl.py`; runtime `src/models/qwen35.cpp`.

## Decisions

| # | Decision | Why | Label |
|---|---|---|---|
| D1 | Pi boots to console (`multi-user.target`), not the desktop | The desktop image was flashed instead of Lite. A running desktop uses RAM/CPU and would distort memory and power measurements. Reversible: `sudo systemctl set-default graphical.target`. | TEAM |
| D2 | Model conversion on the PC, runtime build on the Pi | Conversion needs PyTorch and ~10 GB scratch space; spec §2.1 allows host-side conversion. Binaries are built natively on the Pi. | TEAM |
| D3 | Prompt cache disabled with `--no-cache-prompt --cache-ram 0 --ctx-checkpoints 0` plus per-request `cache_prompt: false` | Spec §4.2 requires cache off with runtime evidence. Qwen3.5 uses hybrid attention, so context checkpoints (a reuse path) are also disabled. Evidence: identical requests must re-process the same `timings.prompt_n`. | T-REQ |
| D4 | `--reasoning-format none` | Keeps the raw thinking text inside `message.content` exactly as generated, so nothing is parsed away before it is saved. | TEAM |
| D5 | Sampling left at runtime/model defaults; effective values saved from `/props` | Spec §4.1(6), B0 template. | T-REQ |
| D6 | Context `-c 8192`, one slot `-np 1`, 4 threads | The model's native context is far larger than needed; 8192 bounds KV memory on an 8 GB board. Recorded as a generation limit. | TEAM |
| D7 | S0 smoke output cap `max_tokens` 1536 | S0 is a diagnostic, not B0. Truncation is recorded as `finish_reason=length`, never as success. B0 output limits are decided separately. | TEAM |
| D8c | Persistent system journal: `/etc/systemd/journald.conf.d/90-a2-persistent.conf` (`Storage=persistent`, `SystemMaxUse=200M`), overriding the OS default `Storage=volatile` | The 2026-10-15 power-loss crash left no system log because the journal lived in RAM. Kept on disk so future crashes (power, OOM, thermal) leave evidence. Small, capped SD write load. Added 2026-10-16. | TEAM |
| D8d | Power supply replaced with the official 27 W unit (2026-10-16) | Firmware now reports `max_current=5000`, `usb_max_current_enable=1`, PD profiles 5 V/5 A, 9 V/3 A, 12 V/2.25 A, 15 V/1.8 A; EXT5V 5.10–5.12 V. Fixes the 2026-10-15 under-voltage power loss. | TEAM (spec §3 proposal) |
| D8e | **Final cooling setup (2026-10-19): official Active Cooler with thermal pads re-seated, case lid OFF, board upright with free air on the fan side.** Supersedes D8b. | The pad on the cooler underside was folded/doubled, holding the cooler off the chips (another pad showed no chip imprint). Pads re-seated as single flat layers on SoC, RAM and RP1. Same request (volunteer frame, people prompt) in three setups: lid on/pads bad max 86.7 °C, 98 % throttled, 2.12 GHz; lid off/pads bad max 86.2 °C, 57 % throttled, 2.30 GHz; **lid off/pads fixed max 71.4 °C, avg 65.5 °C, 0 % throttled, 2.40 GHz, fan avg ~6,800 RPM** (`s0_20261016_150903`, `s0_20261016_160835`, `s0_20261019_124805`). All future comparable runs use this setup. | TEAM |
| D8b | Cooling fixed as: **closed case**, fan on the PWM header, thermal pad fitted, room temperature | Spec §3 requires identical cooling across compared runs. During the 4-core llama.cpp build the Pi held 79.6 °C with the fan at full speed (~9,400 RPM) and logged `throttled=0x80000` (soft temperature limit reached since boot; clock still 2.4 GHz). Long inference runs may throttle; telemetry flags it per sample. Any change to cooling is a documented, project-wide change. | TEAM |
| D8 | S0 images: newspaper front page + fjord landscape from the llama.cpp repo | Two unrelated images make image-conditioning obvious. No webcam is connected yet; a person image follows. | TEAM |

## Model notes

- The decoder GGUF has 25 blocks: 24 decoder layers plus block 24, Qwen3.5's multi-token-prediction (MTP/NextN) head.
 llama-server loads but ignores block 24 ("unused tensor … -- ignoring") because speculative decoding is not enabled.
 This is correct for B0 (no speed optimizations). The head stays in the file so the artifact matches the source model;
 using it for speculative decoding would be a later, separately measured change.

- Effective sampling (from `/props`, PC run `pc_s0_20261015_204537`): temperature 0.8, top_k 40, top_p 0.95,
 min_p 0.05, n_predict -1. The Qwen3.5-2B repo at the pinned revision ships **no `generation_config.json`**, so
 these llama.cpp defaults are the effective defaults. Recorded, not changed (B0 keeps default sampling).
- The runtime warns that Qwen-VL "requires at minimum 1024 image tokens … on grounding tasks". B0 keeps the
 model/runtime default image-token range (spec: `preprocessing: model_runtime_defaults`); image tokens vs.
 quality is studied in C0 / Task 6. Observed: 229–540 prompt tokens per request at the smoke images' sizes.

## Decisions for Gate B (2026-10-19)

| # | Decision | Why | Label |
|---|---|---|---|
| D9 | llama.cpp patch `patches/llama.cpp/0001-mtmd-stage-timing.patch`: adds `n_img_tokens`, `t_img_encode_ms` (vision encoder + projector) and `t_img_decode_ms` (LLM prefill over the image tokens) to each response's `timings`, plus an `A2 timing` log line. Timing only; `prompt_ms` and all computation unchanged. Applied by `scripts/setup_pi.sh`; hash recorded in `manifests/build/llama_cpp_patches_sha256.txt`. Text prefill = `prompt_ms − encode − image decode`. | Spec §7 requires encoder/prefill/decode separately and explicitly allows a small versioned instrumentation patch; the server's encode path had no timing. Qwen3.5 uses the `process_mtmd_chunk` path, where both stages are separable. CPU backend: timings are synchronous. | T-REQ |
| D10 | B0 sampling = Qwen3.5-2B model card "thinking mode for VL tasks": temperature 0.6, top_k 20, top_p 0.95, min_p 0.0, presence_penalty 0.0, repeat_penalty 1.0, set on the server command line and verified from `/props` every run (`sampling_verified`). Output cap `max_tokens` 4096. | The model ships no `generation_config.json`; "default sampling" is therefore taken from the author's recommendation rather than llama.cpp's generic defaults (0.8/40/0.95/0.05, used in Gate A). The model card suggests `max_tokens` 32768; 4096 is a documented deviation (observed outputs 54–898 tokens; 32k ≈ 9 h per job on the Pi). Truncation = failed job, rate reported. | TEAM (decided with the user) |
| D11 | No pause/hold health guard. A fault stop instead (sustained ≥85 °C >60 s, under-voltage bit now, or fan 0 RPM at ≥60 °C → run stopped and marked `terminated` with the reason), for all run types including B0. | Firmware already protects the SoC; pausing lowers throughput; with cooling D8e it would never trigger. A fault stop never acts on a healthy Pi, so it changes no measurement (spec §5 resource-limit handling). | TEAM (decided with the user) |

PC check of D9 + D10 (`pc_s0_20261019_162905`, host only): 475 image tokens; encoder 2.7–4.0 s, image-token prefill
2.4–3.5 s, text prefill 0.9–1.3 s; sampling verified; all six cache-off checks PASS.

**Bridge run on the Pi (`results/s0_20261019_181355/`, code `f4d0bb2`, patched build, D10 sampling, cooling D8e):**
4/4 requests, all six cache-off checks PASS, sampling verified from `/props`, max 74.7 °C, no throttling, min 5.04 V.
Measured stage split per 800×600 frame (identical across 4 requests to ±0.1 s):

| Stage | Time | Share of prefill |
|---|---|---|
| Vision encoder + projector (475 image tokens) | 18.6 s | 4 % |
| LLM prefill over the 475 image tokens | 319.4 s | 72 % |
| LLM prefill over the 160 text tokens | 107.8 s | 24 % |
| Total prefill (`prompt_ms`) | 445.9 s | |
| Decode | ~1.0 tok/s | |

The BF16 language model (~1.5 tok/s prefill) is the bottleneck, not the vision encoder. This run is the reference
point between Gate A (unpatched, runtime-default sampling) and B0.

| D12 | ChokePoint camera per portal, fixed for all streams: **P1E C1, P1L C1, P2E C2, P2L C1** | Chosen with the user (2026-10-20) from side-by-side comparisons of the same passage in C1-C3: longest visibility and fullest body view per portal; in P2E C1 people enter at the frame edge; C3 is close/partial everywhere. Spec 6.1: one fixed camera per portal. | TEAM |

The comparisons also showed **unlabelled second people** in ground-truth "single" passages (the ground truth labels only
the nearest face), confirming the need for the manual passage inspection (spec 6.1).

## Camera setup (fixed 2026-10-16)

| Item | Value |
|---|---|
| Camera | Logitech Webcam C930e, USB UVC (046d:0843), serial D16F6A2E, `/dev/video0` |
| Capture mode (B0 reference) | **800×600 MJPEG, 30 fps source** (same size as ChokePoint; ≈475 image tokens) |
| Exposure / WB / focus | Camera auto: aperture-priority auto-exposure, auto white balance, continuous autofocus |
| Anti-flicker | `power_line_frequency=1` (50 Hz, Pakistan mains). The C930e resets it to 60 Hz on reconnect, so capture code sets it at every start (`scripts/camera_preview.py` does) |
| Placement | Inside the room, facing the glass double door ("Please keep the door closed"), tilted slightly down: door centred, full door height, floor in the bottom strip |
| Rule | **Door kept closed during runs**; it opens only when someone passes |
| Known leakage (recorded, not hidden) | Outside room visible through the clear upper glass (heads of standing people) and the clear strip at floor level (legs, chair legs). Door open → desks and a seated person visible in the centre (`door_open_worst_case_800x600.jpg`). B0 may log these as false/duplicate records |
| Reference frames | `results/camera_setup_reference_20261016/` (3 × door closed, 1 × door open, camera controls) |
| Consent | **To confirm:** people in the room informed and agreeing before any recorded run (spec §2.2) |

## Image preprocessing (checked 2026-10-16, teacher PDF p. 9 asks for this)

- Qwen3.5 vision runs at the input's native resolution: 16 px patches merged 2×2, so **1 image token = 32×32 px**,
 and sizes are rounded to multiples of 32. No tiling or upscaling into a fixed grid.
- llama.cpp @ 620d2225 limits Qwen-VL images to **8–4,096 image tokens** (`tools/mtmd/clip.cpp:1748`,
 `set_limit_image_tokens(8, 4096)`); the mmproj GGUF carries no min/max-pixel keys, so this limit applies.
 Up to ~4.2 MP is kept at full size; larger frames are downscaled (bicubic) to fit 4,096 tokens.
 (HF `preprocessor_config.json` would allow up to 16,384 tokens; only matters above ~4.2 MP.)
- Measured on the smoke images: 640×488 → 300 tokens, 550×368 → 204, 640×425 → 260, 621×640 → 380.
 Reference figure: 800×600 ≈ 475 tokens. A 1080p frame ≈ 2,000 tokens.
- B0 uses the full frame at a fixed reference resolution, to be chosen and recorded (`source_resolution`).
 Proposal: ChokePoint native 800×600 for replay; webcam at 640×480 or 800×600 so camera and replay costs are
 comparable. Other resolutions belong to C0 / Task 6, labelled as such.

## Host functional check (PC CPU, 2026-10-15) — not Pi evidence

Run `pc_s0_20261015_204537` (i9-13900, 16 threads, same GGUFs, same server flags, `scripts/run_smoke_pc.ps1`):
- Image-conditioned: newspaper → NYT "MEN WALK ON MOON" (misread the date as 25 July; it is 21 July);
 fjord → cliff view of a fjord and mountains. Both correct and clearly different.
- Thinking on: every response starts with a `<think>` block.
- Cache off: identical requests re-processed `prompt_n` = 325, 325, 325. **Matching `prompt_n` alone is not
 proof** (review, 2026-10-16). `scripts/verify_run.py` now requires all of: cache-off launch flags,
 `cache_prompt: false` on every request, `timings.cache_n = 0`, `usage…cached_tokens = 0`, `prompt_n ==
 prompt_tokens` (whole prompt reprocessed), and equal counts on identical repeats. Re-verified: all PASS.
 The server log line "selected slot by LCP similarity … f_keep" describes slot choice, not reuse; reuse is `cache_n`.
- Run `pc_s0_20261015_205753` overlapped with `pc_s0_20261015_205910` on port 8081; its server log shows 11
 requests. Answers and cache evidence are valid; **its timings include queueing and are not clean**.
- People prompt: skier → 1 person (red jacket, bag absent, glasses present); baseball → 2 people. Both parsed.
 **Schema violations kept as-is**: `lower_colour: "black, white"` (two values) and `"gray"` (schema spelling is
 `grey`). These are B0 output-quality findings; the parser does not repair them.
- PC speed (for scale only): prefill ~60–72 tok/s, decode ~12.5 tok/s.

## Power supply (measured 2026-10-15)

Firmware reports `chosen/power/max_current = 3000` mA, no USB-PD power data objects and
`usb_max_current_enable = 0`: a **5 V / 3 A non-PD supply, not the official 27 W (5 A) unit** proposed in spec §3.
EXT5V reads 5.00–5.01 V, and no undervoltage was flagged (`throttled=0x80000`, bits 0/16 clear) during a
~30-minute 4-core build. USB peripherals are limited to 600 mA total. Accepted for now. Telemetry records the
throttle register every sample; any undervoltage → replace with the official 27 W supply as a documented change.

**Update 20:22 — blocker confirmed.** In the first Pi smoke run (`s0_20261015_202149`), as soon as image
prompt processing started, EXT5V fell to 4.65–4.80 V, `throttled=0x50005` (under-voltage + throttling), the ARM
clock dropped to 1.0 GHz, and the board lost power ~3 s later. Max temp 76 °C, ≥6.8 GB RAM free, no swap: not
thermal, not OOM. The run is kept as TERMINATED (`RUN_STATUS.md` in its result folder). **No further Pi model
runs until the supply is fixed** (official 27 W, or a tested alternative that holds ≥4.9 V under load).

## Output variability (observed 2026-10-19)

Default sampling (temperature 0.8, kept in B0) makes answers vary between identical requests. The volunteer frame
gave black/black/none/absent/absent in two runs and black/black/other/not_visible/not_visible in a third
(ground truth brown/brown/none/absent/absent). Generated length also varied (158, 376, 262 tokens), so total
latency varies too. Gate B must report attribute quality and latency over repeated runs with spread (spec §8),
and compare speed by prefill time and tok/s rather than single-run totals.

## Open questions / blockers

- **Encoder timing (needed for Gate B):** llama-server `timings` report `prompt_ms` for image encoding + text
 prefill together; neither the response nor `server.log` separates the vision-encoder time. Spec §7–8 requires
 encoder / prefill / decode separately: add a small versioned instrumentation patch or another documented
 method. Do not relabel `prompt_ms` as encoder time.
- **Camera:** no USB webcam is attached to the Pi yet (`lsusb` shows only keyboard and mouse).
- **Cooling hardware:** confirmed from a photo (2026-10-16): **official Raspberry Pi Active Cooler** (blower fan + aluminium
 heatsink, spring push-pins), cable on the FAN header, board in a black metal case. The closed lid sat just above the
 blower's top intake; with the lid on, runs reached 85–88 °C with the fan at ~10,000 RPM. Lid removed for a
 thermal re-test before choosing the fixed cooling setup.
- **SD card:** record brand/model/speed class.
