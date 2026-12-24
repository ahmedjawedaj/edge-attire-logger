# Datasets, licences and privacy

The only dataset images in this repository are the demo pictures and videos in `docs/media`, with heads blurred and credited in [media/CREDITS.md](media/CREDITS.md). Training and evaluation scripts download from the original
sources, and the manifests record only paths and hashes.

| Dataset | Used for | Licence | Citation |
|---|---|---|---|
| ChokePoint | Passage video for evaluation | CC BY-NC 4.0, non-commercial research and teaching only | Y. Wong, S. Chen, S. Mau, C. Sanderson, B. C. Lovell, Patch-based Probabilistic Image Quality Assessment for Face Selection and Improved Video-based Face Recognition, IEEE Biometrics Workshop, CVPR Workshops, 2011. Acknowledge NICTA. DOI 10.5281/zenodo.815657 |
| Market-1501 | Colour and attribute training | Research use, see the dataset page | Zheng et al., Scalable Person Re-identification: A Benchmark, ICCV 2015 |
| PA-100K | Attribute training | Research use, see the dataset page | Liu et al., HydraPlus-Net, ICCV 2017 |
| Fashionpedia | Outerwear, bag, glasses and hat training for run F, 9,077 crops. Its validation images are only used for testing | Annotations CC BY 4.0, images under their own licences | Jia et al., Fashionpedia: Ontology, Segmentation, and an Attribute Localization Dataset, ECCV 2020 |
| Qwen3.5 (0.8B and 2B) | Base models | Apache-2.0 | Qwen team, Hugging Face |

Because ChokePoint is non-commercial, any model trained or scored with it inherits that restriction for
evaluation claims. Check each licence before commercial use.

## Privacy by design

- No face recognition, names or identity storage.
- Re-identification keeps a short-lived appearance vector in memory, with a time-to-live window.
- Live camera mode refuses to start without `--consent-confirmed`.
- Do not point a camera at people who have not been informed. Local law may require notices or consent.

## ChokePoint notes
# ChokePoint: facts that shape stream composition and annotation

Source, licence and checksums: [data/manifests/chokepoint_source.json](../data/manifests/chokepoint_source.json).
Raw archives and frames stay outside Git (`D:\EdgeLog_data\chokepoint\`, Pi `~/data/chokepoint/`).

## Structure (from the dataset README and ground-truth XML, checked 2026-10-19)

| Item | Value |
|---|---|
| Camera | AXIS P1343, 800×600, 30 fps; three cameras (C1–C3) per portal |
| Sequences | P1E/P1L S1–S4, P2E/P2L S1–S5 (E = entering, L = leaving) |
| Environment | P1E, P1L, P2L indoor; **P2E outdoor** (different lighting) |
| Recording days | P1: 16 Apr 2010. **P2: two days**, 14 May 2010 (`.1` ground truth) and 31 May 2010 (`.2`) |
| Ground truth | Per frame, **only the nearest face**: subject id + eye positions. No body boxes, no attributes |
| Crowded | P2E_S5, P2L_S5 — **no ground truth file at all** |
| Background | First 100 frames of each sequence are empty (for background modelling) |

## Passage timing (P1E_S1)

- One sequence ≈ 76 s (2,292 frames) with **25 people** passing one after another, ~8 s apart.
- A face is labelled for only **0.5–2.5 s** per person (camera dependent; C1 longest, C3 shortest).
  The body is visible somewhat longer; first/last visible frame comes from manual passage inspection.
- No frame contains two labelled people in S1–S4.

## Consequences

1. **Streams must be composed**: played straight, a sequence has an arrival every ~3 s, far above any
   realistic doorway. Composed streams insert empty-doorway stretches (from the background frames) to set the
   arrival rate, and add A→A / A→B→A repeats.
2. **Expected B0 recall is low**: people are visible for a few seconds and B0 samples every 30 s.
3. **Attributes per subject × portal × recording day**: clothing can change between P2 days; A→A repeats must
   reuse passages from the same day so the clothing matches.
4. **One fixed camera per portal** for all streams (choose the camera with the most full-body view during inspection).
5. **Crowded stress set** needs its own manual event annotation (no ground truth exists).
6. **P2E (outdoor)** is a different scene from the indoor portals; report per portal.
