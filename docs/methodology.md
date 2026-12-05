# Methodology

The full path from raw MedMNIST+ files to the reported numbers. The shared code lives in `eksperimen/lokal/medret.py` (data, extraction, retrieval, metrics), `eksperimen/lokal/praproses.py` (colour preprocessing) and `eksperimen/lokal/klasik.py` (hand-crafted descriptors). The notebooks `eksperimen/lokal/00`–`06` run the grid in order.

## Data and Splits

BloodMNIST at 224 px and PathMNIST at 128 px, downloaded with the official `medmnist` package (see [dataset.md](dataset.md)). The official splits are kept and given fixed roles:

| Split | Role |
|---|---|
| train | gallery that every query is ranked against |
| val | queries for every choice: descriptor, DINOv2 token, k, α, fusion weight, final model |
| test | final queries, used once per configuration |

## Scenarios

| Scenario | Input | Code |
|---|---|---|
| S1 | original images | `medret.citra` |
| S2 | embedding averaged over the 8 dihedral views (4 rotations × optional horizontal flip), each view L2-normalised first | `medret.tta` |
| S3 | colour preprocessing, then the same 8-view averaging | `praproses.color_batch` |

S3 preprocessing depends on the subset. BloodMNIST gets CLAHE (clip limit 2.0, 8×8 tiles) on the L channel of CIELAB. PathMNIST gets Macenko stain normalisation towards one fixed reference: the first training patch of class 6 (normal colon mucosa), shared by gallery and queries (`medret.referensi_macenko`).

The classical descriptors skip the S2 averaging: HSV and GLCM are exactly invariant to the 8 dihedral views, so S2 reuses the S1 vectors (`medret.ekstrak_klasik`, checked by `medret.cek_invarian_klasik`).

## Feature Extractors

All extractors are frozen. Images are scaled to [0, 1], resized to 224 × 224 with bicubic interpolation when needed (PathMNIST), then normalised with each model's own mean and standard deviation (`medret._to_tensor`, `medret.buat_model`).

| Method | Backbone | Vector |
|---|---|---|
| Classical | HSV histogram 8×4×4, uniform LBP (8, 1) + (16, 2), GLCM with 6 properties at distances 1, 2, 4 | one descriptor or their concatenation, chosen on val |
| DenseNet121 | torchvision, ImageNet weights | global average pooling of the last feature map, 1024-d |
| BiomedCLIP | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` via open_clip | image embedding |
| Model 1 | DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`, timm) | CLS token or mean of patch tokens, chosen on val |
| Model 2 | Model 1 + BiomedCLIP | both vectors L2-normalised, concatenated, divided by √2 (`medret.fuse`) |
| Model 3 | Model 2 + re-ranking | see below |

Histogram descriptors are square-rooted and L2-normalised. GLCM features are z-scored with train statistics (`medret.fitur_klasik_siap`).

## Retrieval and Re-ranking

Retrieval is cosine similarity between L2-normalised vectors, with the whole gallery sorted by score.

Model 3 adds two steps on top of the Model 2 vectors (`medret.rerank`):

1. **DBA (database-side augmentation).** Each gallery vector becomes the weighted sum of itself and its k nearest gallery neighbours, with weights equal to similarity^α (negative similarities clipped to 0), then L2-normalised.
2. **αQE (α-weighted query expansion).** Each query is replaced by itself plus the weighted sum of its k nearest neighbours in the DBA gallery, using the same weights, then L2-normalised.

k ∈ {2, 5, 10, 20} and α ∈ {1, 3, 5} are chosen per subset and scenario on val ACC@1, with ties broken by val mAP (`eksperimen/lokal/06_model3_fusi_reranking.ipynb`). The same notebook runs three ablations: αQE only, DBA only, and DINOv2 alone with both steps.

## Model Selection

The final configuration per subset is the one with the highest val ACC@1 among Models 1–3 across S1–S3, with ties broken by val mAP (`eksperimen/lokal/laporan.py`). Test numbers play no part in any choice.

## Metrics

All metrics are computed per query over the full ranking and then averaged (`medret.per_query`):

| Metric | Definition |
|---|---|
| ACC@k | share of queries with at least one same-class hit in the top k (k = 1, 3, 5) |
| mMV@5 | share of queries whose majority class in the top 5 is correct; a tie counts as correct when the query's class is among the tied classes |
| mAP@5 | average precision over the top 5, divided by the number of relevant hits in the top 5 |
| P@k | precision at k (k = 1, 5, 10) |
| mAP | average precision over the full ranking |

Uncertainty and significance:

- **95% confidence intervals** for ACC@1 and mAP come from 1,000 bootstrap resamples of the queries with a fixed seed (`medret.ringkas`).
- **McNemar's exact test** compares per-query ACC@1 of Model 3 against every other method in the same scenario, using a two-sided binomial test on the discordant pairs (`medret.mcnemar`).

## Follow-up Analyses

These run after the main grid and are not used to pick the final model.

- **Model 4.** Model 3 in S2 fused with the HSV histogram as [√w · A, √(1 − w) · H], either after re-ranking (late) or before it (early). The weight w, and for early fusion k and α, are chosen on val (`eksperimen/lokal/lanjut.py`, notebook 10).
- **S3m.** A guarded Macenko variant on PathMNIST that leaves a patch unchanged when its stain fit is implausible (`praproses.macenko_layak`, notebook 09).
- **Domain shift and colour statistics.** PathMNIST val versus test (notebook 11).
- **Recheck.** All 42 saved cells (36 grid cells plus 6 S3m cells) are recomputed from the stored features and compared with the saved JSON (notebook 12).
- **Analysis.** Confusion matrices, sensitivity to k and α, retrieval examples, t-SNE and timing (notebook 08).

## Hardware

The final numbers come from one local run on an NVIDIA GeForce RTX 3050 (8 GB) with PyTorch 2.15.0+cu134 and Python 3.12.10, as recorded in the `lingkungan` field of every result JSON in `eksperimen/lokal/hasil/`. The package list is in `eksperimen/lokal/hasil/pip_freeze.txt`.
