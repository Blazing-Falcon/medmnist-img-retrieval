# Run Notes

## Hardware

NVIDIA GeForce RTX 3050 (8 GB), PyTorch 2.15.0+cu134, CUDA 13.4, Python 3.12.10, Windows 11. Source: the `lingkungan` field of every JSON in `../hasil/`. Per-split extraction times are in `../hasil/waktu_ekstraksi.json`.

## Compared With the Colab Run

`../hasil/LAPORAN_HASIL_LOKAL.md` puts every cell next to its Colab counterpart (`../../hasil/`):

- Test ACC@1 differs by at most 0.20 points.
- One choice differs. For Model 3 on BloodMNIST S1, val picked k = 5, α = 5 locally and k = 20, α = 3 on Colab, so full mAP is 4.62 points lower locally.

## Classical Descriptors in S2

S2 equals S1 for the classical descriptors because HSV and GLCM do not change under the 8 dihedral views. `medret.cek_invarian_klasik` checks this on real images.

## GPU Recheck

While notebooks 09-12 were running, the GPU occasionally returned corrupted values when its memory clock was above stock. Since then `medret` recomputes any chunk that breaks an invariant: similarities of unit vectors lie in [-1, 1], a full ranking contains every same-class gallery item exactly once, and per-query metrics lie in [0, 1].

Notebook 12 recomputed all 42 saved cells from the stored features. All 1,414 metrics matched the saved JSON (difference ≤ 1e-6) and every parameter choice was the same. Source: `../hasil/tahap08/verifikasi_ulang.json`.
