# Temu Kembali Citra Medis Zero-Shot pada MedMNIST+

Citra kueri dicari kemiripannya terhadap galeri memakai fitur dari model pre-trained yang dibekukan: DINOv2-S, fusi DINOv2 + BiomedCLIP, lalu re-ranking DBA + αQE. Pembanding utama adalah Mahbod dkk. (2025).

## Status (18 November 2026)

- Reproduksi Mahbod dkk. berhasil: BiomedCLIP pada BloodMNIST S1 mencapai ACC@1 91,49, sama dengan makalahnya.
- Skenario S1-S3 pada BloodMNIST dan PathMNIST selesai di Colab. Model terpilih (ACC@1 validasi tertinggi): Model 3 pada S2.
  - BloodMNIST: ACC@1 96,52, mAP@5 97,22, di atas UNI pada mAP@5 dan mMV@5.
  - PathMNIST: ACC@1 93,55, di bawah CONCH (94,96) dan UNI (96,36).

## Isi

| Folder | Isi |
|---|---|
| `studi-awal/` | Pilot DINOv2, BiomedCLIP, dan DenseNet121 pada tiga subset |
| `eksperimen/` | Kode pipeline, notebook reproduksi, notebook Colab, dan hasil S1-S3 |
