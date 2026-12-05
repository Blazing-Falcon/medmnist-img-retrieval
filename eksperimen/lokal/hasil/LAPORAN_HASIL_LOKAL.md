# Laporan Hasil Eksperimen Lokal MedMNIST+

Dibuat otomatis oleh notebook 07. Perangkat: NVIDIA GeForce RTX 3050 (8.0 GB), PyTorch 2.15.0+cu134, CUDA 13.4, Python 3.12.10, Windows-11-10.0.26300-SP0.

Galeri = train, parameter (deskriptor klasik, token DINOv2, k, α) dipilih dengan kueri validasi, kueri akhir = test. Semua angka dalam persen.

Sel selesai: 36 dari 36.

## Tabel 3. Hasil pengujian per skenario (test)

### BloodMNIST 224 px

| Skenario | Model | ACC@1 | ACC@5 | mMV@5 | mAP@5 | P@10 | mAP penuh | Parameter |
|---|---|---|---|---|---|---|---|---|
| S1 asli | Klasik (HSV/LBP/GLCM) | 93,95 | 98,68 | 94,62 | 95,01 | 90,94 | 60,66 | Warna HSV |
|  | DenseNet121 | 85,41 | 96,99 | 90,56 | 88,24 | 79,91 | 39,83 |  |
|  | BiomedCLIP | 91,52 | 98,45 | 93,86 | 93,15 | 88,23 | 53,51 |  |
|  | Model 1 (DINOv2) | 89,68 | 98,39 | 93,74 | 91,69 | 84,45 | 41,51 | cls |
|  | Model 2 (fusi) | 94,42 | 99,36 | 96,35 | 95,58 | 91,59 | 52,83 | cls |
|  | Model 3 (fusi + DBA, αQE) | 95,47 | 98,60 | 96,20 | 96,21 | 94,31 | 69,55 | k=5, α=5 |
| S2 TTA | Klasik (HSV/LBP/GLCM) | 93,95 | 98,68 | 94,62 | 95,01 | 90,94 | 60,66 | Warna HSV |
|  | DenseNet121 | 90,79 | 98,28 | 94,01 | 92,34 | 85,78 | 42,67 |  |
|  | BiomedCLIP | 94,65 | 99,01 | 96,08 | 95,60 | 91,61 | 58,57 |  |
|  | Model 1 (DINOv2) | 91,32 | 98,92 | 95,32 | 93,38 | 87,28 | 44,02 | cls |
|  | Model 2 (fusi) | 95,79 | 99,62 | 97,28 | 96,71 | 93,32 | 56,03 | cls |
|  | Model 3 (fusi + DBA, αQE) | 96,55 | 98,83 | 97,31 | 97,21 | 95,62 | 73,19 | k=10, α=5 |
| S3 praproses + TTA | Klasik (HSV/LBP/GLCM) | 92,46 | 98,42 | 94,83 | 93,99 | 89,16 | 54,39 | Warna HSV |
|  | DenseNet121 | 86,96 | 97,52 | 90,97 | 89,18 | 79,96 | 36,36 |  |
|  | BiomedCLIP | 93,60 | 98,86 | 95,35 | 94,68 | 90,37 | 56,20 |  |
|  | Model 1 (DINOv2) | 92,05 | 98,42 | 94,65 | 93,27 | 87,34 | 46,00 | cls |
|  | Model 2 (fusi) | 95,79 | 99,36 | 97,14 | 96,46 | 93,04 | 56,27 | cls |
|  | Model 3 (fusi + DBA, αQE) | 95,82 | 98,86 | 97,05 | 96,77 | 95,03 | 71,45 | k=5, α=5 |

### PathMNIST 128 px

| Skenario | Model | ACC@1 | ACC@5 | mMV@5 | mAP@5 | P@10 | mAP penuh | Parameter |
|---|---|---|---|---|---|---|---|---|
| S1 asli | Klasik (HSV/LBP/GLCM) | 76,81 | 90,75 | 81,57 | 81,07 | 75,72 | 44,90 | Gabungan klasik |
|  | DenseNet121 | 85,74 | 95,42 | 88,70 | 88,59 | 84,47 | 58,20 |  |
|  | BiomedCLIP | 92,30 | 97,73 | 94,18 | 93,94 | 91,50 | 70,55 |  |
|  | Model 1 (DINOv2) | 88,34 | 96,77 | 90,75 | 90,81 | 86,82 | 58,06 | cls |
|  | Model 2 (fusi) | 92,98 | 98,61 | 95,04 | 94,67 | 92,34 | 70,37 | cls |
|  | Model 3 (fusi + DBA, αQE) | 93,34 | 96,25 | 94,46 | 94,26 | 93,35 | 80,40 | k=5, α=5 |
| S2 TTA | Klasik (HSV/LBP/GLCM) | 76,81 | 90,75 | 81,57 | 81,07 | 75,72 | 44,90 | Gabungan klasik |
|  | DenseNet121 | 88,98 | 96,56 | 90,92 | 91,14 | 87,34 | 61,16 |  |
|  | BiomedCLIP | 94,04 | 97,99 | 95,28 | 95,11 | 93,01 | 73,50 |  |
|  | Model 1 (DINOv2) | 89,48 | 97,05 | 92,20 | 91,69 | 88,43 | 60,27 | cls |
|  | Model 2 (fusi) | 93,89 | 98,43 | 95,50 | 95,20 | 93,27 | 72,23 | cls |
|  | Model 3 (fusi + DBA, αQE) | 93,57 | 96,98 | 94,74 | 94,91 | 94,01 | 78,42 | k=2, α=5 |
| S3 praproses + TTA | Klasik (HSV/LBP/GLCM) | 69,47 | 87,48 | 75,01 | 74,96 | 68,52 | 41,81 | Gabungan klasik |
|  | DenseNet121 | 86,74 | 95,85 | 88,58 | 89,25 | 85,23 | 59,99 |  |
|  | BiomedCLIP | 91,60 | 97,52 | 93,75 | 93,36 | 90,79 | 68,49 |  |
|  | Model 1 (DINOv2) | 87,05 | 96,11 | 90,01 | 89,86 | 86,08 | 59,56 | cls |
|  | Model 2 (fusi) | 91,70 | 97,55 | 93,34 | 93,26 | 90,68 | 69,57 | cls |
|  | Model 3 (fusi + DBA, αQE) | 91,69 | 95,39 | 92,73 | 92,84 | 91,54 | 77,95 | k=5, α=3 |

## Validasi dan Pemilihan Model Usulan

ACC@1 validasi. Model usulan = konfigurasi Model 1 sampai 3 dengan ACC@1 validasi tertinggi (seri: mAP penuh).

### BloodMNIST 224 px

| Model | S1 | S2 | S3 |
|---|---|---|---|
| Klasik (HSV/LBP/GLCM) | 94,22 | 94,22 | 92,41 |
| DenseNet121 | 86,39 | 89,84 | 85,40 |
| BiomedCLIP | 90,95 | 93,11 | 92,23 |
| Model 1 (DINOv2) | 89,49 | 91,94 | 91,12 |
| Model 2 (fusi) | 94,10 | 95,56 | 95,44 |
| Model 3 (fusi + DBA, αQE) | 95,68 | 96,73 | 95,74 |

Terpilih: **Model 3 (fusi + DBA, αQE), S2** (validasi ACC@1 96,73).

### PathMNIST 128 px

| Model | S1 | S2 | S3 |
|---|---|---|---|
| Klasik (HSV/LBP/GLCM) | 95,56 | 95,56 | 93,14 |
| DenseNet121 | 95,99 | 98,02 | 97,57 |
| BiomedCLIP | 97,03 | 98,06 | 97,49 |
| Model 1 (DINOv2) | 97,69 | 98,20 | 97,93 |
| Model 2 (fusi) | 98,57 | 98,97 | 98,57 |
| Model 3 (fusi + DBA, αQE) | 98,64 | 98,97 | 98,55 |

Terpilih: **Model 3 (fusi + DBA, αQE), S2** (validasi ACC@1 98,97).

## Tabel 4. Perbandingan dengan Mahbod dkk. (2025) (test)

| Model | Sumber | Blood mAP@5 | Blood mMV@5 | Blood ACC@1 | Path mAP@5 | Path mMV@5 | Path ACC@1 |
|---|---|---|---|---|---|---|---|
| DenseNet121 | Mahbod dkk. (2025) | 87,43 | 89,82 | 84,41 | 87,23 | 87,52 | 84,19 |
| BiomedCLIP | Mahbod dkk. (2025) | 93,15 | 93,89 | 91,49 | 93,92 | 94,21 | 92,34 |
| CONCH | Mahbod dkk. (2025) | 95,16 | 95,64 | 93,92 | 95,73 | 95,43 | 94,96 |
| UNI | Mahbod dkk. (2025) | 97,05 | 96,90 | 96,78 | 96,61 | 96,71 | 96,36 |
| Model usulan (Blood: Model 3 (fusi + DBA, αQE) S2; Pathm: Model 3 (fusi + DBA, αQE) S2) | Penelitian ini | 97,21 | 97,31 | 96,55 | 94,91 | 94,74 | 93,57 |

## Selisih terhadap Hasil Sebelumnya (Colab T4)

Selisih = lokal dikurangi hasil sebelumnya di eksperimen/hasil/. Perbedaan kecil wajar karena fp16 dan GPU berbeda. Selisih ACC@1 lebih dari 0,5 poin perlu diperiksa.

| Subset | Skenario | Model | ACC@1 lokal | ACC@1 sebelumnya | Selisih ACC@1 | Selisih mAP penuh | Parameter lokal / sebelumnya |
|---|---|---|---|---|---|---|---|
| bloodmnist | s1 | Klasik Warna HSV | 93,95 | 93,95 | 0,00 |  |  |
| bloodmnist | s1 | DenseNet121 | 85,41 | 85,56 | -0,15 | 0,01 |  |
| bloodmnist | s1 | BiomedCLIP | 91,52 | 91,49 | 0,03 | 0,00 |  |
| bloodmnist | s1 | Model 1 (DINOv2) | 89,68 | 89,51 | 0,18 | 0,01 | cls / cls |
| bloodmnist | s1 | Model 2 (fusi) | 94,42 | 94,33 | 0,09 | 0,01 |  |
| bloodmnist | s1 | Model 3 (fusi + DBA, αQE) | 95,47 | 95,26 | 0,20 | -4,62 | k=5, α=5 / k=20, α=3 |
| bloodmnist | s2 | DenseNet121 | 90,79 | 90,85 | -0,06 | 0,00 |  |
| bloodmnist | s2 | BiomedCLIP | 94,65 | 94,65 | 0,00 | 0,00 |  |
| bloodmnist | s2 | Model 1 (DINOv2) | 91,32 | 91,32 | 0,00 | 0,00 | cls / cls |
| bloodmnist | s2 | Model 2 (fusi) | 95,79 | 95,79 | 0,00 | 0,00 |  |
| bloodmnist | s2 | Model 3 (fusi + DBA, αQE) | 96,55 | 96,52 | 0,03 | 0,00 | k=10, α=5 / k=10, α=5 |
| bloodmnist | s3 | DenseNet121 | 86,96 | 86,96 | 0,00 | 0,00 |  |
| bloodmnist | s3 | BiomedCLIP | 93,60 | 93,60 | 0,00 | 0,00 |  |
| bloodmnist | s3 | Model 1 (DINOv2) | 92,05 | 92,02 | 0,03 | 0,00 | cls / cls |
| bloodmnist | s3 | Model 2 (fusi) | 95,79 | 95,79 | 0,00 | 0,00 |  |
| bloodmnist | s3 | Model 3 (fusi + DBA, αQE) | 95,82 | 95,88 | -0,06 | 0,00 | k=5, α=5 / k=5, α=5 |
| pathmnist | s1 | DenseNet121 | 85,74 | 85,72 | 0,01 | 0,00 |  |
| pathmnist | s1 | BiomedCLIP | 92,30 | 92,30 | 0,00 | 0,00 |  |
| pathmnist | s1 | Model 1 (DINOv2) | 88,34 | 88,33 | 0,01 | 0,00 | cls / cls |
| pathmnist | s1 | Model 2 (fusi) | 92,98 | 93,01 | -0,03 | 0,00 |  |
| pathmnist | s1 | Model 3 (fusi + DBA, αQE) | 93,34 | 93,36 | -0,01 | 0,00 | k=5, α=5 / k=5, α=5 |
| pathmnist | s2 | DenseNet121 | 88,98 | 88,97 | 0,01 | 0,00 |  |
| pathmnist | s2 | BiomedCLIP | 94,04 | 94,04 | 0,00 | 0,00 |  |
| pathmnist | s2 | Model 1 (DINOv2) | 89,48 | 89,47 | 0,01 | 0,00 | cls / cls |
| pathmnist | s2 | Model 2 (fusi) | 93,89 | 93,90 | -0,01 | 0,00 |  |
| pathmnist | s2 | Model 3 (fusi + DBA, αQE) | 93,57 | 93,55 | 0,01 | 0,00 | k=2, α=5 / k=2, α=5 |
| pathmnist | s3 | DenseNet121 | 86,74 | 86,74 | 0,00 | 0,00 |  |
| pathmnist | s3 | BiomedCLIP | 91,60 | 91,60 | 0,00 | 0,00 |  |
| pathmnist | s3 | Model 1 (DINOv2) | 87,05 | 87,03 | 0,01 | 0,00 | cls / cls |
| pathmnist | s3 | Model 2 (fusi) | 91,70 | 91,70 | 0,00 | 0,00 |  |
| pathmnist | s3 | Model 3 (fusi + DBA, αQE) | 91,69 | 91,71 | -0,03 | 0,00 | k=5, α=3 / k=5, α=3 |

## Uji McNemar ACC@1 (Model 3 terhadap pembanding, skenario sama)

| Subset, skenario | Klasik | DenseNet121 | BiomedCLIP | Model 1 | Model 2 |
|---|---|---|---|---|---|
| bloodmnist s1 | p = 0,0027 | p = 1,1e-58 | p = 5,8e-16 | p = 3,5e-29 | p = 0,0055 |
| bloodmnist s2 | p = 8,7e-08 | p = 5,6e-29 | p = 3,0e-06 | p = 5,4e-30 | p = 0,034 |
| bloodmnist s3 | p = 4,6e-11 | p = 1,4e-51 | p = 1,1e-06 | p = 5,7e-16 | p = 1 |
| pathmnist s1 | p = 5,1e-198 | p = 1,0e-68 | p = 0,0011 | p = 2,4e-39 | p = 0,2 |
| pathmnist s2 | p = 5,6e-200 | p = 4,7e-30 | p = 0,13 (pembanding lebih tinggi) | p = 1,9e-29 | p = 0,21 (pembanding lebih tinggi) |
| pathmnist s3 | p = 1,2e-292 | p = 2,4e-32 | p = 0,83 | p = 8,8e-33 | p = 1 (pembanding lebih tinggi) |

## Waktu Ekstraksi Fitur

Dicatat hanya untuk bagian yang dihitung (bagian yang dilanjutkan setelah terputus dihitung sebagian).

| Subset, skenario, model | Detik | Citra | Citra per detik |
|---|---|---|---|
| bloodmnist_s1_biomedclip | 49 | 17092 | 346.7 |
| bloodmnist_s1_densenet121 | 38 | 17092 | 443.9 |
| bloodmnist_s1_dinov2s | 26 | 17092 | 665.1 |
| bloodmnist_s1_klasik | 44 | 17092 | 391.1 |
| bloodmnist_s2_biomedclip | 377 | 17092 | 45.3 |
| bloodmnist_s2_densenet121 | 234 | 17092 | 73.0 |
| bloodmnist_s2_dinov2s | 186 | 17092 | 92.0 |
| bloodmnist_s3_biomedclip | 372 | 17092 | 45.9 |
| bloodmnist_s3_densenet121 | 205 | 17092 | 83.3 |
| bloodmnist_s3_dinov2s | 184 | 17092 | 93.0 |
| bloodmnist_s3_klasik | 41 | 17092 | 416.9 |
| pathmnist_s1_biomedclip | 302 | 107180 | 354.7 |
| pathmnist_s1_densenet121 | 162 | 107180 | 663.2 |
| pathmnist_s1_dinov2s | 155 | 107180 | 691.5 |
| pathmnist_s1_klasik | 94 | 107180 | 1142.6 |
| pathmnist_s2_biomedclip | 2302 | 107180 | 46.6 |
| pathmnist_s2_densenet121 | 1279 | 107180 | 83.8 |
| pathmnist_s2_dinov2s | 1120 | 107180 | 95.7 |
| pathmnist_s3_biomedclip | 2331 | 107180 | 46.0 |
| pathmnist_s3_densenet121 | 1281 | 107180 | 83.7 |
| pathmnist_s3_dinov2s | 1144 | 107180 | 93.7 |
| pathmnist_s3_klasik | 99 | 107180 | 1080.4 |

Total waktu ekstraksi tercatat: 3.34 jam.

