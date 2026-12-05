# Hasil BloodMNIST 224 px, Skenario S1 (citra asli)

Galeri 11.959 citra train, kueri parameter 1.712 citra validasi, kueri akhir 3.421 citra test. Semua ekstraktor beku, similaritas kosinus, CPU. Data test dipakai sekali setelah parameter dipilih pada validasi.

Parameter terpilih pada validasi: token CLS DINOv2 (ACC@1 validasi 89,49% vs rata-rata patch 88,96%); Model 3 k = 20, α = 3.

## Tabel 3 (baris S1, BloodMNIST), dalam %

| Model | ACC@1 | ACC@3 | ACC@5 | mMV@5 | mAP@5 | P@1 | P@5 | P@10 | mAP penuh |
|---|---|---|---|---|---|---|---|---|---|
| DenseNet121 | 85,56 | 95,35 | 97,14 | 90,56 | 88,30 | 85,56 | 82,07 | 79,92 | 39,82 |
| BiomedCLIP | 91,49 | 96,87 | 98,42 | 93,89 | 93,15 | 91,49 | 89,39 | 88,22 | 53,50 |
| Model 1 (DINOv2) | 89,51 | 96,93 | 98,39 | 93,57 | 91,71 | 89,51 | 86,61 | 84,46 | 41,49 |
| Model 2 (fusi) | 94,33 | 98,63 | 99,36 | 96,43 | 95,57 | 94,33 | 92,76 | 91,59 | 52,82 |
| Model 3 (fusi + DBA, αQE) | 95,26 | 97,78 | 98,54 | 96,05 | 96,27 | 95,26 | 94,87 | 94,48 | 74,17 |

Interval kepercayaan 95% (bootstrap 1.000 sampel) ACC@1: DenseNet121 84,39 sampai 86,67; BiomedCLIP 90,53 sampai 92,43; Model 1 88,48 sampai 90,41; Model 2 93,54 sampai 95,06; Model 3 94,56 sampai 95,94. mAP penuh Model 3: 73,44 sampai 74,94.

## Tabel 4 (BloodMNIST 224 px), dalam %

| Model | Sumber | mAP@5 | mMV@5 | ACC@1 |
|---|---|---|---|---|
| DenseNet121 | Mahbod dkk. (2025) | 87,43 | 89,82 | 84,41 |
| BiomedCLIP | Mahbod dkk. (2025) | 93,15 | 93,89 | 91,49 |
| CONCH | Mahbod dkk. (2025) | 95,16 | 95,64 | 93,92 |
| UNI | Mahbod dkk. (2025) | 97,05 | 96,90 | 96,78 |
| Model usulan (Model 3) | Penelitian ini | 96,27 | 96,05 | 95,26 |

Reproduksi BiomedCLIP identik dengan angka Mahbod dkk. (2025) pada ketiga metrik (91,49; 93,89; 93,15), sehingga protokol dan kode metrik setara. DenseNet121 lebih tinggi 1,15 poin ACC@1, kemungkinan karena perbedaan implementasi PyTorch dan TensorFlow.

## Uji McNemar ACC@1 (Model 3 terhadap pembanding)

| Pembanding | Model 3 benar, pembanding salah | Model 3 salah, pembanding benar | p |
|---|---|---|---|
| DenseNet121 | 419 | 87 | 4,0 × 10⁻⁵³ |
| BiomedCLIP | 203 | 74 | 4,6 × 10⁻¹⁵ |
| Model 1 (DINOv2) | 277 | 80 | 1,5 × 10⁻²⁶ |
| Model 2 (fusi) | 115 | 83 | 0,027 |

## Ablasi (test, parameter sama dengan Model 3 kecuali disebut lain)

| Konfigurasi | ACC@1 | mMV@5 | mAP@5 | mAP penuh |
|---|---|---|---|---|
| Fusi + αQE saja | 93,39 | 94,62 | 94,54 | 56,48 |
| Fusi + DBA saja | 94,07 | 96,93 | 95,68 | 68,34 |
| Fusi + DBA + αQE (Model 3) | 95,26 | 96,05 | 96,27 | 74,17 |
| DINOv2 + DBA + αQE (k = 5, α = 1 dari validasi) | 90,32 | 92,58 | 91,83 | 54,81 |
| DINOv2 rata-rata patch | 88,40 | 92,34 | 90,84 | 40,21 |

## ACC@1 per kelas (BiomedCLIP → Model 3)

Basofil 85,2 → 94,7; eosinofil 99,0 → 99,2; eritroblas 84,6 → 92,3; granulosit imatur 82,7 → 91,0; limfosit 87,7 → 95,5; monosit 84,2 → 91,5; neutrofil 96,8 → 95,5; trombosit 98,9 → 99,4. Rata-rata makro 89,90 → 94,88.

## Catatan

1. Model 3 melampaui CONCH dan seluruh pembanding yang direproduksi pada ACC@1 dan mAP@5, tetapi masih di bawah UNI (selisih 1,52 poin ACC@1).
2. Re-ranking menaikkan ACC@1, P@k, dan mAP penuh (52,82 → 74,17), tetapi sedikit menurunkan ACC@5 (99,36 → 98,54) dan mMV@5 (96,43 → 96,05) dibanding Model 2. Dugaan penyebabnya, re-ranking memusatkan hasil teratas pada satu kelas, sehingga kueri yang tetangga awalnya salah kelas kehilangan hasil benar di lima teratas; dugaan ini belum diuji.
3. Kedua komponen re-ranking saling melengkapi: masing-masing sendiri memberi ACC@1 93,39 dan 94,07, gabungannya 95,26.
4. Pilot di `studi-awal/` memilih k pada data test (ACC@1 95,6); angka di sini memakai pemilihan pada validasi.
5. Audit duplikat BloodMNIST dilakukan pada pilot di `studi-awal/` (6 dari 3.421 kueri hampir identik, tanpa pengaruh pada ACC@1).

Berkas: hasil/bloodmnist_s1.json (semua angka termasuk grid validasi), hasil/bloodmnist_s1_perquery_acc1.npz, fitur/bloodmnist_s1_*.npy, kode/.
