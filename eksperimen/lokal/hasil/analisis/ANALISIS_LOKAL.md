# Analisis Lanjutan Hasil Lokal MedMNIST+

Dihitung oleh `08_analisis.ipynb` (dengan `analisis.py`) dari fitur yang tersimpan pada run penuh 2026-11-20, tanpa ekstraksi ulang. Galeri = train, kueri = test kecuali bila disebut val. Parameter (token DINOv2, k, α, deskriptor klasik) dibaca dari JSON di `hasil/`. Semua angka dalam persen kecuali bila ada satuan lain.

Empat konfigurasi: Model 3 S2 (fusi DINOv2 + BiomedCLIP dengan DBA dan αQE; BloodMNIST k=10, α=5; PathMNIST k=2, α=5), Model 2 S2 (fusi tanpa re-ranking), BiomedCLIP S2, dan klasik S1 (BloodMNIST Warna HSV; PathMNIST Gabungan klasik).

## 0. Daftar Top-10 dan Cek Konsistensi

| Subset | Konfigurasi | ACC@1 dari top-10 | ACC@1 JSON | Selisih | Seri peringkat 1 dan 2 |
|---|---|---|---|---|---|
| BloodMNIST | Model 3 S2 | 96,5507 | 96,5507 | 0,0000 | 5 |
| BloodMNIST | Model 2 S2 | 95,7907 | 95,7907 | 0,0000 | 1 |
| BloodMNIST | BiomedCLIP S2 | 94,6507 | 94,6507 | 0,0000 | 4 |
| BloodMNIST | Klasik S1 | 93,9491 | 93,9491 | 0,0000 | 1 |
| PathMNIST | Model 3 S2 | 93,5655 | 93,5655 | 0,0000 | 0 |
| PathMNIST | Model 2 S2 | 93,8858 | 93,8858 | 0,0000 | 0 |
| PathMNIST | BiomedCLIP S2 | 94,0390 | 94,0390 | 0,0000 | 0 |
| PathMNIST | Klasik S1 | 76,8106 | 76,8106 | 0,0000 | 0 |

Cek konsistensi lulus: ACC@1 dari daftar top-10 sama persis dengan ACC@1 test di JSON untuk kedelapan konfigurasi. Daftar disimpan di `topk_<konfigurasi>_<subset>.npz` (indeks int32 dan kemiripan float16, 0,09 sampai 0,24 MB per berkas).

## 1. Matriks Konfusi

Gambar: `gambar/konfusi_bloodmnist.png`, `gambar/konfusi_pathmnist.png` (Model 3 S2 dan BiomedCLIP S2, persen per baris). Hitungan untuk keempat konfigurasi ada di `konfusi_<konfigurasi>_<subset>.csv`.

Lima sel luar diagonal terbesar, Model 3 S2:

| Subset | Kelas benar | Kelas top-1 | Jumlah | Persen dari kelas benar |
|---|---|---|---|---|
| BloodMNIST | granulosit imatur | neutrofil | 30 | 5,18 |
| BloodMNIST | neutrofil | granulosit imatur | 21 | 3,15 |
| BloodMNIST | granulosit imatur | monosit | 13 | 2,25 |
| BloodMNIST | monosit | granulosit imatur | 13 | 4,58 |
| BloodMNIST | neutrofil | monosit | 6 | 0,90 |
| PathMNIST | stroma kanker | otot polos | 93 | 22,09 |
| PathMNIST | otot polos | stroma kanker | 86 | 14,53 |
| PathMNIST | epitel adenokarsinoma | mukosa normal | 57 | 4,62 |
| PathMNIST | mukus | mukosa normal | 25 | 2,42 |
| PathMNIST | mukosa normal | epitel adenokarsinoma | 21 | 2,83 |

Pada BloodMNIST, empat dari lima kesalahan terbesar melibatkan granulosit imatur, terutama tertukar dengan neutrofil. Pada PathMNIST, pasangan stroma kanker dan otot polos mencakup 179 kesalahan; ACC@1 stroma kanker untuk Model 3 S2 adalah 68,9, dibanding 73,2 untuk BiomedCLIP S2.

## 2. Sensitivitas k dan α (Model 3 S2)

Ini analisis setelah pemilihan model. Model terpilih tetap konfigurasi yang dipilih dengan val; nilai test di bawah hanya menunjukkan kepekaan. Data: `sensitivitas_k_<subset>.json`; gambar: `gambar/sensitivitas_k_<subset>.png`.

| Subset | Kombinasi | Val ACC@1 | Val mAP | Test ACC@1 | Test ACC@5 | Test mAP@5 | Test mAP |
|---|---|---|---|---|---|---|---|
| BloodMNIST | k=2, α=1 | 96,38 | 66,45 | 96,02 | 99,09 | 96,85 | 66,74 |
| BloodMNIST | k=2, α=3 | 96,50 | 66,35 | 96,02 | 99,04 | 96,83 | 66,65 |
| BloodMNIST | k=2, α=5 | 96,50 | 66,26 | 96,05 | 99,06 | 96,89 | 66,55 |
| BloodMNIST | k=5, α=1 | 96,26 | 70,72 | 96,40 | 98,86 | 96,98 | 70,81 |
| BloodMNIST | k=5, α=3 | 96,26 | 70,65 | 96,38 | 98,80 | 96,97 | 70,75 |
| BloodMNIST | k=5, α=5 | 96,26 | 70,59 | 96,32 | 98,80 | 96,93 | 70,68 |
| BloodMNIST | k=10, α=1 | 96,50 | 73,29 | 96,46 | 98,83 | 97,18 | 73,28 |
| BloodMNIST | k=10, α=3 | 96,61 | 73,24 | 96,52 | 98,83 | 97,20 | 73,24 |
| BloodMNIST | **k=10, α=5 (terpilih)** | 96,73 | 73,18 | 96,55 | 98,83 | 97,21 | 73,19 |
| BloodMNIST | k=20, α=1 | 96,14 | 75,25 | 96,52 | 98,66 | 97,15 | 75,21 |
| BloodMNIST | k=20, α=3 | 96,20 | 75,23 | 96,58 | 98,66 | 97,16 | 75,18 |
| BloodMNIST | k=20, α=5 | 96,20 | 75,19 | 96,61 | 98,66 | 97,14 | 75,15 |
| PathMNIST | k=2, α=1 | 98,84 | 75,96 | 93,57 | 96,96 | 94,90 | 78,85 |
| PathMNIST | k=2, α=3 | 98,90 | 75,85 | 93,58 | 96,95 | 94,88 | 78,65 |
| PathMNIST | **k=2, α=5 (terpilih)** | 98,97 | 75,73 | 93,57 | 96,98 | 94,91 | 78,42 |
| PathMNIST | k=5, α=1 | 98,90 | 77,84 | 93,62 | 96,66 | 94,70 | 81,25 |
| PathMNIST | k=5, α=3 | 98,90 | 77,75 | 93,69 | 96,69 | 94,78 | 81,11 |
| PathMNIST | k=5, α=5 | 98,92 | 77,64 | 93,84 | 96,66 | 94,80 | 80,95 |
| PathMNIST | k=10, α=1 | 98,81 | 79,09 | 93,90 | 96,60 | 94,85 | 82,72 |
| PathMNIST | k=10, α=3 | 98,86 | 79,02 | 94,00 | 96,64 | 94,90 | 82,62 |
| PathMNIST | k=10, α=5 | 98,89 | 78,95 | 93,89 | 96,64 | 94,87 | 82,50 |
| PathMNIST | k=20, α=1 | 98,52 | 80,19 | 93,86 | 96,60 | 94,87 | 83,87 |
| PathMNIST | k=20, α=3 | 98,50 | 80,13 | 93,86 | 96,60 | 94,88 | 83,80 |
| PathMNIST | k=20, α=5 | 98,55 | 80,08 | 93,86 | 96,60 | 94,86 | 83,72 |

Test ACC@1 berada dalam rentang 0,59 poin pada BloodMNIST (96,02 sampai 96,61) dan 0,43 poin pada PathMNIST (93,57 sampai 94,00) untuk seluruh 12 kombinasi. mAP penuh naik seiring k pada kedua subset, baik val maupun test; untuk α=5, mAP test BloodMNIST naik dari 66,55 (k=2) ke 75,15 (k=20) dan PathMNIST dari 78,42 ke 83,72. Pada PathMNIST, kombinasi terpilih memiliki ACC@1 val tertinggi (98,97) dan ACC@1 test terendah bersama k=2, α=1 (93,57).

## 3. Contoh Temu Kembali (Model 3 S2)

Gambar: `gambar/contoh_temu_kembali_bloodmnist.png`, `gambar/contoh_temu_kembali_pathmnist.png` (citra S1, kueri lalu lima hasil teratas, bingkai hijau = kelas sama, merah = kelas berbeda). Indeks kueri: `contoh_temu_kembali.json`.

| Subset | Kueri top-1 benar (indeks test) | Kueri top-1 salah (indeks test) | Salah dari kelas target |
|---|---|---|---|
| BloodMNIST | 926, 1755, 2909, 2184 | 84, 487, 1989, 2982 | 3 dari 4 (granulosit imatur atau neutrofil) |
| PathMNIST | 1944, 3668, 6103, 4573 | 150, 1345, 4678, 6506 | 2 dari 4 (stroma kanker atau otot polos) |

Kueri dipilih dengan `np.random.default_rng(0)`; kelas target dihitung dari kelas benar kueri. Pada kedua gambar, kueri yang salah dari kelas target mengembalikan beberapa citra dari kelas pasangannya (granulosit imatur dan neutrofil; otot polos dan stroma kanker).

## 4. Peta Embedding t-SNE (Model 2 S2)

Gambar: `gambar/tsne_bloodmnist.png` (3.421 kueri test, per kelas) dan `gambar/tsne_pathmnist.png` (3.000 galeri + 3.000 test, dipasang bersama, per kelas dan per split).

Waktu t-SNE: 6,3 detik untuk BloodMNIST dan 11,4 detik untuk PathMNIST (6.000 titik), sehingga ukuran sampel tidak diturunkan. Pada panel kelas PathMNIST, stroma kanker dan otot polos berada berdampingan di tengah peta. Pada panel split PathMNIST, sebagian kelompok didominasi titik galeri dan sebagian lain didominasi titik test.

## 5. Fusi Akhir dengan HSV

Vektor Model 3 S2 setelah re-ranking digabung dengan vektor Warna HSV (S1): `[sqrt(w) * Model 3, sqrt(1 - w) * HSV]`, w dipilih dengan val (ACC@1, seri: mAP penuh). Data: `fusi_hsv.json`.

| Subset | w | 0,5 | 0,6 | 0,7 | 0,8 | 0,9 | 1,0 |
|---|---|---|---|---|---|---|---|
| BloodMNIST | val ACC@1 | 97,25 | 97,31 | 97,43 | 97,25 | **97,72** | 96,73 |
| BloodMNIST | val mAP | 68,68 | 70,55 | 72,43 | 74,12 | 74,98 | 73,18 |
| PathMNIST | val ACC@1 | **99,57** | 99,45 | 99,46 | 99,39 | 99,26 | 98,97 |
| PathMNIST | val mAP | 64,36 | 67,54 | 70,55 | 73,41 | 75,29 | 75,73 |

| Subset | Konfigurasi | ACC@1 (CI 95%) | ACC@5 | mMV@5 | mAP@5 | P@10 | mAP (CI 95%) |
|---|---|---|---|---|---|---|---|
| BloodMNIST | Model 3 S2 + HSV, w=0,9 | 97,72 (97,25 sampai 98,25) | 99,42 | 97,90 | 98,11 | 96,50 | 74,93 (74,21 sampai 75,64) |
| BloodMNIST | Model 3 S2 | 96,55 (95,97 sampai 97,14) | 98,83 | 97,31 | 97,21 | 95,62 | 73,19 (72,48 sampai 73,90) |
| PathMNIST | Model 3 S2 + HSV, w=0,5 | 95,26 (94,76 sampai 95,75) | 97,95 | 96,34 | 96,15 | 95,35 | 70,67 (70,23 sampai 71,15) |
| PathMNIST | Model 3 S2 | 93,57 (92,95 sampai 94,16) | 96,98 | 94,74 | 94,91 | 94,01 | 78,42 (78,00 sampai 78,86) |

McNemar ACC@1 terhadap Model 3 S2: BloodMNIST 63 kueri hanya benar pada fusi HSV dan 23 hanya benar pada Model 3 S2, p = 1,9 × 10⁻⁵; PathMNIST 240 lawan 118, p = 1,1 × 10⁻¹⁰. Pada kedua subset ACC@1 test naik (1,17 poin pada BloodMNIST, 1,69 poin pada PathMNIST). Pada PathMNIST, w terpilih adalah nilai terkecil dalam grid (0,5) dan mAP penuh test turun 7,75 poin, sedangkan pada BloodMNIST mAP penuh naik 1,74 poin.

## 6. Efisiensi (Model 3 S2)

Data: `efisiensi.json`. Waktu kueri = αQE + pencarian top-10 pada seluruh galeri, satu kueri per panggilan, galeri tetap di memori perangkat, 500 kueri test setelah 20 kueri pemanasan. CPU memakai 8 thread PyTorch. MB = 10⁶ byte.

| Subset | Galeri | Dimensi | Ukuran indeks (MB) | Bangun DBA, GPU (detik) | GPU median / p95 (ms) | CPU median / p95 (ms) |
|---|---|---|---|---|---|---|
| BloodMNIST | 11.959 | 896 | 42,86 | 0,24 | 0,78 / 1,20 | 2,37 / 2,67 |
| PathMNIST | 89.996 | 896 | 322,55 | 4,10 | 3,31 / 3,70 | 23,75 / 36,54 |

Throughput ekstraksi S2 (citra asli per detik, 8 pandangan per citra, dari `hasil/waktu_ekstraksi.json`): DINOv2-S 91,8 sampai 92,6 (BloodMNIST) dan 95,7 (PathMNIST); BiomedCLIP 45,0 sampai 45,5 (BloodMNIST) dan 46,6 (PathMNIST).

Waktu per kueri pada GPU tetap di bawah 4 ms pada persentil ke-95 untuk kedua galeri; pada CPU, PathMNIST membutuhkan median 23,75 ms. Waktu ekstraksi fitur S2 per citra (sekitar 11 ms untuk DINOv2-S dan 22 ms untuk BiomedCLIP pada GPU) lebih besar daripada waktu αQE dan pencarian per kueri pada GPU.

## 7. Cek Macenko (PathMNIST S3)

Data: `cek_macenko.json`; gambar: `gambar/cek_macenko.png` (8 pasangan S1/S3 pertama yang terdeteksi, semua dari train).

| Split | Citra | NaN | Konstan | Beda rata-rata dengan S1 > 80 |
|---|---|---|---|---|
| train | 89.996 | 0 | 0 | 113 |
| val | 10.004 | 0 | 0 | 19 |
| test | 7.180 | 0 | 0 | 119 |

Tidak ada citra S3 yang berisi NaN atau bernilai konstan (citra S3 disimpan sebagai uint8, sehingga NaN tidak mungkin muncul di berkas). Sebanyak 251 citra (0,23%) berbeda dari S1 lebih dari 80 tingkat abu-abu secara rata-rata; proporsinya 1,66% pada test, 0,13% pada train, dan 0,19% pada val. Pada contoh di gambar, beberapa citra S3 (misalnya train 3878 dan 5926) menunjukkan pola warna kotak-kotak yang tidak ada pada citra S1.
