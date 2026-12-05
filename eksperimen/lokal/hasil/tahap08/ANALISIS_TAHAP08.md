# Analisis Lanjutan: Model 4, Macenko Berpengaman, Pergeseran Domain, dan Verifikasi Ulang

Dihitung di RTX 3050 lokal oleh notebook 09 sampai 12 (kode bantu `lanjut.py`) dari fitur yang tersimpan, ditambah ekstraksi baru untuk skenario S3m PathMNIST. Galeri = train, seleksi = val, test dipakai sekali per konfigurasi. Angka dalam persen kecuali bila disebut lain; CI = interval bootstrap 95% atas kueri (1.000 resampel, rng 0, sama dengan `medret`).

## 1. Ringkasan

1. Model 4 (Model 3 S2 + histogram HSV) dipilih murni dengan val dari 143 kandidat per subset. BloodMNIST: fusi awal w = 0,8, k = 5, α = 5, ACC@1 test 97,75 (97,28 sampai 98,22). PathMNIST: fusi akhir w = 0,4, ACC@1 test 95,38 (94,87 sampai 95,85). Keduanya di atas Model 3 S2 (McNemar p = 1,1 × 10⁻⁴ dan 3,4 × 10⁻¹¹).
2. Grid PathMNIST yang diperluas memindahkan w dari ujung grid lama (0,5) ke titik interior 0,4, dan w itu juga yang terbaik pada test (analisis pasca-seleksi). Pada 1.000 resampel bootstrap val, kandidat tanpa HSV (w = 1) tidak pernah terpilih sebagai Model 4 di kedua subset.
3. Harga Model 4 di PathMNIST: mAP penuh turun 11,24 poin (78,42 ke 67,18), sementara mAP@5, mMV@5, dan P@10 naik. HSV memperbaiki peringkat atas dan merusak peringkat dalam.
4. Macenko berpengaman (S3m) menghapus seluruh 251 citra rusak, tetapi S3m tetap di bawah S2 untuk keenam metode pada val dan test. Kesimpulan S3 tidak berubah: kegagalan Macenko hanya menjelaskan 0,29 dari 1,88 poin penurunan ACC@1 Model 3; sisanya berasal dari normalisasi citra jaringan.
5. Pergeseran domain PathMNIST terukur: jarak RGB rata-rata per kelas train ke test 19,8 lawan 0,7 untuk train ke val, dan kemiripan top-1 Model 2 kehilangan daya pisah benar/salah pada test (AUROC 0,78 di val, 0,48 di test).
6. GPU lokal sesekali menghasilkan nilai rusak saat memori GPU berjalan di atas clock resminya. Setelah pengecekan otomatis dipasang, 42 sel (36 sel lama dan 6 sel S3m) dihitung ulang: 1.414 metrik identik dengan JSON, semua pilihan parameter sama, tidak ada hitung ulang yang dipicu. Grid fusi HSV analisis 08 (w 0,5 sampai 1,0) juga cocok persis dengan hitungan notebook 10.

## 2. Model 4: Model 3 S2 + HSV dengan Seleksi Murni Val

Protokol (notebook 10) ditetapkan sebelum angka test kandidat baru dilihat:

- Fusi akhir: `[sqrt(w) * Model 3, sqrt(1 - w) * HSV]`, vektor Model 3 setelah DBA dan αQE dengan k, α terpilih Model 3; w ∈ {0,0; 0,1; ...; 1,0} (11 kandidat).
- Fusi awal: `[sqrt(w) * Model 2, sqrt(1 - w) * HSV]`, lalu DBA dan αQE pada vektor gabungan; w sama, k ∈ {2, 5, 10, 20}, α ∈ {1, 3, 5} (132 kandidat).
- Aturan pilih sama dengan Model 1 sampai 3: ACC@1 val tertinggi, seri dipecah mAP penuh val. w = 1 pada kedua jenis sama dengan Model 3, sehingga Model 3 ikut bersaing.
- HSV memakai deskriptor S1, yang sama dengan S2 karena histogram warna invarian terhadap 8 pandangan dihedral.

### 2.1 Hasil Test Konfigurasi Terpilih

| Subset | Konfigurasi | Val ACC@1 | ACC@1 (CI) | mAP@5 (CI) | mMV@5 (CI) | P@10 | mAP penuh |
|---|---|---|---|---|---|---|---|
| BloodMNIST | **Model 4: fusi awal w=0,8, k=5, α=5** | 97,96 | 97,75 (97,28 sampai 98,22) | 98,12 (97,77 sampai 98,46) | 98,01 (97,57 sampai 98,48) | 96,98 | 76,52 |
| BloodMNIST | Fusi akhir terpilih, w=0,9 | 97,72 | 97,72 (97,25 sampai 98,25) | 98,11 | 97,90 | 96,50 | 74,93 |
| BloodMNIST | Model 3 S2 | 96,73 | 96,55 (95,97 sampai 97,14) | 97,21 (96,78 sampai 97,66) | 97,31 (96,78 sampai 97,87) | 95,62 | 73,19 |
| PathMNIST | **Model 4: fusi akhir w=0,4** | 99,67 | 95,38 (94,87 sampai 95,85) | 96,22 (95,83 sampai 96,58) | 96,46 (96,04 sampai 96,88) | 95,18 | 67,18 |
| PathMNIST | Fusi awal terpilih, w=0,5, k=2, α=1 | 99,60 | 95,04 (94,51 sampai 95,53) | 95,77 | 95,54 | 95,29 | 71,53 |
| PathMNIST | Model 3 S2 | 98,97 | 93,57 (92,95 sampai 94,16) | 94,91 (94,46 sampai 95,32) | 94,74 (94,21 sampai 95,24) | 94,01 | 78,42 |

Selisih berpasangan Model 4 terhadap Model 3 S2 (CI bootstrap berpasangan):

| Subset | ACC@1 | mAP@5 | mAP penuh | McNemar ACC@1 |
|---|---|---|---|---|
| BloodMNIST | +1,20 (0,58 sampai 1,84) | +0,90 (0,52 sampai 1,29) | +3,32 (3,01 sampai 3,62) | 75 lawan 34, p = 1,1 × 10⁻⁴ |
| PathMNIST | +1,81 (1,24 sampai 2,35) | +1,31 (0,96 sampai 1,65) | -11,24 (-11,61 sampai -10,86) | 258 lawan 128, p = 3,4 × 10⁻¹¹ |

ACC@1 makro naik dari 96,65 ke 97,82 (BloodMNIST) dan dari 91,97 ke 94,46 (PathMNIST). Data: `model4_*.json`, `../model4_fusi_hsv_<subset>_s2.json`.

### 2.2 Stabilitas Pilihan Val

| Subset | Kandidat dan frekuensi terpilih pada 1.000 resampel bootstrap val (Model 4, semua 143 kandidat) |
|---|---|
| BloodMNIST | awal w=0,8 k=5 α=5: 615; akhir w=0,9: 161; awal w=0,8 k=5 α=1: 85; awal w=0,9 k=2 α=3: 37; sisanya di w 0,2 sampai 0,9 |
| PathMNIST | akhir w=0,4: 578; akhir w=0,3: 233; awal w=0,5 k=2 α=1: 105; awal w=0,5 k=2 α=3: 36; sisanya di w 0,2 sampai 0,6 |

Bobot persis yang terpilih bergantung pada sampel val, tetapi arah pilihannya stabil: kandidat w = 1 (Model 3 tanpa HSV) terpilih 0 kali dari 1.000 di kedua subset. Pada PathMNIST, ACC@1 val sudah jenuh (98,97 sampai 99,67 untuk w 0,1 sampai 1,0), sehingga selisih antarkandidat hanya beberapa puluh kueri dari 10.004.

### 2.3 Per Kelas

| Subset | Kelas dengan kenaikan ACC@1 terbesar (Model 3 S2 ke Model 4) | Kelas yang turun |
|---|---|---|
| BloodMNIST | granulosit imatur 91,88 ke 95,16; eritroblas 95,82 ke 97,75; monosit 94,72 ke 96,13 | tidak ada |
| PathMNIST | stroma kanker 68,88 ke 78,86; otot polos 84,63 ke 90,03; debris 95,87 ke 99,12; mukus 95,17 ke 97,20 | mukosa normal 96,76 ke 96,36 |

HSV paling membantu tepat pada pasangan kelas yang paling sering tertukar di analisis 08 (granulosit imatur dengan neutrofil; stroma kanker dengan otot polos).

### 2.4 Kurva Test terhadap w (Pasca-Seleksi)

Tidak dipakai untuk memilih. Gambar: `gambar/model4_kurva_<jenis>_<subset>.png`; data: `model4_kurva_w_<subset>.json`.

| Subset, jenis | w terpilih val | ACC@1 test pada w itu | w terbaik test | ACC@1 test terbaik |
|---|---|---|---|---|
| BloodMNIST, akhir | 0,9 | 97,72 | 0,8 | 98,04 |
| BloodMNIST, awal (k=5, α=5) | 0,8 | 97,75 | 0,7 | 97,95 |
| PathMNIST, akhir | 0,4 | 95,38 | 0,4 | 95,38 |
| PathMNIST, awal (k=2, α=1) | 0,5 | 95,04 | 0,5 | 95,04 |

Pilihan val berjarak paling jauh 0,32 poin ACC@1 dari nilai terbaik test. Pada PathMNIST fusi akhir, mAP penuh test turun monoton dari 79,51 (w = 0,9) ke 67,18 (w = 0,4) dan 44,38 (w = 0); val menunjukkan pola yang sama (75,29 ke 60,91). Kriteria ACC@1 val menentukan pertukaran ini; dengan kriteria mAP val, fusi akhir PathMNIST akan memilih w = 1,0 (Model 3).

### 2.5 Perbandingan dengan Mahbod dkk. (2025) Beserta CI

Nilai Mahbod dkk. (2025) adalah titik tanpa data per kueri, sehingga uji berpasangan tidak mungkin; tabel ini hanya menandai posisi nilai pembanding terhadap CI penelitian ini (`tabel4_ci.json`).

| Subset | Model | mAP@5 | mMV@5 | ACC@1 |
|---|---|---|---|---|
| BloodMNIST | Model 3 S2 | UNI (97,05) di dalam CI | UNI (96,90) di dalam CI | UNI (96,78) di dalam CI |
| BloodMNIST | Model 4 | UNI di bawah batas bawah CI (97,77) | UNI di bawah batas bawah CI (97,57) | UNI di bawah batas bawah CI (97,28) |
| PathMNIST | Model 3 S2 | CONCH (95,73) dan UNI (96,61) di atas CI | CONCH (95,43) dan UNI (96,71) di atas CI | CONCH (94,96) dan UNI (96,36) di atas CI |
| PathMNIST | Model 4 | CONCH di bawah CI; UNI di atas batas atas CI (96,58) | CONCH di bawah CI; UNI di dalam CI | CONCH di dalam CI; UNI di atas CI |

Model 4 BloodMNIST melampaui ketiga nilai UNI di luar variasi sampel kueri. Model 4 PathMNIST menyamai CONCH pada ACC@1, melampaui CONCH pada mAP@5 dan mMV@5, dan masih di bawah UNI pada ACC@1 dan mAP@5.

### 2.6 Catatan Asal-Usul

Gagasan fusi HSV muncul pada analisis 08 setelah hasil test terlihat. Data val sendiri sudah mendukungnya: pada BloodMNIST, HSV val ACC@1 94,22 melampaui BiomedCLIP S2 (93,11) dan DINOv2 S2 (91,94). Protokol notebook 10 menghapus kebocoran dalam pemilihan konfigurasi, tetapi asal-usul hipotesis tetap perlu disebut di bab hasil.

## 3. Macenko Berpengaman (S3m, PathMNIST)

### 3.1 Mekanisme Kegagalan dan Aturan

Diagnosis atas 251 citra S3 rusak (beda rata-rata dengan S1 lebih dari 80 tingkat abu-abu) menemukan dua mekanisme. (1) Debris test (CRC-VAL-HE-7K) berwarna ungu terang dengan kanal biru jenuh (rata-rata RGB sekitar 188, 73, 251): densitas optik biru mendekati 0, fit dibangun dari 1 sampai 3% piksel, vektor noda mendapat komponen negatif, dan `maxC` hematoksilin sangat kecil (0,05 sampai 0,44 pada contoh yang diperiksa), sehingga konsentrasi diperbesar sampai 30 kali dan citra menjadi putih berbintik. (2) Latar gelap: semua piksel lolos ambang densitas optik, `maxC` 4 sampai 9,5 (rujukan 1,59 dan 0,97), sehingga citra dicerahkan atau berpola kotak.

Aturan S3m (`praproses.macenko_layak`), ditetapkan dari mekanisme ini sebelum metrik temu kembali S3m dihitung: citra dibiarkan asli bila ada komponen densitas optik negatif pada vektor noda, atau bila faktor skala konsentrasi `ref/maxC` salah satu noda di luar [0,5; 2]. Aturan tidak memakai label. S3 lama tetap tereproduksi persis (2.048 citra per split, beda maksimum 0).

| Split | Citra | Ditolak pengaman | Tanpa fit (< 50 piksel jaringan) | Beda > 80, S3 lalu S3m | Beda > 40, S3 lalu S3m |
|---|---|---|---|---|---|
| train | 89.996 | 5.414 (6,0%) | 1.322 | 113 lalu 0 | 1.659 lalu 268 |
| val | 10.004 | 607 (6,1%) | 152 | 19 lalu 0 | 196 lalu 31 |
| test | 7.180 | 550 (7,7%) | 18 | 119 lalu 0 | 239 lalu 2 |

Citra yang ditolak hampir seluruhnya non-jaringan atau berjaringan tipis: train latar 3.239, adiposa 992, debris 744, mukus 276; kelas jaringan padat 0 sampai 62 per kelas (limfosit 0). Gambar: `gambar/contoh_s3m.png` (baris S1, S3, S3m).

### 3.2 Verifikasi Fitur S3m

Setiap citra S3m identik dengan citra S3 (dinormalisasi di keduanya) atau citra S1 (dibiarkan asli), sehingga setiap fitur S3m punya kembaran dari ekstraksi terpisah (fitur S3, atau fitur S2 dengan TTA yang sama). Untuk 107.180 citra dan lima fitur (klasik, DenseNet121, BiomedCLIP, DINOv2 CLS, DINOv2 rata-rata patch), kosinus minimum 0,99981 dan tidak ada yang di bawah 0,999 atau tak hingga (`cek_kembar_s3m.json`). Pengecekan ini sekaligus memverifikasi fitur S2 dan S3 PathMNIST dari notebook 06.

### 3.3 Hasil

| Metode | Val S2 / S3 / S3m | Test S2 / S3 / S3m | Test pada 550 citra ditolak, S2 / S3 / S3m | McNemar S3m lawan S3 |
|---|---|---|---|---|
| Klasik (Gabungan klasik) | 95,56 / 93,14 / 93,30 | 76,81 / 69,47 / 72,69 | 95,82 / 60,00 / 97,82 | p = 2,5 × 10⁻³⁶ |
| DenseNet121 | 98,02 / 97,57 / 97,66 | 88,98 / 86,74 / 87,47 | 98,18 / 88,73 / 98,73 | p = 5,3 × 10⁻⁹ |
| BiomedCLIP | 98,06 / 97,49 / 97,52 | 94,04 / 91,60 / 92,08 | 95,45 / 89,27 / 94,18 | p = 2,7 × 10⁻⁴ |
| Model 1 (DINOv2) | 98,20 / 97,93 / 97,95 | 89,48 / 87,05 / 87,66 | 91,27 / 85,09 / 89,27 | p = 0,056 |
| Model 2 (fusi) | 98,97 / 98,57 / 98,58 | 93,89 / 91,70 / 91,66 | 96,73 / 92,36 / 95,82 | p = 0,90 |
| Model 3 (fusi + DBA, αQE) | 98,97 / 98,55 / 98,50 | 93,57 / 91,69 / 91,98 | 96,91 / 93,27 / 96,18 | p = 0,26 |

Pada citra yang ditolak pengaman, S3m memulihkan hampir seluruh kerugian S3. Pada 6.630 citra test lainnya, ACC@1 Model 3 hampir sama antara S3 dan S3m (91,55 dan 91,63) dan tetap 1,7 poin di bawah S2 (93,29); kerugian per kelas terbesar ada pada stroma kanker (S2 68,9, S3 60,8, S3m 62,2), otot polos (84,6, 78,4, 78,0), dan limfosit (97,2, 94,3, 93,4). S3m tetap di bawah S2 pada val untuk keenam metode, sehingga pemilihan model usulan tidak berubah. Satu catatan: mAP penuh Model 3 S3m (79,52) melampaui S2 (78,42), dengan parameter terpilih berbeda (token rata-rata patch, k = 5, α = 5). Data: `s3_lawan_s3m.json`, `../*_pathmnist_s3m.json`, notebook di `notebook_s3m/`.

## 4. Pergeseran Domain Val ke Test

Data: `pergeseran_domain.json`, `statistik_warna.json`. Kemiripan top-1 = kosinus kueri terhadap item galeri terdekat.

| Subset | Embedding | Median top-1 val / test | AUROC top-1 untuk kueri benar, val / test |
|---|---|---|---|
| BloodMNIST | Model 2 S2 | 0,985 / 0,985 | 0,63 / 0,63 |
| BloodMNIST | Model 3 S2 | 0,999 / 0,999 | 0,73 / 0,71 |
| PathMNIST | Model 2 S2 | 0,964 / 0,939 | 0,78 / 0,48 |
| PathMNIST | Model 3 S2 | 0,992 / 0,985 | 0,73 / 0,56 |

Pada PathMNIST, kemiripan top-1 turun di test dan kehilangan kemampuan membedakan kueri benar dari salah; pada BloodMNIST keduanya stabil. Temu kembali selektif dengan ambang persentil 5 kemiripan top-1 val Model 3 S2 mempertahankan 95% kueri val, tetapi hanya 76,4% kueri test PathMNIST (BloodMNIST 94,3%). Kueri PathMNIST yang diterima memiliki ACC@1 94,28 dan yang ditolak 91,25, selisih kecil dibanding BloodMNIST (97,05 lawan 88,27). Kesalahan PathMNIST bersifat yakin: 93,3% kueri stroma kanker (ACC@1 68,9) dan 92,7% kueri otot polos (84,6) lolos ambang, sedangkan mukus (ACC@1 95,2) hanya 49,5%.

Statistik warna menjelaskan sumber pergeseran. Jarak RGB rata-rata per kelas antara train dan test adalah 19,8 pada PathMNIST (train ke val 0,7) dan 0,6 pada BloodMNIST. Perubahan terbesar ada pada debris (B rata-rata 178 ke 210, saturasi 95 ke 137), latar (lebih gelap, 157, 112, 158 ke 123, 79, 134), dan kelas jaringan yang lebih jenuh di test (saturasi otot polos 90 ke 102, stroma kanker 85 ke 93, epitel adenokarsinoma 89 ke 95). Pergeseran ini konsisten dengan runtuhnya baseline klasik (val 95,56, test 76,81) dan dengan kegagalan Macenko pada debris test.

## 5. Stabilitas GPU dan Verifikasi Ulang

Clock memori RTX 3050 terbaca 7.601 MHz, di atas batas resmi 7.001 MHz. Saat dua proses GPU berjalan bersamaan (ekstraksi S3m dan notebook 10), GPU sesekali memberi nilai rusak: satu dari enam kNN identik berisi 57 kemiripan mustahil, dan run pertama notebook 10 menghasilkan 7 nilai grid PathMNIST yang menyimpang (3 kasar dengan ACC@1 10,41; 4 halus pada mAP sampai 0,05 poin). Hitung ulang terpisah pada GPU tanpa beban lain mengonfirmasi nilai run kedua untuk 6 dari 7 nilai tersebut (yang ketujuh konsisten dengan kandidat tetangganya); pilihan dan seluruh angka test Model 4 identik pada kedua run, dan run kedua adalah yang disimpan.

`medret` kini menghitung ulang potongan GPU yang melanggar sifat pasti: kemiripan vektor satuan berada di [-1, 1], peringkat penuh memuat setiap item galeri sekelas tepat sekali, dan metrik per kueri berada di [0, 1]. Pengecekan ini tidak mendeteksi kesalahan kecil yang tetap di dalam rentang, sehingga notebook 12 menghitung ulang seluruh sel dari fitur tersimpan: 42 sel, 1.414 metrik val, test, varian, dan grid, beda maksimum 0, pilihan parameter sama di semua sel, 0 hitung ulang dipicu (`verifikasi_ulang.json`). Bersama cek kembar fitur S3m, angka Tabel 3, Tabel 4, dan S3m dianggap tidak terdampak. Untuk run berikutnya, clock memori GPU sebaiknya dikembalikan ke default dan proses GPU tidak dijalankan bersamaan.

## 6. Implikasi untuk Bab Hasil

- Model 4 memenuhi protokol seleksi yang sama dengan Model 1 sampai 3 dan memiliki ACC@1 val tertinggi di kedua subset, sehingga menurut protokol ia menjadi model usulan. Bila Model 4 diadopsi, bab hasil perlu menyebut asal-usul hipotesis (bagian 2.6) dan pertukaran mAP penuh PathMNIST (bagian 2.4).
- Narasi S3 dapat dipertahankan dan diperkuat: kegagalan Macenko sudah diperbaiki dan diverifikasi, dan normalisasi warna tetap merugikan karena memperbesar kebingungan stroma kanker dan otot polos.
- Pergeseran domain PathMNIST kini terukur dengan tiga indikator (jarak warna, kemiripan top-1, AUROC) dan menjelaskan mengapa ACC@1 val (98,97) jauh di atas test (93,57).

## Berkas

| Berkas | Isi |
|---|---|
| `../../09_s3m_macenko.ipynb`, `cek_s3m.json`, `status_s3m.npz`, `gambar/contoh_s3m.png` | Aturan, pembuatan, dan diagnosis S3m |
| `notebook_s3m/01` sampai `06`, `../*_pathmnist_s3m.json`, `../perquery/*_pathmnist_s3m.npz` | Ekstraksi dan evaluasi S3m dengan notebook 01 sampai 06 tanpa perubahan |
| `../../10_model4_hsv.ipynb`, `model4_*.json`, `tabel4_ci.json`, `gambar/model4_kurva_*.png`, `../model4_fusi_hsv_*_s2.json` | Model 4 |
| `../../11_s3m_pergeseran_domain.ipynb`, `cek_kembar_s3m.json`, `s3_lawan_s3m.json`, `pergeseran_domain.json`, `statistik_warna.json` | S3 lawan S3m, verifikasi kembar, pergeseran domain |
| `../../12_verifikasi_ulang.ipynb`, `verifikasi_ulang.json` | Verifikasi ulang 42 sel |
