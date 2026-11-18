# Hasil Lengkap Eksperimen MedMNIST+ (S1, S2, S3; BloodMNIST dan PathMNIST)

Galeri = train, parameter (token DINOv2, k, α) dipilih dengan kueri validasi, kueri akhir = test yang dipakai sekali. BloodMNIST 224 px: 11.959 galeri, 1.712 validasi, 3.421 test. PathMNIST 128 px (diperbesar bikubik ke 224 px): 89.996 galeri, 10.004 validasi, 7.180 test. S1 BloodMNIST dijalankan di CPU, sisanya di GPU T4 Google Colab dengan kode yang sama (kode/). Token CLS terpilih pada validasi di keenam kombinasi subset dan skenario. Semua angka dalam persen.

## Tabel 3. Hasil pengujian per skenario

### BloodMNIST 224 px

| Skenario | Model | ACC@1 | ACC@5 | mMV@5 | mAP@5 | P@10 | mAP penuh | k, α |
|---|---|---|---|---|---|---|---|---|
| S1 asli | DenseNet121 | 85,56 | 97,14 | 90,56 | 88,30 | 79,92 | 39,82 |  |
|  | BiomedCLIP | 91,49 | 98,42 | 93,89 | 93,15 | 88,22 | 53,50 |  |
|  | Model 1 (DINOv2) | 89,51 | 98,39 | 93,57 | 91,71 | 84,46 | 41,49 |  |
|  | Model 2 (fusi) | 94,33 | 99,36 | 96,43 | 95,57 | 91,59 | 52,82 |  |
|  | Model 3 (fusi + DBA, αQE) | 95,26 | 98,54 | 96,05 | 96,27 | 94,48 | 74,17 | 20, 3 |
| S2 TTA | DenseNet121 | 90,85 | 98,28 | 94,01 | 92,34 | 85,78 | 42,67 |  |
|  | BiomedCLIP | 94,65 | 99,01 | 96,05 | 95,60 | 91,62 | 58,57 |  |
|  | Model 1 (DINOv2) | 91,32 | 98,92 | 95,32 | 93,38 | 87,27 | 44,02 |  |
|  | Model 2 (fusi) | 95,79 | 99,62 | 97,28 | 96,71 | 93,32 | 56,02 |  |
|  | Model 3 (fusi + DBA, αQE) | 96,52 | 98,89 | 97,31 | 97,22 | 95,62 | 73,20 | 10, 5 |
| S3 praproses + TTA | DenseNet121 | 86,96 | 97,52 | 90,97 | 89,19 | 79,94 | 36,36 |  |
|  | BiomedCLIP | 93,60 | 98,86 | 95,41 | 94,68 | 90,37 | 56,20 |  |
|  | Model 1 (DINOv2) | 92,02 | 98,42 | 94,62 | 93,27 | 87,35 | 46,00 |  |
|  | Model 2 (fusi) | 95,79 | 99,36 | 97,14 | 96,46 | 93,04 | 56,27 |  |
|  | Model 3 (fusi + DBA, αQE) | 95,88 | 98,86 | 97,05 | 96,79 | 95,04 | 71,46 | 5, 5 |

### PathMNIST 128 px

| Skenario | Model | ACC@1 | ACC@5 | mMV@5 | mAP@5 | P@10 | mAP penuh | k, α |
|---|---|---|---|---|---|---|---|---|
| S1 asli | DenseNet121 | 85,72 | 95,43 | 88,73 | 88,58 | 84,48 | 58,20 |  |
|  | BiomedCLIP | 92,30 | 97,73 | 94,19 | 93,94 | 91,50 | 70,55 |  |
|  | Model 1 (DINOv2) | 88,33 | 96,75 | 90,74 | 90,80 | 86,83 | 58,06 |  |
|  | Model 2 (fusi) | 93,01 | 98,61 | 95,04 | 94,67 | 92,34 | 70,37 |  |
|  | Model 3 (fusi + DBA, αQE) | 93,36 | 96,24 | 94,46 | 94,26 | 93,36 | 80,41 | 5, 5 |
| S2 TTA | DenseNet121 | 88,97 | 96,56 | 90,91 | 91,14 | 87,34 | 61,16 |  |
|  | BiomedCLIP | 94,04 | 97,99 | 95,28 | 95,11 | 93,00 | 73,50 |  |
|  | Model 1 (DINOv2) | 89,47 | 97,05 | 92,19 | 91,67 | 88,42 | 60,27 |  |
|  | Model 2 (fusi) | 93,90 | 98,44 | 95,49 | 95,20 | 93,28 | 72,23 |  |
|  | Model 3 (fusi + DBA, αQE) | 93,55 | 96,98 | 94,71 | 94,91 | 94,03 | 78,42 | 2, 5 |
| S3 praproses + TTA | DenseNet121 | 86,74 | 95,85 | 88,58 | 89,25 | 85,22 | 59,99 |  |
|  | BiomedCLIP | 91,60 | 97,52 | 93,75 | 93,36 | 90,79 | 68,49 |  |
|  | Model 1 (DINOv2) | 87,03 | 96,13 | 90,03 | 89,86 | 86,08 | 59,56 |  |
|  | Model 2 (fusi) | 91,70 | 97,55 | 93,31 | 93,27 | 90,68 | 69,57 |  |
|  | Model 3 (fusi + DBA, αQE) | 91,71 | 95,39 | 92,72 | 92,83 | 91,54 | 77,95 | 5, 3 |

## Tabel 4. Perbandingan model usulan dengan state of the art

Model usulan dipilih dengan aturan pemilihan model, yaitu konfigurasi dengan ACC@1 validasi tertinggi: Model 3 pada S2 untuk kedua subset (validasi BloodMNIST 96,73, PathMNIST 98,96).

| Model | Sumber | Blood mAP@5 | Blood mMV@5 | Blood ACC@1 | Path mAP@5 | Path mMV@5 | Path ACC@1 |
|---|---|---|---|---|---|---|---|
| DenseNet121 | Mahbod dkk. [4] | 87,43 | 89,82 | 84,41 | 87,23 | 87,52 | 84,19 |
| BiomedCLIP | Mahbod dkk. [4] | 93,15 | 93,89 | 91,49 | 93,92 | 94,21 | 92,34 |
| CONCH | Mahbod dkk. [4] | 95,16 | 95,64 | 93,92 | 95,73 | 95,43 | 94,96 |
| UNI | Mahbod dkk. [4] | 97,05 | 96,90 | 96,78 | 96,61 | 96,71 | 96,36 |
| Model usulan (Model 3, S2) | Penelitian ini | 97,22 | 97,31 | 96,52 | 94,91 | 94,71 | 93,55 |

## Uji McNemar ACC@1 (Model 3 terhadap pembanding, skenario yang sama)

| Subset, skenario | DenseNet121 | BiomedCLIP | Model 1 | Model 2 |
|---|---|---|---|---|
| BloodMNIST S1 | p = 4,0 × 10⁻⁵³ | p = 4,6 × 10⁻¹⁵ | p = 1,5 × 10⁻²⁶ | p = 0,027 |
| BloodMNIST S2 | p = 3,5 × 10⁻²⁸ | p = 4,5 × 10⁻⁶ | p = 9,0 × 10⁻³⁰ | p = 0,041 |
| BloodMNIST S3 | p = 1,3 × 10⁻⁵² | p = 4,8 × 10⁻⁷ | p = 1,3 × 10⁻¹⁶ | p = 0,87 |
| PathMNIST S1 | p = 3,1 × 10⁻⁶⁹ | p = 0,0009 | p = 5,3 × 10⁻⁴⁰ | p = 0,22 |
| PathMNIST S2 | p = 4,7 × 10⁻³⁰ | p = 0,12 (BiomedCLIP lebih tinggi) | p = 1,9 × 10⁻²⁹ | p = 0,17 (Model 2 lebih tinggi) |
| PathMNIST S3 | p = 7,4 × 10⁻³³ | p = 0,77 | p = 1,7 × 10⁻³³ | p = 1,0 |

Interval kepercayaan 95% (bootstrap 1.000 sampel) ACC@1 model usulan: BloodMNIST S2 95,88 sampai 97,11; PathMNIST S2 92,95 sampai 94,11. Nilai lengkap untuk setiap baris ada di berkas JSON.

## Temuan

1. Reproduksi pembanding setara dengan Mahbod dkk. [4] pada kedua subset. BiomedCLIP S1 BloodMNIST identik (91,49; 93,89; 93,15) dan PathMNIST berselisih paling besar 0,04 poin (92,30; 94,19; 93,94 terhadap 92,34; 94,21; 93,92). DenseNet121 lebih tinggi 1,15 poin (Blood) dan 1,53 poin (Path) ACC@1.
2. BloodMNIST: model usulan melampaui UNI pada mAP@5 (97,22 terhadap 97,05) dan mMV@5 (97,31 terhadap 96,90), dan berada 0,26 poin di bawah UNI pada ACC@1 (96,52 terhadap 96,78). UNI adalah model khusus histopatologi dengan akses terbatas, sedangkan model usulan memakai dua model terbuka tanpa pelatihan.
3. PathMNIST: model usulan (93,55) berada di bawah CONCH (94,96) dan UNI (96,36), dan pada S2 juga di bawah BiomedCLIP saja (94,04; selisih tidak signifikan, p = 0,12). Fusi dan re-ranking menaikkan ACC@1 secara signifikan hanya pada S1 terhadap BiomedCLIP (93,36 terhadap 92,30; p = 0,0009).
4. Pada PathMNIST, ACC@1 validasi (98,6 sampai 99,0) jauh di atas ACC@1 test (91,7 sampai 93,6). Validasi berasal dari NCT-CRC-HE-100K seperti galeri, sedangkan test berasal dari CRC-VAL-HE-7K [37], [38], sehingga k dan α yang optimal pada validasi tidak berpindah ke test. Contohnya, αQE saja memberi ACC@1 test 93,70 pada S1, lebih tinggi dari Model 3 (93,36), tetapi konfigurasi itu tidak terpilih karena pemilihan dilakukan pada validasi.
5. TTA dihedral (S2) menaikkan ACC@1 semua model pada BloodMNIST (DenseNet121 +5,29; BiomedCLIP +3,16; Model 1 +1,81; Model 2 +1,46; Model 3 +1,26) dan PathMNIST (+3,25; +1,74; +1,14; +0,89; +0,19). Kenaikan mengecil pada model yang sudah kuat.
6. Praproses warna (S3) tidak memperbaiki model usulan. Pada BloodMNIST, CLAHE menurunkan ACC@1 Model 3 dari 96,52 (S2) ke 95,88, juga DenseNet121 dan BiomedCLIP, tidak mengubah Model 2 (95,79), dan hanya menaikkan Model 1 (91,32 ke 92,02). Pada PathMNIST, Macenko menurunkan ACC@1 semua model dibanding S2, misalnya Model 3 dari 93,55 ke 91,71, dan untuk BiomedCLIP, Model 1, Model 2, dan Model 3 hasilnya bahkan di bawah S1. Hasil PathMNIST sejalan dengan Rodrigues dkk. [40] bahwa warna pada data sumber PathMNIST membawa informasi kelas yang berkurang setelah normalisasi stain.
7. Re-ranking selalu menaikkan mAP penuh (BloodMNIST +15,2 sampai +21,4 poin; PathMNIST +6,2 sampai +10,0 poin terhadap Model 2) dan P@10, tetapi menurunkan ACC@5 di semua kombinasi dan mMV@5 di lima dari enam kombinasi. Re-ranking memperbaiki urutan seluruh daftar, sedangkan keuntungan di peringkat pertama kecil.
8. Kelas tersulit PathMNIST adalah stroma terkait kanker (ACC@1 Model 3 S2 68,6) dan otot polos (84,6), dua kelas jaringan ikat yang teksturnya mirip.
9. Histogram warna HSV saja memberi ACC@1 93,95 pada BloodMNIST S1, sehingga keunggulan model usulan atas fitur klasik sederhana adalah 2,57 poin (S2). Hal ini perlu dibahas sebagai keterbatasan BloodMNIST sebagai benchmark.

## Berkas

hasil/{bloodmnist,pathmnist}_{s1,s2,s3}.json (semua metrik, CI, grid validasi, McNemar), hasil/*_perquery_acc1.npz (benar/salah per kueri), hasil/Ringkasan_Hasil_BloodMNIST_S1.md (rincian S1 BloodMNIST dan ablasi), kode/.
