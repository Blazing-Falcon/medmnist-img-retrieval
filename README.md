# Temu Kembali Citra Medis Zero-Shot dengan DINOv2 dan Re-ranking Query Expansion pada MedMNIST+

Diberikan satu citra medis sebagai kueri, sistem mencari citra paling mirip di galeri. Semua ekstraktor fitur dipakai apa adanya (zero-shot), tanpa pelatihan ulang. Penelitian ini menguji apakah DINOv2, yang tidak dilatih khusus untuk citra medis, dapat bersaing dengan model fondasi medis bila digabung dengan BiomedCLIP dan diberi re-ranking.

## Metode

- Data: BloodMNIST 224 px (8 kelas sel darah) dan PathMNIST 128 px (9 kelas jaringan kolorektal) dari MedMNIST+. Galeri = train, semua parameter dipilih dengan kueri val, kueri test dipakai sekali per konfigurasi.
- Skenario: S1 citra asli, S2 rata-rata embedding 8 pandangan dihedral (TTA), S3 praproses warna (CLAHE untuk BloodMNIST, Macenko untuk PathMNIST) ditambah TTA.
- Pembanding: deskriptor klasik (HSV, LBP, GLCM), DenseNet121, dan BiomedCLIP seperti pada Mahbod dkk. (2025).
- Model 1: DINOv2-S. Model 2: fusi DINOv2-S + BiomedCLIP. Model 3: Model 2 dengan re-ranking DBA dan αQE.
- Evaluasi: ACC@1, mMV@5, mAP@5, mAP penuh, interval kepercayaan 95% bootstrap, dan uji McNemar.

## Hasil Utama

Model terpilih pada kedua subset adalah Model 3 dengan skenario S2. Angka test (persen) dari run lokal RTX 3050, dibandingkan dengan model terbaik pada Mahbod dkk. (UNI):

| Subset | Metode | ACC@1 | mMV@5 | mAP@5 | mAP penuh |
|---|---|---|---|---|---|
| BloodMNIST | Model 3, S2 | 96,55 | 97,31 | 97,21 | 73,19 |
| BloodMNIST | UNI (Mahbod dkk.) | 96,78 | 96,90 | 97,05 | |
| BloodMNIST | HSV klasik, S1 | 93,95 | 94,62 | 95,01 | 60,66 |
| PathMNIST | Model 3, S2 | 93,57 | 94,74 | 94,91 | 78,42 |
| PathMNIST | UNI (Mahbod dkk.) | 96,36 | 96,71 | 96,61 | |

- Pada BloodMNIST, Model 3 melampaui UNI pada mMV@5 dan mAP@5, dengan ACC@1 sedikit di bawahnya.
- Pada PathMNIST, Model 3 tertinggal. Akurasi val sekitar 99%, sehingga selisihnya terutama berasal dari pergeseran warna antara data val dan test.
- Re-ranking menaikkan mAP penuh jauh lebih besar daripada ACC@1.
- Model 4 (Model 3 + histogram HSV, dipilih dengan val) adalah analisis lanjutan: ACC@1 97,75 pada BloodMNIST dan 95,38 pada PathMNIST, tetapi mAP penuh PathMNIST turun 11,24 poin.

Tabel lengkap ada di `rekap/Rekap_Eksperimen_MedMNIST.xlsx`.

## Struktur

```
studi-awal/     pilot
eksperimen/     kode, notebook, dan hasil semua eksperimen
  kode/           pipeline versi Colab (praproses, ekstraksi, evaluasi)
  demo/           notebook reproduksi Mahbod dkk.
  hasil/          hasil Colab S1-S3
  lokal/          notebook 00-12 untuk run ulang di GPU lokal dan analisis lanjutan
  lengkap/        satu notebook lengkap yang bisa dijalankan di Colab
rekap/          rekap Excel seluruh hasil dan skrip pembuatnya
dashboard/      aplikasi web untuk mencoba temu kembali (FastAPI)
```

## Menjalankan

Cara paling singkat adalah membuka `eksperimen/lengkap/MedMNIST_Temu_Kembali_Lengkap.ipynb` di Google Colab dengan GPU dan menjalankannya dari atas. Data MedMNIST+ dan bobot model diunduh otomatis. Run penuh memakan sekitar 6 jam di RTX 3050; dengan `PAKAI_CACHE = True` notebook membaca fitur yang sudah diekstraksi.

Untuk menjalankan per metode di komputer sendiri, lihat `eksperimen/lokal/README.md`. Dashboard dijelaskan di `dashboard/README.md`.

## Tidak Disimpan di Repo

- Data MedMNIST+ dan fitur hasil ekstraksi (`.npy`, sekitar 4,5 GB). Keduanya dibuat ulang oleh notebook.
- PDF rujukan, karena hak cipta penerbit.

## Rujukan Utama

- A. Mahbod, N. Saeidi, S. Hatamikia, R. Woitek, "Evaluating pre-trained convolutional neural networks and foundation models as feature extractors for content-based medical image retrieval," Engineering Applications of Artificial Intelligence, vol. 150, 110571, 2025.
- J. Yang dkk., "MedMNIST+: 18x Standardized Datasets for 2D and 3D Biomedical Image Classification with Multiple Size Options," Zenodo, 2024.
