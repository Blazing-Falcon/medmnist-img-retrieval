# Eksperimen

Urutan pengerjaan:

1. `kode/` dan `demo/`: pipeline awal (praproses S1-S3, ekstraksi fitur, evaluasi) dan notebook yang mereproduksi Mahbod dkk. pada BloodMNIST.
2. `Eksperimen_MedMNIST_Colab.ipynb` dan `hasil/`: ekstraksi di GPU T4 Google Colab dan hasil S1-S3 untuk BloodMNIST dan PathMNIST. `hasil/Ringkasan_Hasil_Lengkap.md` berisi tabel ringkasnya.
3. `lokal/`: grid yang sama dihitung ulang di GPU lokal, ditambah baseline klasik dan analisis lanjutan. Angka akhir penelitian berasal dari `lokal/hasil/`. Lihat `lokal/README.md`.
4. `lengkap/`: semua langkah di atas dalam satu notebook yang bisa dijalankan di Colab, dengan output dari run penuh di RTX 3050. Hasilnya cocok dengan `lokal/hasil/` dalam 0,09 poin.

Fitur hasil ekstraksi (`fitur/`, `kerja/`) tidak disimpan di repo.

| Metode | Isi |
|---|---|
| Klasik | Histogram HSV, LBP, GLCM; deskriptor dipilih dengan val |
| DenseNet121 | Global average pooling, bobot ImageNet |
| BiomedCLIP | Encoder citra, pembanding dari Mahbod dkk. |
| Model 1 | DINOv2-S, token CLS atau rata-rata patch dipilih dengan val |
| Model 2 | Fusi DINOv2-S + BiomedCLIP (vektor dinormalisasi lalu digabung) |
| Model 3 | Model 2 + DBA + αQE, k dan α dipilih dengan val |
| Model 4 | Model 3 S2 + histogram HSV, analisis lanjutan |
