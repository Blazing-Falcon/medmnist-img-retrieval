# Rekap Hasil

`Rekap_Eksperimen_MedMNIST.xlsx` merangkum seluruh hasil dalam 16 lembar: hasil test dan val untuk 42 sel skenario, pemilihan model, grid k dan α, ablasi, ACC@1 per kelas, uji McNemar, pembanding Mahbod dkk., Model 4, S3m, pergeseran domain, reproduksi Colab, sensitivitas k, dan efisiensi. Kolom turunan berupa rumus Excel.

Membuat ulang dari akar repo (butuh `openpyxl`):

```
python rekap/buat_rekap.py
```

Angka dibaca dari `eksperimen/lokal/hasil/` dan `eksperimen/hasil/`.
