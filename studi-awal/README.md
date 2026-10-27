# Studi Awal (Pilot)

Pilot sebelum eksperimen utama, untuk memeriksa apakah fitur pre-trained tanpa pelatihan cukup kuat untuk temu kembali di MedMNIST+ dan apakah re-ranking membantu. Galeri = train, kueri = test, semua di CPU.

| Berkas | Isi |
|---|---|
| `extract.py` | Ekstraksi fitur DenseNet121, BiomedCLIP, DINOv2-S/B (token CLS dan rata-rata patch) |
| `evaluate.py` | ACC@1, mMV@5, mAP@5, mAP penuh, dengan dan tanpa αQE dan DBA |
| `audit_dups.py` | Audit duplikat persis dan hampir sama antara galeri dan kueri |
| `audit_pix.py` | Tetangga terdekat tingkat piksel dan kecocokan label duplikat |
| `hasil-pilot.txt` | Hasil pada BloodMNIST, BreastMNIST, dan RetinaMNIST |

```
python extract.py <folder npz> <folder fitur> bloodmnist dinov2s
python evaluate.py <folder fitur>
```

Temuan: pada BloodMNIST, BiomedCLIP mencapai ACC@1 91,5 (sama dengan Mahbod dkk.), DINOv2-S 89,5, dan gabungan DINOv2-S + BiomedCLIP 94,4 sampai 95,7 setelah DBA + αQE. RetinaMNIST terlalu sulit untuk semua fitur (ACC@1 sekitar 50), sehingga penelitian memakai BloodMNIST dan PathMNIST.
