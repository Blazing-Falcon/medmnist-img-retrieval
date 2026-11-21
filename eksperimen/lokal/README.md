# Run Lokal dan Analisis Lanjutan

Notebook di folder ini menghitung ulang seluruh grid eksperimen di GPU sendiri (RTX 3050 8 GB): 6 metode × 3 skenario × 2 subset = 36 sel, lalu analisis lanjutan. Kode dan protokolnya sama dengan versi Colab di `../kode/`: galeri = train, semua pilihan dibuat dengan kueri val, kueri test dipakai sekali.

## Isi

| Berkas | Isi |
|---|---|
| `medret.py` | Modul bersama: data, ekstraksi fitur, retrieval, metrik, bootstrap CI, McNemar |
| `praproses.py`, `klasik.py` | Praproses S3 (CLAHE, Macenko) dan deskriptor klasik HSV, LBP, GLCM |
| `00_siapkan_data.ipynb` | Unduh BloodMNIST 224 px dan PathMNIST 128 px, buat citra S3, unduh bobot |
| `01` sampai `06` | Klasik, DenseNet121, BiomedCLIP, Model 1, Model 2, Model 3 |
| `07_laporan.ipynb`, `laporan.py` | Rangkuman 36 sel dan selisihnya dengan hasil Colab (`hasil/LAPORAN_HASIL_LOKAL.md`) |
| `08_analisis.ipynb`, `analisis.py` | Matriks konfusi, sensitivitas k dan α, contoh temu kembali, t-SNE, fusi HSV, efisiensi, cek Macenko |
| `09` sampai `12`, `lanjut.py` | S3m (Macenko berpengaman), Model 4 (Model 3 + HSV), pergeseran domain, verifikasi ulang 42 sel |
| `jalankan.py` | Menjalankan notebook berurutan dan menyimpan outputnya |
| `hasil/` | JSON per metode, subset, dan skenario; `perquery/` untuk McNemar; `analisis/` (notebook 08); `tahap08/` (notebook 09-12) |

## Menyiapkan Lingkungan (Windows)

```powershell
cd eksperimen\lokal
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX   # sesuaikan dengan versi CUDA dari nvidia-smi
pip install -r requirements-lokal.txt
```

`python -c "import torch; print(torch.cuda.is_available())"` harus mencetak `True`.

## Menjalankan

```powershell
python jalankan.py --batas 64                               # uji cepat: 64 citra per split, hasil ke kerja/ dan hasil_uji64/
python jalankan.py                                          # run penuh notebook 00-07
python jalankan.py --subsets bloodmnist --skenario s1       # sebagian grid
python jalankan.py --mulai 08 --sampai 12                   # analisis lanjutan
```

Data, citra S3, dan fitur disimpan di `kerja/` (tidak di-commit). Ekstraksi yang terputus dilanjutkan dari potongan terakhir (2.048 citra). Jika GPU kehabisan memori, ukuran batch diperkecil otomatis.

## Catatan Run

Perangkat: RTX 3050 8 GB, Ryzen 7 5700X, RAM 32 GB, Windows 11, Python 3.12.10, PyTorch 2.15.0+cu134. Daftar paket lengkap di `hasil/pip_freeze.txt`.

- Run penuh 20 November 2026 memakan 3 jam 31 menit. Notebook terlama: BiomedCLIP 95 menit, DenseNet121 53 menit, DINOv2 47 menit. Total ekstraksi 3,34 jam.
- Unduhan PathMNIST dari Zenodo sempat terputus. Berkas dilanjutkan dengan `curl -C -` dan dicek MD5-nya sebelum run diulang.
- Semua sel ACC@1 berbeda paling banyak 0,20 poin dari hasil Colab. Satu pilihan berbeda: Model 3 BloodMNIST S1 memilih k = 5, α = 5 (Colab k = 20, α = 3), sehingga mAP penuhnya 4,62 poin lebih rendah.
- Klasik S2 sama dengan S1 karena HSV dan GLCM tidak berubah oleh 8 transformasi dihedral (dicek di notebook 00).
- Notebook 08 berjalan 3,3 menit dari fitur tersimpan.
- Saat notebook 09-12 dijalankan, GPU sesekali menghasilkan nilai rusak ketika clock memorinya di atas standar. Sejak itu `medret.py` menghitung ulang potongan yang melanggar invarian. Verifikasi ulang 42 sel (notebook 12) memberi 1.414 metrik yang identik dengan JSON yang tersimpan.
