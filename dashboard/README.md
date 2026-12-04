# Dashboard Temu Kembali Citra Medis

Dashboard lima halaman yang menampilkan hasil eksperimen Model 1–4 pada BloodMNIST dan PathMNIST.
Semua angka dibaca dari `db/`, yang dihitung ulang dari top-k tersimpan — tidak ada angka yang
disalin dari laporan atau ditulis langsung di templat.

## Menjalankan

```bash
cd dashboard
python -m venv .venv          # sekali saja
pip install -r requirements.txt        # PyTorch CPU: lihat baris komentar di berkas itu
export RISET_DIR=/path/ke/medmnist-retrieval/eksperimen/lengkap
python -m bangun_db.bangun             # membangun db/ (sekali, perlu fitur riset)
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Buka <http://127.0.0.1:8000>. `--subset pathmnist` membangun satu dataset saja; `--hitung-ulang`
menghitung ulang angka dari top-k yang sudah ada; `--paksa` menulis ulang berkas yang ada
(tanpa itu, build melanjutkan yang terhenti).

## Halaman

| Rute | Isi |
| --- | --- |
| `/` | Beranda: pesan utama, papan angka, kenaikan S2 terhadap S1, ACC@1 per kelas |
| `/coba` | Kueri contoh dari data uji, unggah citra (CPU), sepuluh tetangga terdekat |
| `/bandingkan` | Kemenangan/kelas tiap metode untuk kueri yang sama |
| `/rerank` | Pengaruh DBA + αQE: peringkat sebelum dan sesudah re-ranking |
| `/hasil` | Tabel lengkap 26 sel dengan interval kepercayaan bootstrap |
| `/sehat` | Cek hidup (`ok`), untuk health check proxy |

## Konfigurasi

`config.example.toml` disalin menjadi `config.local.toml` (tidak di-commit). Variabel lingkungan
menang atas berkas: `DASH_DB`, `DASH_BOBOT`, `DASH_THREADS`, `DASH_PRELOAD`, `DASH_BATAS_MB`,
`DASH_PORT`, `DASH_RISET`.

- `DASH_BOBOT`: folder bobot model. Default `db/bobot` (`hf/` untuk HuggingFace, `torch/` untuk timm).
- `DASH_THREADS`: benang CPU untuk inferensi unggahan (default 2).
- `DASH_PRELOAD=1`: muat model saat start, bukan pada unggahan pertama.
- `DASH_BATAS_MB`: batas ukuran unggahan (default 5 MB, dan 40 MP dimensi).

## Data

`db/` tidak ikut di-commit (1,8 GB). Isinya per subset: `topk/*.npz` (10 tetangga per kueri uji),
`galeri/*.npy` (float16), `konfusi_*.npy`, `gambar/*.bin + *.idx.npy` (ubin WebP 96 px dan citra
asli), `contoh.json`, `meta.json`, `ambang_ood.json`, dan `metrik.json` global.

## Uji

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

`tests/` memeriksa bahwa angka metrik dapat dihitung ulang dari top-k, bahwa setiap rute membalas 200,
bahwa angka di halaman sama dengan `db/metrik.json`, bahwa unggahan sah diterima dan unggahan salah
ditolak dengan pesan, dan bahwa templat tidak memuat angka metrik yang ditulis langsung.
