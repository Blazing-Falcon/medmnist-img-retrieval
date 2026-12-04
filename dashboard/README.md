# Dashboard Temu Kembali Citra Medis

Situs lima halaman yang menampilkan hasil eksperimen temu kembali citra (Model 1–4 dan tiga pembanding)
pada BloodMNIST dan PathMNIST. Semua angka dibaca dari `db/`, yang dihitung ulang dari fitur riset;
templat tidak memuat angka metrik yang ditulis langsung.

## Menjalankan

Python 3.12.

```bash
cd dashboard
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python skrip/unduh_bobot.py                       # bobot DINOv2, BiomedCLIP, DenseNet121 ke db/bobot
export RISET_DIR=/path/ke/medmnist-retrieval      # akar klon riset
python -m bangun_db.bangun                        # membangun db/ (sekali)
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

`RISET_DIR` menunjuk akar klon riset; build memakai `eksperimen/lokal` bila ada, lalu
`eksperimen/lengkap`. Opsi build: `--subset pathmnist` (satu subset), `--hitung-ulang` (angka dari
top-k yang sudah ada, tanpa fitur), `--paksa` (tulis ulang berkas yang ada), `--manifest` (tulis ulang
`db/manifest.json` saja).

## Halaman

| Rute | Isi |
| --- | --- |
| `/` | Beranda: pesan utama, papan angka, ACC@1 per kelas, pasangan kelas yang tertukar |
| `/coba` | Kueri dari data uji, dari galeri (klik hasil), atau unggahan; top-5/top-10 |
| `/bandingkan` | Satu kueri, top-5 dari ketujuh metode |
| `/rerank` | Peringkat Model 2 lawan Model 3 untuk kueri yang sama |
| `/hasil` | Metrik per skenario (S1, S2, S3) dengan rujukan Mahbod dkk. (2025) |
| `/sehat` | JSON `{status, db_versi, subset, model_dimuat}` untuk health check |

## Folder

| Lintasan | Isi |
| --- | --- |
| `main.py` | Aplikasi FastAPI: rute, batas unggahan, antrean inferensi |
| `data.py` | Pembaca `db/` (metrik, top-k, galeri memmap, ubin gambar) |
| `app/cari.py` | Pencarian dari vektor kueri ke galeri, termasuk αQE untuk Model 3 dan 4 |
| `app/inferensi.py` | Ekstraksi fitur CPU untuk unggahan (torch dimuat saat dibutuhkan) |
| `app/templat/`, `app/static/` | Jinja2, CSS, htmx dan Alpine (lihat `app/static/vendor/LISENSI.md`) |
| `bangun_db/` | Build `db/` dari klon riset; `angka_rujukan*.json` angka riset untuk uji |
| `skrip/` | `unduh_bobot.py`, `v3_paritas.py` (paritas CPU), `v5_beban.py` (memori dan kecepatan) |
| `tests/` | pytest; lihat bagian Uji |
| `db/` | Hasil build, tidak di-commit |

## Konfigurasi

`config.example.toml` disalin menjadi `config.local.toml` (tidak di-commit) untuk tautan laporan/kode di Beranda. Variabel lingkungan:

| Variabel | Bawaan | Arti |
| --- | --- | --- |
| `DASH_DB` | `db` | Folder db |
| `DASH_BOBOT` | `db/bobot` | Folder bobot model |
| `DASH_THREADS` | `2` | Benang CPU torch untuk inferensi unggahan |
| `DASH_PRELOAD` | kosong | `1` memuat model saat start, bukan pada unggahan pertama |
| `DASH_UNGGAH_PER_MENIT` | `10` | Batas unggahan per alamat klien per menit |
| `DASH_PROXY` | kosong | `1` mempercayai entri paling kanan `X-Forwarded-For` sebagai alamat klien |
| `RISET_DIR` | kosong | Akar klon riset; hanya untuk build dan uji bertanda `riset` |

## Uji

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q                    # cepat: angka, rute, unggahan
python -m pytest tests -q -m riset           # top-10 terhadap berkas analisis riset (perlu RISET_DIR)
python -m pytest tests -q -m lambat          # Playwright: tata letak, konsol, alur papan ketik
```

Uji `lambat` memakai Chromium Playwright atau peramban sistem lewat `PW_CHANNEL=msedge`; set
`DASH_BUKTI=<folder>` untuk menyimpan tangkapan layar. Hasil verifikasi ada di `VERIFIKASI.md`.

## Untuk Deploy

- Python 3.12, torch CPU (baris pemasangan di atas), `pip install -r requirements.txt`.
- Salin `db/` utuh (1,9 GB, termasuk bobot model di `db/bobot`) dan periksa dengan `db/manifest.json`, yang memuat sha256 tiap
  berkas: `python -c "import json,hashlib,pathlib as p; m=json.load(open('db/manifest.json')); print([f for f,v in m['berkas'].items() if hashlib.sha256(p.Path('db',f).read_bytes()).hexdigest()!=v['sha256']] or 'cocok')"`.
- Jalankan satu proses: `python -m uvicorn main:app --host 127.0.0.1 --port 8000`. Satu proses
  sudah membatasi inferensi menjadi satu sekaligus dengan antrean tiga; menambah worker melipatgandakan RAM.
- Health check: `GET /sehat` (200, JSON).
- Hasil V5 di mesin uji (lihat `VERIFIKASI.md`): memori puncak 1,7 GB setelah model dimuat (65 MB
  sebelumnya), unggahan pertama 9 s, unggahan hangat p50 2,3 s (BloodMNIST) dan 3,5 s (PathMNIST)
  dengan `DASH_THREADS=2`, atau 1,7 s dan 3,0 s dengan 4 benang. Sediakan RAM minimal 2,5 GB.
- Unggahan dibatasi 5 MB per berkas dan 6 MiB per permintaan; samakan batas di reverse proxy
  (misalnya `client_max_body_size 6m`). Set `DASH_PROXY=1` bila berada di belakang proxy.
- TLS dan domain diurus reverse proxy.
