# Verifikasi dashboard

Bukti untuk V1–V6. Semua perintah dijalankan dari akar repo.

## V1 — angka bisa dihitung ulang dari db

`python dashboard/skrip/verifikasi_v1v2.py`

```
V1: 26 sel, 130 angka, gagal=0, beda vs rujukan=33
```

26 sel = 13 sel BloodMNIST + 13 sel PathMNIST (termasuk baseline klasik dan Model 4).
Kelima metrik tiap sel (ACC@1, ACC@5, mMV@5, mAP@5, P@10) dihitung ulang dari `db/<subset>/topk/*.npz`
dengan kode yang sama seperti riset (`bangun_db/metrik.py`). Hasilnya **0 selisih** terhadap angka
yang tersimpan di `db/metrik.json`: papan angka di halaman berasal dari top-k, bukan dari salinan.

33 angka berbeda dari `rujukan/angka_rujukan.json` (selisih 0,0029–0,418 poin). Selisih terbesar ada di
Model 4 BloodMNIST S2 (ACC@5 −0,4093, P@10 −0,4180); ACC@1 sel itu hanya berbeda satu kueri
(97,7200 lawan 97,7492). Penyebabnya pembulatan float32: notebook riset berjalan di GPU dengan TF32,
sedangkan db dibangun ulang di CPU. Rumus dan fitur identik — sudah diperiksa ulang terhadap sel
notebook dan `medret.py`. Semua sel lain di bawah 0,09 poin.

## V2 — daftar top-10 sama dengan analisis riset

Dibandingkan dengan `eksperimen/lokal/hasil/analisis/topk_*.npz` (kedua arah). Folder analisis riset
hanya menyimpan empat sel, jadi hanya sel-sel itu yang bisa dibandingkan daftar tetangganya:

| Subset | Sel | Baris beda | Fraksi | Himpunan identik (hanya urutan) | Ukuran selisih himpunan |
| --- | --- | --- | --- | --- | --- |
| BloodMNIST | biomedclip_s2 | 43 dari 3421 | 1,26% | 34 dari 43 | 2 indeks |
| BloodMNIST | klasik_s1 | 7 dari 3421 | 0,20% | 6 dari 7 | 2 indeks |
| PathMNIST | biomedclip_s2 | 14 dari 7180 | 0,20% | 11 dari 14 | 2 indeks |
| PathMNIST | klasik_s1 | 9 dari 7180 | 0,13% | 6 dari 9 | 2 indeks |

Untuk semua indeks yang muncul di kedua daftar, skor kemiripan **identik** (selisih 0,0). Pada baris
yang berbeda, 79–86% himpunannya sama persis (hanya urutan yang bertukar); sisanya berbeda paling banyak
dua posisi, di batas peringkat 10, yaitu tetangga dengan skor sama yang urutannya ditentukan pembulatan
float32. Bukan perbedaan isi.

Sel Model 3, Model 2, Model 1 dan DenseNet tidak ada di folder analisis riset, jadi untuk sel-sel itu
bukti angkanya adalah V1 (hitung ulang dari top-k) dan perbandingan terhadap `angka_rujukan.json`.

## V3 — inferensi CPU sama dengan fitur riset

`python v3.py` (dokumentasi: `dashboard/app/inferensi.py`)

- 200 citra uji pertama tiap subset, satu per satu lewat jalur unggahan (`buka_berkas` →
  `siapkan_baku` → `fitur_untuk`), 584 detik untuk 400 citra.
- Kosinus terhadap fitur S2 tersimpan, nilai **terendah** dari 200 citra: BloodMNIST dinov2 0,999995 /
  biomedclip 1,0 / densenet121 0,999987; PathMNIST 0,999998 / 1,0 / 0,999998. Semua ≥ 0,999.
- Klasik: selisih maksimum **0,0** (identik bit-per-bit, 360 dimensi + HSV 128 dimensi).
- `torch` tidak ada di `sys.modules` saat modul diimpor (dimuat malas), ada setelah inferensi pertama.
- Waktu per citra **1,45 detik** (BloodMNIST 224 px) dan **1,43 detik** (PathMNIST 128 px) dengan empat
  benang CPU, termasuk memuat model pada citra pertama.
- Penolakan: kosong, teks bukan gambar, PDF, dan berkas > 5 MB semuanya ditolak dengan
  `GambarDitolak` dan pesan singkat berbahasa Indonesia.

### Catatan kejujuran: galeri float16 dan tetangga berskor hampir sama
Galeri disimpan float16 (keputusan desain, hemat 680 MB). Pada 200 citra yang diuji, indeks tetangga
peringkat 1 dari jalur unggahan sama dengan daftar tersimpan pada **98,5%** (BloodMNIST) dan **99,5%**
(PathMNIST) kueri; **kelas** tetangga teratas sama pada **99,5%** dan **100%**. Penyebabnya: jarak skor
top-1 dan top-2 punya median hanya 0,0014, sedangkan float16 menggeser tiap komponen sampai 0,008.
Jadi bila citra uji yang sama dibuka lewat halaman Coba dan lewat unggahan, tetangga ke-2 dan seterusnya
bisa bertukar urutan tanpa mengubah kelas, dan angka metrik di Beranda/Hasil tidak terpengaruh (angka itu
dihitung dari top-k float32 saat build, lihat V1). Tidak diperbaiki dengan menaikkan galeri ke float32
karena menambah 680 MB pada db 1,8 GB.

## V4 — unggahan lewat HTTP

Dijalankan sebagai bagian `pytest` (rute `/coba/unggah`):

- PNG 64×64 diterima, balasan berisi kartu hasil (`id="isi-hasil"`).
- Berkas kosong, teks bukan gambar, dan berkas > 5 MB ditolak dengan status 422 dan `role="alert"`.
- JPEG 7000×6000 (42 MP) ditolak karena melewati batas 40 MP.
- Tidak ada berkas sementara yang ditinggalkan: citra dibaca dari memori, tidak ditulis ke disk.

## V5 — kecepatan dan RAM

`python v5.py` (uvicorn sungguhan di port 8077, satu proses, `DASH_THREADS=2`):

| Rute | Waktu | Respons | RSS proses |
| --- | --- | --- | --- |
| `/` | 0,003 s | 25,7 KB | 64,8 MB |
| `/coba` | 0,006 s | 14,5 KB | 65,4 MB |
| `/bandingkan` | 0,014 s | 18,5 KB | 66,9 MB |
| `/rerank` | 0,002 s | 10,9 KB | 67,2 MB |
| `/hasil` | 0,003 s | 13,3 KB | 67,7 MB |
| `/sehat` | 0,011 s | 2 B | 67,7 MB |
| `/gambar/bloodmnist/test/0.webp` | 0,002 s | 1,9 KB | 67,8 MB |

Tanpa unggahan, server tinggal di ±68 MB karena galeri dibaca sebagai memmap. Inferensi unggahan
menambah ±1,1 GB saat model dimuat (torch + tiga backbone), sekali per proses.

## V6 — tampilan

**Tidak terverifikasi.** Playwright tidak bisa dipakai di mesin ini: unduhan Chromium diblokir
(`spawn EPERM`) dan driver Playwright tidak dapat menjalankan `node.exe` (`WinError 5`).
Tidak ada tangkapan layar 1280×900 / 390×844. Yang diuji sebagai gantinya: setiap rute membalas 200
lewat HTTP sungguhan, header CSP `script-src 'self'` terpasang, tidak ada skrip atau atribut
`onclick` di templat (semua perilaku ada di `app/static/app.js`), dan setiap tautan internal di
kelima halaman dibuka oleh uji `test_semua_tautan_terbuka` (tidak ada 404).

## Uji otomatis

```
25 passed in 10.00s
```

`python -m pytest dashboard/tests -q` — V1 (angka dari top-k, bentuk top-k), V2 (naik S1→S2),
rute 200, angka halaman = `db/metrik.json`, unggahan diterima/ditolak, header keamanan,
templat tanpa angka metrik, dan semua tautan internal terbuka.
