# Verifikasi Dashboard

Bukti untuk V1–V6. Mesin uji: Windows 11 x64, 8 inti / 16 benang CPU, 32 GB RAM, tanpa GPU, Python 3.12.10. Riset dibaca dari klon
`medmnist-retrieval` (commit 4ca56a67, hanya dibaca). Perintah dijalankan dari `dashboard/`.

| Cek | Cara menjalankan | Hasil |
| --- | --- | --- |
| V1 angka | `pytest tests/test_metrik.py` | lulus, 46 dari 190 angka beda ≤ 1 kueri, satu pengecualian 3 kueri |
| V2 top-10 | `pytest -m riset` | lulus, semua beda adalah tetangga berskor hampir sama |
| V3 paritas CPU | `python skrip/v3_paritas.py` | kosinus ≥ 0,99998; top-1 kelas 99,5–100%; top-1 indeks 90–100% karena galeri float16 (lihat V3) |
| V4 unggahan | `pytest tests/test_unggah.py` | lulus |
| V5 memori dan kecepatan | `python skrip/v5_beban.py` | puncak 1,67 GB; unggahan hangat 1,7–3,5 s |
| V6 tampilan | `PW_CHANNEL=msedge pytest -m lambat` | lulus, 20 tangkapan layar diperiksa |

## V1 Angka Dihitung Ulang dari db

`db/metrik.json` memuat 38 sel (2 subset × S1, S2, S3 × 6 metode, ditambah Model 4 S2). Kelima metrik
tiap sel (ACC@1, ACC@5, mMV@5, mAP@5, P@10) dihitung ulang dari `db/<subset>/topk/*.npz` dengan kode
metrik riset (`bangun_db/metrik.py`) dan sama persis dengan `metrik.json`.

Terhadap angka riset (`bangun_db/angka_rujukan.json` untuk S1/S2, `angka_rujukan_s3.json` untuk S3),
144 dari 190 angka sama sampai empat desimal. 46 berbeda; semuanya paling banyak satu kueri
(100/n_uji poin: 0,0292 BloodMNIST, 0,0139 PathMNIST), kecuali satu:

| Sel | Metrik | Selisih | Dalam kueri | Penyebab |
| --- | --- | --- | --- | --- |
| BloodMNIST DenseNet121 S1 | ACC@1 | +0,0877 | 3 | Rujukan dari fitur `eksperimen/lokal` yang sudah tidak ada di disk; db memakai fitur `eksperimen/lengkap`, dan hasilnya sama persis dengan JSON run `lengkap` (85,5013) |
| PathMNIST Model 3 S2 | ACC@1, mMV@5 | −0,0140 | 1 | 52 tetangga berskor seri tepat di batas k DBA, dipecah berbeda oleh GPU dan CPU |
| 43 angka lain | semua metrik | ≤ 0,0293 | ≤ 1 | skor seri atau hampir seri (V2) |

mAP penuh Model 3 S2, dihitung dari peringkat seluruh galeri saat build: BloodMNIST 73,1940 (riset
73,1933), PathMNIST 78,4190 (riset 78,4193).

Model 4 BloodMNIST S2 kini 97,7492, sama dengan riset. Versi sebelumnya meleset 14 kueri karena galeri
fusi awal diambil sebelum DBA; penjelasan "TF32" di versi lama dokumen ini salah.

## V2 Daftar Top-10 Sama dengan Analisis Riset

Dibandingkan dengan `eksperimen/lokal/hasil/analisis/topk_*.npz`, satu-satunya sel yang disimpan riset:

| Subset | Sel | Baris beda | Himpunan sama (urutan saja) | Top-1 beda | Baris dengan \|Δsim\| > 0,001 | \|Δsim\| maks |
| --- | --- | --- | --- | --- | --- | --- |
| BloodMNIST | Model 3 S2 | 151 dari 3421 (4,41%) | 77 | 15 | 0 | 0,0010 |
| BloodMNIST | Model 2 S2 | 47 (1,37%) | 38 | 1 | 0 | 0,0005 |
| BloodMNIST | BiomedCLIP S2 | 43 (1,26%) | 34 | 2 | 0 | 0,0005 |
| BloodMNIST | Klasik S1 | 7 (0,20%) | 6 | 1 | 0 | 0,0005 |
| PathMNIST | Model 3 S2 | 29 dari 7180 (0,40%) | 18 | 3 | 6 | 0,0039 |
| PathMNIST | Model 2 S2 | 22 (0,31%) | 18 | 1 | 2 | 0,0015 |
| PathMNIST | BiomedCLIP S2 | 14 (0,19%) | 11 | 0 | 0 | 0,0005 |
| PathMNIST | Klasik S1 | 9 (0,13%) | 6 | 0 | 0 | 0,0005 |

Skor di setiap peringkat berbeda paling banyak 0,0005 (resolusi float16 di berkas riset), kecuali
delapan baris PathMNIST Model 2/3 (maks 0,0039). Baris yang berbeda adalah tetangga berskor hampir sama
yang urutannya bertukar. Model 3 BloodMNIST paling banyak bertukar karena DBA dan αQE menjumlahkan
tetangga sehingga selisih pembulatan GPU dan CPU ikut terbawa.

## V3 Inferensi CPU Sama dengan Fitur Riset

`python skrip/v3_paritas.py <keluaran.json>`. 200 citra uji per subset (benih 20261204, indeks disimpan
di keluaran `v3_paritas.py`) melewati jalur unggahan di CPU (`siapkan_baku` → `fitur_untuk` → `cari_vektor`)
dari array uint8 riset, lalu dibandingkan dengan fitur GPU riset dan top-10 tersimpan di db.

| | BloodMNIST | PathMNIST |
| --- | --- | --- |
| Kosinus DINOv2 (min / rata) | 0,999995 / 0,999999 | 0,999997 / 0,999999 |
| Kosinus BiomedCLIP | 1,0 / 1,0 | 1,0 / 1,0 |
| Kosinus DenseNet121 | 0,999987 / 0,999998 | 0,999998 / 0,999999 |
| Fitur klasik, selisih maks | 0,0 | 0,0 |
| Waktu fitur per citra (median, 2 benang) | 1,53 s | 1,53 s |

Kesamaan top-1 dan top-10 terhadap daftar tersimpan, dalam persen dari 200 kueri:

| Metode | Blood top-1 indeks | Blood top-1 kelas | Blood irisan top-10 | Path top-1 indeks | Path top-1 kelas | Path irisan top-10 |
| --- | --- | --- | --- | --- | --- | --- |
| Klasik | 90,0 | 100 | 96,3 | 97,0 | 100 | 98,5 |
| DenseNet121 | 99,0 | 100 | 99,4 | 99,0 | 100 | 99,6 |
| BiomedCLIP | 99,0 | 100 | 98,8 | 100 | 100 | 99,6 |
| Model 1 | 99,0 | 100 | 99,3 | 98,5 | 100 | 99,6 |
| Model 2 | 99,5 | 100 | 99,3 | 98,5 | 100 | 99,8 |
| Model 3 | 93,5 | 100 | 96,9 | 98,0 | 99,5 | 99,4 |
| Model 4 | 93,0 | 100 | 97,3 | 99,0 | 100 | 98,8 |

Fitur sama, jadi target kosinus ≥ 0,999 terpenuhi. Target top-1 indeks ≥ 99% **tidak** terpenuhi untuk
Klasik, Model 3, dan Model 4 BloodMNIST serta beberapa sel PathMNIST. Penyebabnya diperiksa per kueri
(keluaran `v3_paritas.py`): pada setiap kueri yang top-1-nya beda, top-1 tersimpan berada di
peringkat 2–7 hasil CPU dan selisih skornya median ≤ 0,0001, maksimum 0,0003 (satu kueri Model 4
BloodMNIST 0,0013). Itu di bawah langkah float16 di dekat 1,0 (0,0005): galeri di db disimpan float16,
sedangkan top-k tersimpan dihitung dari fitur float32 saat build. Klasik paling terdampak walau fiturnya
identik, karena histogram HSV citra darah sangat mirip satu sama lain sehingga banyak skor nyaris seri.
Kelas top-1 tetap sama pada 99,5–100% kueri, dan angka metrik di situs tidak terpengaruh karena dihitung
dari top-k float32 (V1). Menyimpan galeri float32 akan menambah sekitar 690 MB pada db.

## V4 Unggahan lewat HTTP

`tests/test_unggah.py`, dengan aplikasi sungguhan dan db penuh:

- Lima citra uji per subset diunggah sebagai PNG; top-10 dari HTTP sama dengan `hitung_unggahan` untuk
  array yang sama, di keempat metode yang diuji.
- Ditolak dengan 422 dan pesan: berkas kosong, teks bukan gambar, PNG dengan header 20000×20000,
  dan berkas 5,5 MB (batas 5 MB). Permintaan 6,5 MB ditolak 413 sebelum dibaca (batas 6 MiB).
- Tidak ada berkas yang ditulis: fungsi `tempfile` diganti agar gagal bila dipanggil, dan unggahan
  tetap berhasil (pengurai multipart menyimpan sampai 6 MiB di memori).
- Server sibuk membalas 503, batas laju per alamat membalas 429.
- Klik hasil membuat citra galeri itu menjadi kueri baru dan citra itu tidak muncul di hasilnya sendiri.

## V5 Memori dan Kecepatan

`python skrip/v5_beban.py <keluaran.json>` menjalankan uvicorn sebagai proses terpisah (satu worker,
model dimuat pada unggahan pertama), lalu: 50 tampilan halaman di kesepuluh variasi rute, 20 unggahan
PNG berurutan per subset dengan Model 3, dan 3 unggahan serentak. Memori dari psutil `peak_wset` proses
interpreter. Bukti: keluaran `v5_beban.py`.

| | `DASH_THREADS=2` | `DASH_THREADS=4` |
| --- | --- | --- |
| Mulai dingin sampai `/sehat` 200 | 1,59 s | 1,55 s |
| Memori setelah mulai | 65 MB | 65 MB |
| Halaman p50 / p95 | 3,4 / 32,9 ms | 2,4 / 18,5 ms |
| Unggahan pertama (memuat model), BloodMNIST | 9,18 s | 8,50 s |
| Unggahan hangat BloodMNIST p50 / p95 | 2,29 / 2,52 s | 1,74 / 1,86 s |
| Unggahan hangat PathMNIST p50 / p95 | 3,52 / 3,64 s | 2,95 / 3,16 s |
| 3 unggahan serentak | 200, 200, 200 (3,6 / 7,3 / 10,7 s) | 200, 200, 200 (3,0 / 6,0 / 9,1 s) |
| Memori puncak | **1669 MB** | **1682 MB** |
| Server hidup di akhir | ya | ya |

Memori puncak di bawah target 2,5 GB, jadi tidak ada metode yang dibuang dari mode unggah. Unggahan
serentak dilayani satu per satu (antrean tiga, inferensi tunggal); permintaan keempat yang datang saat
antrean penuh mendapat 503 (diuji di V4). PathMNIST lebih lambat walau citranya lebih kecil karena αQE
dan skor dihitung terhadap galeri 89.996 citra.

## V6 Tampilan

`tests/test_peramban.py` di Edge (Playwright, `PW_CHANNEL=msedge`), server uvicorn sungguhan:

- Kelima halaman pada 1280×900 dan 390×844, tema terang dan gelap: tanpa galat konsol, tanpa gulir
  samping. Tangkapan layar halaman penuh disimpan ke `DASH_BUKTI` dan dibandingkan dengan
  `desain/tangkapan/`; Coba, Bandingkan, dan Efek re-ranking disusun ulang mengikuti desain.
- ACC@1 yang tampil di Beranda dan Hasil evaluasi sama dengan `metrik.json`.
- Hanya papan ketik: Beranda → Coba temu kembali → Acak kueri lain → 10 hasil → hasil menjadi kueri
  baru → tema gelap.
- Unggahan lewat peramban: berkas bukan gambar menampilkan galat di bawah zona unggah, lalu citra sah
  menampilkan 10 hasil.

## Uji Otomatis

`python -m pytest tests -q -m ""` (semua penanda): **53 lulus** dalam 201 detik, tanpa skip.

| Berkas | Isi |
| --- | --- |
| `test_metrik.py` | V1 (angka dari top-k, sama dengan riset, mAP penuh Model 3), V2 (`riset`) |
| `test_rute.py` | Setiap rute 200 dan HEAD, `/sehat` JSON, angka halaman = `metrik.json`, header keamanan, templat tanpa angka tertulis, semua tautan terjangkau 200 |
| `test_unggah.py` | V4 |
| `test_peramban.py` | V6 (`lambat`) |
