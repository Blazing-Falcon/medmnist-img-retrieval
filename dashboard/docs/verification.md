# Verification

Evidence for checks V1–V6. Test machine: Windows 11 x64, 8 cores / 16 threads, 32 GB RAM, no GPU, Python 3.12.10. The research repo was read through `RISET_DIR` and never written to. Commands run from `dashboard/`.

| Check | How to run | Result |
| --- | --- | --- |
| V1 numbers | `pytest tests/test_metrik.py` | pass; 46 of 190 numbers differ by ≤ 1 query, one exception of 3 queries |
| V2 top-10 | `pytest -m riset` | pass; every difference is a swap between near-tied neighbours |
| V3 CPU parity | `python skrip/v3_paritas.py` | cosine ≥ 0.99998; top-1 class 99.5–100%; top-1 index 90–100% because the gallery is float16 (see V3) |
| V4 uploads | `pytest tests/test_unggah.py` | pass |
| V5 memory and speed | `python skrip/v5_beban.py` | peak 1.67 GB; warm upload 1.7–3.5 s |
| V6 display | `PW_CHANNEL=msedge pytest -m lambat` | pass, 20 screenshots checked |

## V1 Numbers Recomputed From db

`db/metrik.json` holds 38 cells: 2 subsets × S1, S2, S3 × 6 methods, plus Model 4 in S2. The five metrics of each cell (ACC@1, ACC@5, mMV@5, mAP@5, P@10) are recomputed from `db/<subset>/topk/*.npz` with the research metric code (`bangun_db/metrik.py`) and match `metrik.json` exactly.

Against the research numbers (`bangun_db/angka_rujukan.json` for S1/S2, `angka_rujukan_s3.json` for S3), 144 of 190 numbers agree to four decimals. The other 46 differ by at most one query (100/n_test points: 0.0292 on BloodMNIST, 0.0139 on PathMNIST), with one exception:

| Cell | Metric | Difference | In queries | Cause |
| --- | --- | --- | --- | --- |
| BloodMNIST DenseNet121 S1 | ACC@1 | +0.0877 | 3 | the reference comes from `eksperimen/lokal` features that are no longer on disk; db uses `eksperimen/lengkap` features and matches the `lengkap` run JSON exactly (85.5013) |
| PathMNIST Model 3 S2 | ACC@1, mMV@5 | −0.0140 | 1 | 52 neighbours with tied scores right at the DBA k boundary, broken differently on GPU and CPU |
| 43 other numbers | all metrics | ≤ 0.0293 | ≤ 1 | tied or nearly tied scores (V2) |

Full mAP of Model 3 S2, computed from the full gallery ranking at build time: BloodMNIST 73.1940 (research 73.1933), PathMNIST 78.4190 (research 78.4193).

Model 4 BloodMNIST S2 is 97.7492, the same as the research run.

## V2 Top-10 Lists Match the Research Analysis

Compared with `eksperimen/lokal/hasil/analisis/topk_*.npz`, the only cells for which the research run saved top-k lists:

| Subset | Cell | Rows differing | Same set (order only) | Top-1 differs | Rows with \|Δsim\| > 0.001 | Max \|Δsim\| |
| --- | --- | --- | --- | --- | --- | --- |
| BloodMNIST | Model 3 S2 | 151 of 3421 (4.41%) | 77 | 15 | 0 | 0.0010 |
| BloodMNIST | Model 2 S2 | 47 (1.37%) | 38 | 1 | 0 | 0.0005 |
| BloodMNIST | BiomedCLIP S2 | 43 (1.26%) | 34 | 2 | 0 | 0.0005 |
| BloodMNIST | Classical S1 | 7 (0.20%) | 6 | 1 | 0 | 0.0005 |
| PathMNIST | Model 3 S2 | 29 of 7180 (0.40%) | 18 | 3 | 6 | 0.0039 |
| PathMNIST | Model 2 S2 | 22 (0.31%) | 18 | 1 | 2 | 0.0015 |
| PathMNIST | BiomedCLIP S2 | 14 (0.19%) | 11 | 0 | 0 | 0.0005 |
| PathMNIST | Classical S1 | 9 (0.13%) | 6 | 0 | 0 | 0.0005 |

Scores at every rank differ by at most 0.0005 (the float16 resolution of the research files), except for eight PathMNIST Model 2/3 rows (max 0.0039). Differing rows are near-tied neighbours whose order swapped. BloodMNIST Model 3 swaps the most: DBA and αQE sum neighbours, so GPU/CPU rounding differences carry through.

## V3 CPU Inference Matches the Research Features

`python skrip/v3_paritas.py <output.json>` sends 200 test images per subset (seed 20261204, indices saved in the output) through the CPU upload path (`siapkan_baku` → `fitur_untuk` → `cari_vektor`), starting from the research uint8 arrays. It then compares the result with the research GPU features and with the top-10 lists stored in db.

| | BloodMNIST | PathMNIST |
| --- | --- | --- |
| DINOv2 cosine (min / mean) | 0.999995 / 0.999999 | 0.999997 / 0.999999 |
| BiomedCLIP cosine | 1.0 / 1.0 | 1.0 / 1.0 |
| DenseNet121 cosine | 0.999987 / 0.999998 | 0.999998 / 0.999999 |
| Classical features, max difference | 0.0 | 0.0 |
| Feature time per image (median, 2 threads) | 1.53 s | 1.53 s |

Top-1 and top-10 agreement with the stored lists, in percent of 200 queries:

| Method | Blood top-1 index | Blood top-1 class | Blood top-10 overlap | Path top-1 index | Path top-1 class | Path top-10 overlap |
| --- | --- | --- | --- | --- | --- | --- |
| Classical | 90.0 | 100 | 96.3 | 97.0 | 100 | 98.5 |
| DenseNet121 | 99.0 | 100 | 99.4 | 99.0 | 100 | 99.6 |
| BiomedCLIP | 99.0 | 100 | 98.8 | 100 | 100 | 99.6 |
| Model 1 | 99.0 | 100 | 99.3 | 98.5 | 100 | 99.6 |
| Model 2 | 99.5 | 100 | 99.3 | 98.5 | 100 | 99.8 |
| Model 3 | 93.5 | 100 | 96.9 | 98.0 | 99.5 | 99.4 |
| Model 4 | 93.0 | 100 | 97.3 | 99.0 | 100 | 98.8 |

The features agree, so the cosine target of ≥ 0.999 is met. The top-1 index target of ≥ 99% is **not** met for BloodMNIST Classical, Model 3 and Model 4, nor for some PathMNIST cells.

The per-query output of `v3_paritas.py` explains why. For every query whose top-1 differs, the stored top-1 sits at rank 2–7 of the CPU result, with a median score gap ≤ 0.0001 and a maximum of 0.0003 (one BloodMNIST Model 4 query: 0.0013). That is below the float16 step near 1.0 (0.0005): db stores the gallery in float16, while the stored top-k lists were computed from float32 features at build time. Classical is hit hardest even though its features are identical, because the HSV histograms of blood images are so alike that many scores are nearly tied.

The top-1 class still agrees on 99.5–100% of queries. The metrics shown on the site are unaffected because they come from the float32 top-k lists (V1). Storing the gallery in float32 would add about 690 MB to db.

## V4 Uploads Over HTTP

`tests/test_unggah.py` runs against the real app with the full db:

- Five test images per subset are uploaded as PNG. The top-10 returned over HTTP equals `hitung_unggahan` on the same array for all four methods tested.
- These are rejected with 422 and a message: an empty file, text that is not an image, a PNG with a 20000×20000 header, and a 5.5 MB file (limit 5 MB). A 6.5 MB request is rejected with 413 before it is read (limit 6 MiB).
- No file is written to disk: `tempfile` is patched to fail if called, and uploads still succeed (the multipart parser keeps up to 6 MiB in memory).
- A busy server answers 503, and the per-address rate limit answers 429.
- Clicking a result turns that gallery image into the new query, and the image does not appear in its own results.

## V5 Memory and Speed

`python skrip/v5_beban.py <output.json>` starts uvicorn as a separate process (one worker, models loaded on the first upload). It then runs 50 page views across the ten route variants, 20 sequential PNG uploads per subset with Model 3, and 3 concurrent uploads. Memory is psutil `peak_wset` of the interpreter process. Evidence: the output of `v5_beban.py`.

| | `DASH_THREADS=2` | `DASH_THREADS=4` |
| --- | --- | --- |
| Cold start until `/sehat` returns 200 | 1.59 s | 1.55 s |
| Memory after start | 65 MB | 65 MB |
| Page p50 / p95 | 3.4 / 32.9 ms | 2.4 / 18.5 ms |
| First upload (loads models), BloodMNIST | 9.18 s | 8.50 s |
| Warm upload BloodMNIST p50 / p95 | 2.29 / 2.52 s | 1.74 / 1.86 s |
| Warm upload PathMNIST p50 / p95 | 3.52 / 3.64 s | 2.95 / 3.16 s |
| 3 concurrent uploads | 200, 200, 200 (3.6 / 7.3 / 10.7 s) | 200, 200, 200 (3.0 / 6.0 / 9.1 s) |
| Peak memory | **1669 MB** | **1682 MB** |
| Server alive at the end | yes | yes |

Peak memory stays under the 2.5 GB target, so no method is dropped from upload mode.

- Concurrent uploads are served one at a time (queue of three, single inference). A fourth request that arrives while the queue is full gets 503 (tested in V4).
- PathMNIST is slower even though its images are smaller, because αQE and scoring run against a gallery of 89,996 images.

## V6 Display

`tests/test_peramban.py` runs in Edge (Playwright, `PW_CHANNEL=msedge`) against a real uvicorn server:

- All five pages at 1280×900 and 390×844, light and dark themes: no console errors and no horizontal scrolling. Full-page screenshots are saved to `DASH_BUKTI`.
- The ACC@1 shown on the home page and the results page equals `metrik.json`.
- Keyboard only: home → try retrieval → random query → 10 results → a result becomes the new query → dark theme.
- Upload in the browser: a non-image file shows an error under the drop zone, then a valid image shows 10 results.

## Automated Tests

`python -m pytest tests -q -m ""` (all markers): **53 passed** in 201 seconds, no skips.

| File | Covers |
| --- | --- |
| `test_metrik.py` | V1 (numbers from top-k, match with research, full mAP of Model 3), V2 (`riset`) |
| `test_rute.py` | every route returns 200 for GET and HEAD, `/sehat` JSON, page numbers = `metrik.json`, security headers, no hard-coded numbers in templates, all links reachable |
| `test_unggah.py` | V4 |
| `test_peramban.py` | V6 (`lambat`) |
