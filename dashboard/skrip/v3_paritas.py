"""V3: jalur unggahan di CPU dibandingkan dengan fitur GPU riset dan top-10 tersimpan.

Untuk N citra uji per subset (benih tetap, daftar indeks ikut disimpan): citra uint8 riset
melewati jalur unggahan (siapkan_baku -> fitur_untuk -> cari_vektor), lalu dibandingkan:
kosinus tiap backbone dengan fitur S2 tersimpan, selisih fitur klasik mentah, serta top-1 dan
irisan top-10 tiap metode dengan db/<subset>/topk.

Jalankan dari dashboard/:  python skrip/v3_paritas.py <berkas_keluaran.json>
"""
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data as D  # noqa: E402
from app import cari, inferensi  # noqa: E402
from bangun_db import sumber  # noqa: E402

N = int(os.environ.get("V3_N", "200"))
BENIH = 20261204
FITUR = {"dinov2": "dinov2s-cls", "biomedclip": "biomedclip-img", "densenet121": "densenet121-gap"}


def l2n(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def main(keluar):
    d = sumber.riset_dir()
    hasil = {"riset": d, "n": N, "benih": BENIH, "torch_dimuat_saat_impor": "torch" in sys.modules,
             "benang": int(os.environ.get("DASH_THREADS", "2"))}
    for sub in D.SUBSET:
        citra = sumber.muat_citra(d, sub, "test")
        pilih = np.sort(np.random.default_rng(BENIH).choice(len(citra), N, replace=False))
        simpan = {k: l2n(sumber.muat_fitur(d, sub, "s2", v, "test")[pilih].astype(np.float64))
                  for k, v in FITUR.items()}
        raw = sumber.muat_fitur(d, sub, "s1", "klasik-raw", "test")[pilih]
        kos = {k: [] for k in FITUR}
        beda_klasik, waktu = 0.0, []
        top1 = {m: 0 for m in D.METODE}
        top1_kelas = {m: 0 for m in D.METODE}
        irisan = {m: [] for m in D.METODE}
        yg = D.label(sub, "train")
        for j, i in enumerate(pilih):
            t0 = time.perf_counter()
            baku = inferensi.siapkan_baku(Image.fromarray(np.asarray(citra[i])), sub)
            v = inferensi.fitur_untuk(sub, baku)
            waktu.append(time.perf_counter() - t0)
            for k in FITUR:
                kos[k].append(float(v[k].astype(np.float64) @ simpan[k][j]))
            beda_klasik = max(beda_klasik, float(np.abs(v["klasik"] - raw[j]).max()))
            v.update(cari.siapkan_klasik(v.pop("klasik"), D.klasik_stat(sub)))
            for m, (idx, _s) in cari.cari_vektor(sub, v, k=10).items():
                ref = D.topk(sub, m, "s2")[0][i]
                top1[m] += int(idx[0] == ref[0])
                top1_kelas[m] += int(yg[idx[0]] == yg[ref[0]])
                irisan[m].append(len(set(idx.tolist()) & set(ref.tolist())) / 10)
            if (j + 1) % 50 == 0:
                print(f"{sub} {j + 1}/{N}", flush=True)
        hasil[sub] = {
            "indeks": pilih.tolist(),
            "kosinus": {k: {"min": round(min(x), 6), "rata": round(float(np.mean(x)), 6)} for k, x in kos.items()},
            "klasik_selisih_maks": beda_klasik,
            "top1_sama_persen": {m: round(100 * c / N, 2) for m, c in top1.items()},
            "top1_kelas_sama_persen": {m: round(100 * c / N, 2) for m, c in top1_kelas.items()},
            "irisan_top10_rata": {m: round(float(np.mean(x)), 4) for m, x in irisan.items()},
            "detik_fitur_citra_pertama": round(waktu[0], 2),
            "detik_fitur_median": round(float(np.median(waktu[1:])), 3),
        }
        print(sub, json.dumps({k: v for k, v in hasil[sub].items() if k != "indeks"}, indent=1), flush=True)
    with open(keluar, "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
