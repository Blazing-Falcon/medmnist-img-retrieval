"""Bangun database dashboard dari fitur riset.

Jalankan dari folder `dashboard/`:

    python -m bangun_db.bangun

Membaca `RISET_DIR` (akar klon riset) dan menulis `db/` beserta `db/manifest.json`.
Semua angka metrik dihitung ulang di sini dari peringkat top-10 yang ditulis ke
`db/<subset>/topk/`; mAP penuh hanya dihitung untuk Model 3 S2 agar build tetap ringan.
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import time

import numpy as np
from PIL import Image

from . import sumber
from .metrik import METRIK, l2n, per_query_penuh, ringkas, ringkas_dari_topk, topk
from .vektor import alpha_qe, dba, fuse, gabung, siap_klasik

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(os.path.dirname(HERE), "db")
# Angka uji dan parameter tiap sel dari JSON hasil riset (commit sumber_commit), disalin apa adanya
RUJUKAN = os.path.join(HERE, "angka_rujukan.json")
RUJUKAN_S3 = os.path.join(HERE, "angka_rujukan_s3.json")
# --paksa: tulis ulang semuanya; tanpa flag, berkas yang sudah ada dilewati (bisa lanjut)
PAKSA = False

# Bagian "Choosing the Example Query" di DESAIN.md: kelas target dan kelas asing per subset.
KELAS_CONTOH = {"bloodmnist": (6, 3), "pathmnist": (7, 5)}


def _aturan_contoh_blood(lab3, salah, asing):
    return [
        lambda i: (lab3[i, :10] != salah).sum() == 2
        and bool((lab3[i, :10][lab3[i, :10] != salah] == asing).all()),
        lambda i: (lab3[i, :10] != salah).sum() == 2,
        lambda i: True,
    ]


def _aturan_contoh_path(lab3, salah, asing):
    return [lambda i: asing in lab3[i, :10], lambda i: True]


ATURAN_CONTOH = {"bloodmnist": _aturan_contoh_blood, "pathmnist": _aturan_contoh_path}

LABEL = {
    "klasik": "Klasik (HSV/LBP/GLCM)",
    "densenet121": "DenseNet121",
    "biomedclip": "BiomedCLIP",
    "model1_dinov2": "Model 1: DINOv2",
    "model2_fusi": "Model 2: fusi",
    "model3_fusi_rerank": "Model 3: fusi + re-rank",
    "model4_fusi_hsv": "Model 4: Model 3 + HSV",
}
KODE = {
    "bloodmnist": ["BAS", "EOS", "ERB", "IG", "LIM", "MON", "NEU", "TRO"],
    "pathmnist": ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"],
}
FITUR_NAMA = {"dinov2": "dinov2s-cls", "biomedclip": "biomedclip-img", "densenet121": "densenet121-gap"}
KUNCI_RUJUKAN = {"klasik": "klasik", "densenet121": "densenet121", "biomedclip": "biomedclip",
                 "model1_dinov2": "model1_dinov2", "model2_fusi": "model2_fusi",
                 "model3_fusi_rerank": "model3_fusi_rerank", "model4_fusi_hsv": "model4_fusi_hsv"}


def peringkat_penuh(Q, G, idx):
    """Peringkat 1-based tiap indeks di idx terhadap seluruh galeri, per potongan.

    Peringkat = 1 + jumlah galeri yang skornya lebih tinggi (seri dihitung lebih rendah,
    sama seperti argsort menurun yang stabil).
    """
    keluar = np.empty(idx.shape, np.int32)
    for i in range(0, len(Q), 128):
        s = Q[i:i + 128] @ G.T
        pot = idx[i:i + 128]
        for j in range(pot.shape[1]):
            nilai = s[np.arange(len(pot)), pot[:, j]][:, None]
            keluar[i:i + 128, j] = 1 + (s > nilai).sum(1)
        del s
    return keluar


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def baca_rujukan():
    """angka_rujukan.json (S1, S2, Model 4) ditambah sel S3 dari angka_rujukan_s3.json."""
    with open(RUJUKAN, encoding="utf-8") as f:
        ruj = json.load(f)
    with open(RUJUKAN_S3, encoding="utf-8") as f:
        for sub, sel in json.load(f)["subset"].items():
            ruj["subset"][sub].update(sel)
    return ruj


def sel_rujukan(sub, metode):
    """Parameter dan angka rujukan untuk satu metode (nama kunci `<metode>_s<n>`)."""
    d = {}
    for k, v in baca_rujukan()["subset"][sub].items():
        nama, _, s = k.rpartition("_")
        d[(nama, "s" + s[1:])] = v
    return d


class Bahan:
    """Fitur, label, dan vektor siap pakai untuk satu subset."""

    def __init__(self, d, sub, log_=log):
        self.sub, self.d = sub, d
        self.y = sumber.muat_label(d, sub)
        self.ncls = sumber.NCLS[sub]
        self.fitur = {}
        for nama in FITUR_NAMA:
            self.fitur[nama] = {}
            for scen in sumber.SKENARIO:
                self.fitur[nama][scen] = {
                    s: l2n(sumber.muat_fitur(d, sub, scen, FITUR_NAMA[nama], s)) for s in sumber.SPLIT}
        self.raw_klasik = {scen: {s: sumber.muat_fitur(d, sub, scen, "klasik-raw", s) for s in sumber.SPLIT}
                           for scen in sumber.SKENARIO}
        log_(f"{sub}: fitur dimuat; train={len(self.y['train'])} val={len(self.y['val'])} test={len(self.y['test'])}")

    def klasik(self, scen):
        return siap_klasik(self.raw_klasik[scen])


def vektor_sel(B, sub, metode, scen, parameter, ruj):
    """(Q_val, Q_test, galeri, parameter) untuk satu sel metode x skenario."""
    if metode == "klasik":
        desk = parameter.get("deskriptor", "Gabungan klasik")
        fk, _ = B.klasik(scen)
        return {s: fk[desk][s] for s in sumber.SPLIT}, {"jenis": "klasik", "deskriptor": desk}
    if metode in ("densenet121", "biomedclip"):
        return B.fitur[metode][scen], {"jenis": "fitur", "scen": scen}
    if metode == "model1_dinov2":
        return B.fitur["dinov2"][scen], {"jenis": "fitur", "scen": scen, "token": parameter.get("token", "cls")}
    f2 = {s: fuse(B.fitur["dinov2"][scen][s], B.fitur["biomedclip"][scen][s]) for s in sumber.SPLIT}
    if metode == "model2_fusi":
        return f2, {"jenis": "fusi"}
    if metode == "model3_fusi_rerank":
        k, a = parameter["k"], parameter["alpha"]
        Gd = dba(f2["train"], k, a)
        return {"train": Gd, "val": alpha_qe(f2["val"], Gd, k, a), "test": alpha_qe(f2["test"], Gd, k, a)}, \
            {"jenis": "rerank", "k": k, "alpha": a}
    if metode == "model4_fusi_hsv":
        jen, w, k, a = parameter["jenis"], parameter["w"], parameter.get("k"), parameter.get("alpha")
        hsv = B.klasik("s1")[0]["Warna HSV"]
        if jen == "awal":
            G = dba(gabung(f2["train"], hsv["train"], w), k, a)
            Q = {s: alpha_qe(gabung(f2[s], hsv[s], w), G, k, a) for s in ("val", "test")}
        else:
            k3, a3 = ruj[("model3_fusi_rerank", "s2")]["parameter"]["k"], ruj[("model3_fusi_rerank", "s2")]["parameter"]["alpha"]
            Gd3 = dba(f2["train"], k3, a3)
            G = gabung(Gd3, hsv["train"], w)
            Q3 = {s: alpha_qe(f2[s], Gd3, k3, a3) for s in ("val", "test")}
            Q = {s: gabung(Q3[s], hsv[s], w) for s in ("val", "test")}
        return {"train": G, "val": Q["val"], "test": Q["test"]}, \
            {"jenis": "fusi-hsv-" + jen, "w": w, "k": k, "alpha": a}
    raise ValueError(metode)


def galeri_untuk(B, sub, metode, scen, parameter, vek, ruj):
    """Vektor galeri yang disimpan ke db untuk pencarian langsung (tanpa torch)."""
    if metode == "klasik":
        return {"klasik": vek["train"]}
    if metode == "densenet121":
        return {"densenet121": B.fitur["densenet121"][scen]["train"]}
    if metode == "biomedclip":
        return {"biomedclip": B.fitur["biomedclip"][scen]["train"]}
    if metode == "model1_dinov2":
        return {"dinov2": B.fitur["dinov2"][scen]["train"]}
    return {}


def simpan_npy(path, arr, f16=True):
    if not PAKSA and os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, np.ascontiguousarray(arr.astype(np.float16) if f16 else arr))


def simpan_topk(path, idx, sim):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, idx=idx.astype(np.int32), sim=sim.astype(np.float16))


def pak_gambar(citra, path_bin, path_idx, ukuran=None, kualitas=72):
    """Simpan banyak citra sebagai satu berkas WebP berurutan plus indeks (offset, panjang)."""
    if not PAKSA and os.path.exists(path_bin) and os.path.exists(path_idx):
        return
    off, pan = [], []
    with open(path_bin, "wb") as f:
        for i in range(len(citra)):
            im = Image.fromarray(np.asarray(citra[i]))
            if ukuran:
                im = im.resize((ukuran, ukuran), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "WEBP", quality=kualitas, method=2)
            b = buf.getvalue()
            off.append(f.tell())
            pan.append(len(b))
            f.write(b)
    os.makedirs(os.path.dirname(path_idx), exist_ok=True)
    np.save(path_idx, np.stack([np.array(off, np.int64), np.array(pan, np.int32)], 1))


def contoh_kueri(B, sub, idxs3, sim3, nama_kelas):
    """Contoh kueri untuk halaman Coba: satu per kelas + dua contoh yang salah di top-1."""
    y, yg = B.y["test"], B.y["train"]
    lab3 = yg[idxs3]
    keluar = []
    for c in range(B.ncls):
        kandidat = np.where(y == c)[0]
        pilih = None
        for i in kandidat:
            if lab3[i, 0] == c:
                pilih = i
                break
        if pilih is None and len(kandidat):
            pilih = int(kandidat[0])
        if pilih is None:
            continue
        keluar.append({"indeks": int(pilih), "kelas": int(c),
                       "judul": f"Contoh {nama_kelas[c]}"})
    salah = [i for i in range(len(y)) if lab3[i, 0] != y[i]]
    for i in salah[:2]:
        keluar.append({"indeks": int(i), "kelas": int(y[i]),
                       "judul": f"Contoh sulit {nama_kelas[y[i]]}"})
    return keluar


def contoh_bawaan(B, sub, idxs3, sim3, nama_kelas):
    """Aturan DESAIN.md. Bila aturan penuh tidak terpenuhi, syarat dilonggarkan satu per
    satu dan jumlah pelonggaran dikembalikan supaya tercatat di contoh.json.

    BloodMNIST: neutrofil, top-1 benar, dua hasil salah dan keduanya granulosit imatur.
    PathMNIST : stroma terkait kanker, top-1 benar, top-10 memuat otot polos.
    """
    y, yg = B.y["test"], B.y["train"]
    lab3 = yg[idxs3]
    if sub == "bloodmnist":
        target, asing = 6, 3
        aturan = [
            lambda i: (lab3[i, :10] != target).sum() == 2 and bool((lab3[i, :10][lab3[i, :10] != target] == asing).all()),
            lambda i: (lab3[i, :10] != target).sum() == 2,
            lambda i: True,
        ]
    else:
        target, asing = 7, 5
        aturan = [
            lambda i: asing in lab3[i, :10],
            lambda i: True,
        ]
    for j, syarat in enumerate(aturan):
        for i in range(len(y)):
            if y[i] == target and lab3[i, 0] == target and syarat(i):
                return int(i), nama_kelas[target], j
    return None, nama_kelas[target], len(aturan)


def bangun_subset(sub, d, tulis_gambar=True):
    t0 = time.time()
    B = Bahan(d, sub)
    ruj = sel_rujukan(sub, sub)
    kelas = baca_rujukan()["urutan_kelas"][sub]
    out = os.path.join(DB, sub)
    os.makedirs(os.path.join(out, "topk"), exist_ok=True)

    for s in sumber.SPLIT:
        keluar = os.path.join(out, f"label_{s}.npy")
        if not os.path.exists(keluar):
            np.save(keluar, B.y[s].astype(np.int16))

    nilai, topk_sel = {}, {}
    yq, yg = B.y["test"], B.y["train"]
    jalur_par = os.path.join(out, "parameter.json")
    par_lama = json.load(open(jalur_par, encoding="utf-8")) if os.path.exists(jalur_par) else {}
    jalur_penuh = os.path.join(out, "map_penuh.json")
    penuh_lama = json.load(open(jalur_penuh, encoding="utf-8")) if os.path.exists(jalur_penuh) else {}
    jalur_rank = os.path.join(out, "peringkat_m2_untuk_m3.npy")
    memo = {}

    def vek(metode, scen):
        """Vektor satu sel, dihitung sekali saja per proses."""
        k = (metode, scen)
        if k not in memo:
            memo[k] = vektor_sel(B, sub, metode, scen, ruj[k]["parameter"], ruj)
        return memo[k]

    for (metode, scen), r in sorted(ruj.items()):
        kunci = f"{metode}|{scen}"
        m3s2 = metode == "model3_fusi_rerank" and scen == "s2"
        jalur = os.path.join(out, "topk", f"{metode}_{scen}.npz")
        bisa_lanjut = (os.path.exists(jalur) and kunci in par_lama and not PAKSA
                       and (not m3s2 or (kunci in penuh_lama and os.path.exists(jalur_rank))))
        if bisa_lanjut:
            zb = np.load(jalur)
            idx, sim = zb["idx"], zb["sim"].astype(np.float32)
            par = par_lama[kunci]
            log(f"  {sub} {metode} {scen}: dipakai ulang dari topk")
        else:
            v, par = vek(metode, scen)
            idx, sim = topk(v["test"], v["train"], 10)
            simpan_topk(jalur, idx, sim)
            sim = sim.astype(np.float32)
        m = ringkas_dari_topk(idx, sim, yq, yg, B.ncls, ci=m3s2)
        par_lama[kunci] = par
        with open(jalur_par, "w", encoding="utf-8") as f:
            json.dump(par_lama, f, indent=1)
        topk_sel[(metode, scen)] = (idx, sim)
        if m3s2:
            if not bisa_lanjut:
                # mAP penuh dari peringkat lengkap, potongan demi potongan (RAM tetap kecil)
                v, _p = vek(metode, scen)
                full = []
                for i in range(0, len(v["test"]), 128):
                    s = v["test"][i:i + 128] @ v["train"].T
                    full.append(per_query_penuh(s, yq[i:i + 128], yg, B.ncls))
                    del s
                pq = {k: np.concatenate([f[k] for f in full]) for k in full[0]}
                del full
                penuh_lama[kunci] = {"mAP": float(100 * pq["mAP"].mean()),
                                     "mAP CI95": ringkas(pq, yq, B.ncls, ci=True)["mAP CI95"]}
                del pq
                with open(jalur_penuh, "w", encoding="utf-8") as f:
                    json.dump(penuh_lama, f, indent=1)
                # peringkat Model 2 (1-based, peringkat lengkap) untuk tiap hasil Model 3 (halaman 4)
                vk2, _p2 = vek("model2_fusi", scen)
                np.save(jalur_rank, peringkat_penuh(vk2["test"], vk2["train"], idx).astype(np.int32))
            m.update(penuh_lama[kunci])
        nilai[f"{sub}|{metode}|{scen}"] = {"test": m, "parameter": par, "sumber": "db"}
        log(f"  {sub} {metode} {scen}: ACC@1 {m['ACC@1']:.4f} mAP@5 {m['mAP@5']:.4f}")

    # simpan galeri dasar sekali saja
    dasar = {"dinov2": B.fitur["dinov2"]["s2"]["train"], "biomedclip": B.fitur["biomedclip"]["s2"]["train"],
             "densenet121": B.fitur["densenet121"]["s2"]["train"],
             "hsv": B.klasik("s1")[0]["Warna HSV"]["train"]}
    fk1, stat = B.klasik("s1")
    for nama in ("Warna HSV", "Gabungan klasik"):
        dasar["klasik_hsv" if nama == "Warna HSV" else "klasik_gab"] = fk1[nama]["train"]
    # galeri tiap metode yang dipakai halaman (S2); Model 2 diturunkan saat kueri dari dinov2+biomedclip
    for nama, arr in dasar.items():
        simpan_npy(os.path.join(out, "galeri", f"{nama}.npy"), arr)
    vk3, p3 = vek("model3_fusi_rerank", "s2")
    simpan_npy(os.path.join(out, "galeri", "model3_dba.npy"), vk3["train"])
    p4 = ruj[("model4_fusi_hsv", "s2")]["parameter"]
    if p4["jenis"] == "awal":
        vk4, _ = vek("model4_fusi_hsv", "s2")
        simpan_npy(os.path.join(out, "galeri", "model4_dba.npy"), vk4["train"])
    jalur_stat = os.path.join(out, "klasik_stat.json")
    if PAKSA or not os.path.exists(jalur_stat):
        with open(jalur_stat, "w", encoding="utf-8") as f:
            json.dump(stat, f)

    # ambang OOD: persentil 1 skor top-1 kueri validasi, per metode (skenario S2)
    jalur_ambang = os.path.join(out, "ambang_ood.json")
    if PAKSA or not os.path.exists(jalur_ambang):
        ambang = {}
        for (metode, scen), r in sorted(ruj.items()):
            if scen != "s2":
                continue
            vekv, _p = vek(metode, scen)
            _i1, s1 = topk(vekv["val"], vekv["train"], 1)
            ambang[metode] = round(float(np.percentile(s1[:, 0], 1)), 4)
        with open(jalur_ambang, "w", encoding="utf-8") as f:
            json.dump(ambang, f, indent=1)

    jalur_contoh = os.path.join(out, "contoh.json")
    if PAKSA or not os.path.exists(jalur_contoh):
        idx3, sim3 = topk_sel[("model3_fusi_rerank", "s2")]
        nama_kelas = kelas
        contoh = contoh_kueri(B, sub, idx3, sim3, nama_kelas)
        bawaan, kelas_bawaan, longgar = contoh_bawaan(B, sub, idx3, sim3, nama_kelas)
        with open(jalur_contoh, "w", encoding="utf-8") as f:
            json.dump({"contoh": contoh, "bawaan": bawaan, "kelas_bawaan": kelas_bawaan,
                       "aturan_dilonggarkan": longgar}, f, ensure_ascii=False, indent=1)
        log(f"  {sub} kueri bawaan: #{bawaan} {kelas_bawaan} (aturan dilonggarkan {longgar}x)")

    if tulis_gambar:
        gdir = os.path.join(out, "gambar")
        os.makedirs(gdir, exist_ok=True)
        for split in ("train", "test"):
            cit = sumber.muat_citra(d, sub, split)
            pak_gambar(cit, os.path.join(gdir, f"{split}.bin"), os.path.join(gdir, f"{split}.idx.npy"), ukuran=96)
            log(f"  {sub} gambar {split}: {len(cit)} ubin")
        cit = sumber.muat_citra(d, sub, "test")
        pak_gambar(cit, os.path.join(gdir, "test_native.bin"), os.path.join(gdir, "test_native.idx.npy"),
                   ukuran=None, kualitas=80)
        log(f"  {sub} gambar test asli: {len(cit)}")

    meta = {
        "subset": sub, "ukuran": sumber.UKURAN[sub], "ncls": B.ncls, "kelas": kelas, "kode": KODE[sub],
        "n": {s: int(len(B.y[s])) for s in sumber.SPLIT},
        "parameter": {f"{m}_{s}": r.get("parameter", {}) for (m, s), r in ruj.items()},
        "model3": {"k": ruj[("model3_fusi_rerank", "s2")]["parameter"]["k"],
                   "alpha": ruj[("model3_fusi_rerank", "s2")]["parameter"]["alpha"]},
        "model4": ruj[("model4_fusi_hsv", "s2")]["parameter"],
    }
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    log(f"{sub} selesai dalam {(time.time() - t0) / 60:.1f} menit")
    return nilai


def perbarui_derivasi(sub):
    """Berkas turunan yang bisa dihitung ulang dari topk: matriks konfusi dan contoh.json."""
    yq = np.load(os.path.join(DB, sub, "label_test.npy"))
    yg = np.load(os.path.join(DB, sub, "label_train.npy"))
    ncls = len(baca_rujukan()["urutan_kelas"][sub])
    for p in sorted(os.listdir(os.path.join(DB, sub, "topk"))):
        if not p.endswith(".npz"):
            continue
        metode, _, scen = p[:-4].rpartition("_")
        d = np.load(os.path.join(DB, sub, "topk", p))
        pred = yg[d["idx"][:, 0]]
        K = np.zeros((ncls, ncls), np.int32)
        np.add.at(K, (yq, pred), 1)
        np.save(os.path.join(DB, sub, f"konfusi_{metode}_{scen}.npy"), K)
    kelas = baca_rujukan()["urutan_kelas"][sub]
    p3 = os.path.join(DB, sub, "topk", "model3_fusi_rerank_s2.npz")
    d = np.load(p3)
    lab3 = yg[d["idx"]]
    contoh = []
    for c in range(ncls):
        kandidat = np.where(yq == c)[0]
        pilih = next((int(i) for i in kandidat if lab3[i, 0] == c), int(kandidat[0]) if len(kandidat) else None)
        if pilih is None:
            continue
        contoh.append({"indeks": pilih, "kelas": c, "judul": f"Contoh {kelas[c]}"})
    for i in [i for i in range(len(yq)) if lab3[i, 0] != yq[i]][:2]:
        contoh.append({"indeks": int(i), "kelas": int(yq[i]), "judul": f"Contoh sulit {kelas[yq[i]]}"})
    bawaan, kelas_bawaan, longgar = _contoh_bawaan_dari_topk(sub, yq, yg, d["idx"], kelas)
    with open(os.path.join(DB, sub, "contoh.json"), "w", encoding="utf-8") as f:
        json.dump({"contoh": contoh, "bawaan": bawaan, "kelas_bawaan": kelas_bawaan,
                   "aturan_dilonggarkan": longgar}, f, ensure_ascii=False, indent=1)
    log(f"{sub}: konfusi + contoh.json diperbarui (bawaan #{bawaan} {kelas_bawaan}, longgar {longgar}x)")


def _contoh_bawaan_dari_topk(sub, yq, yg, idx3, kelas):
    lab3 = yg[idx3]
    # contoh bawaan per subset, mengikuti bagian "Choosing the Example Query" di DESAIN.md
    salah, asing = KELAS_CONTOH[sub]
    aturan = ATURAN_CONTOH[sub](lab3, salah, asing)
    for j, syarat in enumerate(aturan):
        for i in range(len(yq)):
            if yq[i] == salah and lab3[i, 0] == salah and syarat(i):
                return int(i), kelas[salah], j
    return None, kelas[salah], len(aturan)


def hitung_ulang_metrik():
    """Hitung ulang tiap sel dari berkas topk (tanpa memuat fitur), pertahankan mAP penuh."""
    jalur = os.path.join(DB, "metrik.json")
    with open(jalur, encoding="utf-8") as f:
        M = json.load(f)
    n = 0
    for kunci, v in sorted(M["nilai"].items()):
        if v.get("sumber") != "db":
            continue
        sub, metode, scen = kunci.split("|")
        yq = np.load(os.path.join(DB, sub, "label_test.npy"))
        yg = np.load(os.path.join(DB, sub, "label_train.npy"))
        z = np.load(os.path.join(DB, sub, "topk", f"{metode}_{scen}.npz"))
        m = ringkas_dari_topk(z["idx"], z["sim"].astype(np.float32), yq, yg, len(M["kelas"][sub]),
                              ci=(metode == "model3_fusi_rerank" and scen == "s2"))
        for k in ("mAP", "mAP CI95"):
            if k in v["test"]:
                m[k] = v["test"][k]
        v["test"] = m
        n += 1
    with open(jalur, "w", encoding="utf-8") as f:
        json.dump(M, f, ensure_ascii=False, indent=1)
    log(f"metrik.json dihitung ulang: {n} sel")
    for sub in sumber.SUBSET:
        if os.path.isdir(os.path.join(DB, sub, "topk")):
            perbarui_derivasi(sub)


def _commit_riset(d):
    akar = sumber.akar_riset(d)
    if not akar:
        return None
    try:
        return subprocess.run(["git", "-C", akar, "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def tulis_manifest(d=None):
    """`db/manifest.json`: sumber, parameter, waktu, serta ukuran dan sha256 tiap berkas.

    Tanpa `d` (misalnya dipanggil setelah bobot diunduh), bagian sumber dari manifest lama dipakai.
    """
    jalur = os.path.join(DB, "manifest.json")
    lama = json.load(open(jalur, encoding="utf-8")) if os.path.exists(jalur) else {}
    if d is not None:
        ruj = baca_rujukan()
        sumber_ = {"riset_dir": d, "folder_fitur": os.path.join(d, "kerja", "fitur"),
                   "riset_commit_disk": _commit_riset(d), "rujukan_commit": ruj.get("sumber_commit"),
                   "rujukan": "bangun_db/angka_rujukan.json"}
    else:
        sumber_ = lama.get("sumber", {})
    parameter = {}
    for sub in sumber.SUBSET:
        pm = os.path.join(DB, sub, "meta.json")
        if os.path.exists(pm):
            parameter[sub] = json.load(open(pm, encoding="utf-8"))["parameter"]
    berkas, bagian, dilihat = {}, {}, set()
    for akar, _dirs, nama2 in os.walk(DB):
        for nama in sorted(nama2):
            p = os.path.join(akar, nama)
            rel = os.path.relpath(p, DB).replace(os.sep, "/")
            if rel == "manifest.json":
                continue
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for blok in iter(lambda: f.read(1 << 20), b""):
                    h.update(blok)
            st = os.stat(p)
            berkas[rel] = {"ukuran": st.st_size, "sha256": h.hexdigest()}
            # cache Hugging Face menautkan snapshot ke blob (hard link): hitung isi yang sama sekali saja
            if (st.st_dev, st.st_ino) in dilihat:
                continue
            dilihat.add((st.st_dev, st.st_ino))
            kunci = rel.split("/")[0] if rel.count("/") < 1 else "/".join(rel.split("/")[:2])
            if rel.startswith(("bloodmnist/konfusi", "pathmnist/konfusi", "bloodmnist/label", "pathmnist/label")):
                kunci = rel.split("/")[0] + "/lain"
            elif "/" in rel and "." in rel.split("/")[1]:
                kunci = rel.split("/")[0] + "/lain"
            bagian[kunci] = bagian.get(kunci, 0) + st.st_size
    keluar = {"dibuat": time.strftime("%Y-%m-%dT%H:%M:%S"), "sumber": sumber_, "parameter": parameter,
              "ukuran_total": sum(bagian.values()),
              "ukuran_per_bagian": dict(sorted(bagian.items())), "berkas": berkas}
    with open(jalur, "w", encoding="utf-8") as f:
        json.dump(keluar, f, ensure_ascii=False, indent=1)
    log(f"manifest.json: {len(berkas)} berkas, {keluar['ukuran_total'] / 1e9:.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", action="append")
    ap.add_argument("--tanpa-gambar", action="store_true")
    ap.add_argument("--hitung-ulang", action="store_true",
                    help="hitung ulang angka metrik dari topk yang sudah ada (tanpa fitur)")
    ap.add_argument("--manifest", action="store_true",
                    help="hanya tulis ulang db/manifest.json (misalnya setelah bobot diunduh)")
    ap.add_argument("--paksa", action="store_true",
                    help="tulis ulang berkas yang sudah ada (tanpa ini, build melanjutkan yang terhenti)")
    a = ap.parse_args()
    global PAKSA
    PAKSA = a.paksa
    if a.manifest:
        tulis_manifest()
        return
    if a.hitung_ulang:
        hitung_ulang_metrik()
        tulis_manifest()
        return
    d = sumber.riset_dir()
    os.makedirs(DB, exist_ok=True)
    ruj_all = baca_rujukan()
    hasil = {}
    for sub in (a.subset or sumber.SUBSET):
        hasil.update(bangun_subset(sub, d, tulis_gambar=not a.tanpa_gambar))
    metrik_path = os.path.join(DB, "metrik.json")
    lama = {}
    if os.path.exists(metrik_path):
        lama = json.load(open(metrik_path, encoding="utf-8")).get("nilai", {})
    lama.update(hasil)
    keluar = {
        "dibuat": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "riset_dir": d, "riset_commit": ruj_all.get("sumber_commit"),
        "metode": LABEL, "kelas": ruj_all["urutan_kelas"], "kode_kelas": KODE,
        "mahbod_dkk": ruj_all["mahbod_dkk"],
        "rujukan": {f"{sub}|{k.rpartition('_')[0]}|s{k.rpartition('_')[2][1:]}": v
                    for sub, vv in ruj_all["subset"].items() for k, v in vv.items()},
        "nilai": lama,
    }
    with open(metrik_path, "w", encoding="utf-8") as f:
        json.dump(keluar, f, ensure_ascii=False, indent=1)
    log(f"metrik.json: {len(lama)} sel")
    for sub in (a.subset or sumber.SUBSET):
        perbarui_derivasi(sub)
    tulis_manifest(d)


if __name__ == "__main__":
    main()
