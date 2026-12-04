"""Pencarian: tujuh metode, dari top-k tersimpan atau dari vektor kueri langsung.

Halaman memakai top-k tersimpan untuk kueri uji (supaya angkanya sama persis dengan
metrik) dan jalur vektor untuk unggahan atau citra galeri yang diklik.
"""
import numpy as np

import data as D
from bangun_db.vektor import alpha_qe, dba, fuse, gabung


def deskriptor_klasik(subset):
    par = D.meta(subset)["parameter"].get("klasik_s1", {})
    return "klasik_hsv" if par.get("deskriptor") == "Warna HSV" else "klasik_gab"


def galeri_metode(subset, metode):
    """(nama-nama berkas galeri, cara skor) untuk pencarian vektor langsung."""
    if metode == "klasik":
        return [deskriptor_klasik(subset)]
    if metode == "densenet121":
        return ["densenet121"]
    if metode == "biomedclip":
        return ["biomedclip"]
    if metode == "model1_dinov2":
        return ["dinov2"]
    raise ValueError(metode)


def skor_langsung(sub, metode, vektor, kecuali=None, k=10):
    """Skor kemiripan galeri untuk vektor kueri (dict nama -> array)."""
    if metode in ("klasik", "densenet121", "biomedclip", "model1_dinov2"):
        nama = galeri_metode(sub, metode)[0]
        G = D.galeri(sub, nama)
        q = vektor[nama]
        s = _dot(G, q)
    elif metode == "model2_fusi":
        q = fuse(vektor["dinov2"][None], vektor["biomedclip"][None])[0]
        G = D.galeri(sub, "model2")
        s = _dot(G, q)
    elif metode == "model3_fusi_rerank":
        q2 = fuse(vektor["dinov2"][None], vektor["biomedclip"][None])
        Gd = D.galeri(sub, "model3_dba")
        q = alpha_qe(q2.astype(np.float32), _f32(Gd), D.meta(sub)["model3"]["k"], D.meta(sub)["model3"]["alpha"])[0]
        s = _dot(Gd, q)
    elif metode == "model4_fusi_hsv":
        p = D.meta(sub)["model4"]
        q2 = fuse(vektor["dinov2"][None], vektor["biomedclip"][None])
        h = vektor[deskriptor_klasik(sub)]
        if p["jenis"] == "awal":
            q = alpha_qe(gabung(q2, h[None], p["w"]).astype(np.float32),
                         _f32(D.galeri(sub, "model4_dba")), p["k"], p["alpha"])[0]
            s = _dot(D.galeri(sub, "model4_dba"), q)
        else:
            Gd = D.galeri(sub, "model3_dba")
            q3 = alpha_qe(q2.astype(np.float32), _f32(Gd), D.meta(sub)["model3"]["k"], D.meta(sub)["model3"]["alpha"])
            q = gabung(q3, h[None], p["w"])[0]
            G = gabung(_f32(Gd), _f32(D.galeri(sub, "hsv")), p["w"])
            s = _dot(G, q)
    else:
        raise ValueError(metode)
    if kecuali is not None:
        s[kecuali] = -np.inf
    urut = np.argpartition(-s, k - 1)[:k]
    urut = urut[np.argsort(-s[urut], kind="stable")]
    return urut.astype(np.int32), s[urut].astype(np.float32)


def _dot(G, q):
    s = np.empty(len(G), np.float32)
    for i in range(0, len(G), 4096):
        s[i:i + 4096] = np.asarray(G[i:i + 4096], dtype=np.float32) @ np.asarray(q, np.float32)
    return s


def _f32(G):
    return np.asarray(G, dtype=np.float32)


def hasil_tersimpan(sub, metode, skenario, indeks, k=10):
    """Ambil top-k tersimpan untuk kueri uji ke-`indeks` (sama dengan yang dipakai metrik)."""
    idx, sim = D.topk(sub, metode, skenario)
    return idx[indeks][:k], sim[indeks][:k]


def semua_tersimpan(sub, saya, skenario="s2", k=5):
    """Delapan metrik untuk satu kueri uji; mengembalikan dict metode -> (idx, sim)."""
    out = {}
    for m in D.METODE:
        if D.sel(sub, m, skenario) is None:
            continue
        i, s = hasil_tersimpan(sub, m, skenario, saya, k)
        out[m] = (i, s)
    return out


def kepercayaan(sim_top1, ambang):
    """Label kepercayaan menurut ambang luar-sebaran (persentil 1 validasi)."""
    if ambang is None:
        return "tidak diketahui"
    return "di dalam sebaran" if sim_top1 >= ambang else "di luar sebaran"


def cari_vektor(sub, vektor, kecuali=None):
    """Semua metode untuk satu vektor kueri hasil unggahan/klig galeri."""
    out = {}
    for m in D.METODE:
        if D.sel(sub, m, "s2") is None:
            continue
        try:
            out[m] = skor_langsung(sub, m, vektor, kecuali=kecuali, k=5)
        except FileNotFoundError:
            continue
    return out
