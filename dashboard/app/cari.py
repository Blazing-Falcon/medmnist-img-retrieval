"""Pencarian: tujuh metode, dari top-k tersimpan atau dari vektor kueri langsung.

Halaman memakai top-k tersimpan untuk kueri uji (supaya angkanya sama persis dengan
metrik) dan jalur vektor untuk unggahan atau citra galeri yang diklik.
"""
import numpy as np

import data as D
from bangun_db.metrik import l2n
from bangun_db.vektor import fuse, gabung

# Galeri yang dibaca untuk pencarian langsung; Model 2 diturunkan dari dinov2 + biomedclip.
_GALERI_DASAR = ("dinov2", "biomedclip", "densenet121", "klasik_hsv", "klasik_gab", "hsv")


def deskriptor_klasik(subset):
    par = D.meta(subset)["parameter"].get("klasik_s1", {})
    return "klasik_hsv" if par.get("deskriptor") == "Warna HSV" else "klasik_gab"


def siapkan_klasik(raw, stat):
    """Fitur klasik mentah 174-d menjadi vektor siap cari, rumus sama dengan bangun_db.vektor.siap_klasik."""
    raw = np.asarray(raw, np.float32)[None]
    bagian = {}
    for nama, sl in (("hsv", slice(0, 128)), ("lbp", slice(128, 156))):
        x = raw[:, sl]
        bagian[nama] = l2n(np.sqrt(x / np.maximum(x.sum(1, keepdims=True), 1e-12)))
    mu, sd = np.asarray(stat["glcm_mean"], np.float32), np.asarray(stat["glcm_sd"], np.float32)
    bagian["glcm"] = l2n((raw[:, 156:174] - mu) / sd)
    gab = (np.hstack([bagian["hsv"], bagian["lbp"], bagian["glcm"]]) / np.sqrt(3)).astype(np.float32)
    return {"klasik_hsv": bagian["hsv"][0], "hsv": bagian["hsv"][0], "klasik_gab": gab[0]}


def vektor_galeri(sub, i):
    """Vektor tersimpan satu citra latih, untuk menjadikannya kueri baru."""
    return {nama: np.asarray(D.galeri(sub, nama)[int(i)], np.float32) for nama in _GALERI_DASAR}


def _aqe(q, Gd, k, alpha, kecuali=None):
    """alpha-QE satu kueri terhadap galeri DBA (rumus bangun_db.vektor.alpha_qe), tanpa menyalin galeri."""
    s = _dot(Gd, q)
    if kecuali is not None:
        s[kecuali] = -np.inf
    idx = np.argpartition(-s, k - 1)[:k]
    w = np.clip(s[idx], 0, None) ** alpha
    return l2n((q + w @ np.asarray(Gd[idx], np.float32))[None])[0]


def skor_langsung(sub, metode, vektor, kecuali=None, k=10):
    """Top-k satu metode untuk vektor kueri (dict nama -> array), dari galeri float16 di disk.

    `kecuali`: indeks galeri yang tidak boleh muncul (citra latih yang sedang menjadi kueri);
    indeks itu juga tidak ikut sebagai tetangga alpha-QE.
    """
    m3 = D.meta(sub)["model3"]
    if metode in ("klasik", "densenet121", "biomedclip", "model1_dinov2"):
        nama = {"klasik": deskriptor_klasik(sub), "model1_dinov2": "dinov2"}.get(metode, metode)
        s = _dot(D.galeri(sub, nama), vektor[nama])
    elif metode == "model2_fusi":
        # fuse(a, b) . fuse(a', b') = (a.a' + b.b') / 2
        s = (_dot(D.galeri(sub, "dinov2"), vektor["dinov2"])
             + _dot(D.galeri(sub, "biomedclip"), vektor["biomedclip"])) / 2
    elif metode == "model3_fusi_rerank":
        Gd = D.galeri(sub, "model3_dba")
        q2 = fuse(vektor["dinov2"][None], vektor["biomedclip"][None])[0]
        s = _dot(Gd, _aqe(q2, Gd, m3["k"], m3["alpha"], kecuali))
    elif metode == "model4_fusi_hsv":
        p = D.meta(sub)["model4"]
        q2 = fuse(vektor["dinov2"][None], vektor["biomedclip"][None])
        h = vektor["hsv"][None]
        if p["jenis"] == "awal":
            G4 = D.galeri(sub, "model4_dba")
            s = _dot(G4, _aqe(gabung(q2, h, p["w"])[0], G4, p["k"], p["alpha"], kecuali))
        else:
            # gabung(A, H, w) . gabung(A', H', w) = w A.A' + (1 - w) H.H'
            Gd = D.galeri(sub, "model3_dba")
            q3 = _aqe(q2[0], Gd, m3["k"], m3["alpha"], kecuali)
            s = p["w"] * _dot(Gd, q3) + (1 - p["w"]) * _dot(D.galeri(sub, "hsv"), h[0])
    else:
        raise ValueError(metode)
    if kecuali is not None:
        s[kecuali] = -np.inf
    urut = np.argpartition(-s, k - 1)[:k]
    urut = urut[np.argsort(-s[urut], kind="stable")]
    return urut.astype(np.int32), s[urut].astype(np.float32)


def _dot(G, q):
    s = np.empty(len(G), np.float32)
    q = np.asarray(q, np.float32)
    for i in range(0, len(G), 4096):
        s[i:i + 4096] = np.asarray(G[i:i + 4096], dtype=np.float32) @ q
    return s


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


def cari_vektor(sub, vektor, kecuali=None, k=5):
    """Semua metode untuk satu vektor kueri hasil unggahan atau citra galeri yang diklik."""
    return {m: skor_langsung(sub, m, vektor, kecuali=kecuali, k=k)
            for m in D.METODE if D.sel(sub, m, "s2") is not None}
