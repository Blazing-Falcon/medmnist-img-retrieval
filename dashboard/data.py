"""Akses data: metrik, galeri, top-k, ubin gambar, dan konfigurasi.

Semua modul aplikasi membaca lewat sini. Tidak ada angka yang ditulis di templat:
setiap angka berasal dari `db/metrik.json` atau dari berkas `db/<subset>/`.
"""
import functools
import json
import os

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(BASE, "app")
DB = os.environ.get("DASH_DB") or os.path.join(BASE, "db")

# urutan metode di setiap halaman
METODE = ["klasik", "densenet121", "biomedclip", "model1_dinov2", "model2_fusi",
          "model3_fusi_rerank", "model4_fusi_hsv"]
SUBSET = ("bloodmnist", "pathmnist")
UKURAN = {"bloodmnist": 224, "pathmnist": 128}


def _baca_json(path, baku=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        if baku is not None:
            return baku
        raise


@functools.lru_cache(maxsize=1)
def manifest():
    return _baca_json(os.path.join(DB, "manifest.json"), {})


@functools.lru_cache(maxsize=1)
def metrik():
    return _baca_json(os.path.join(DB, "metrik.json"))


def sel(subset, metode, skenario):
    """Baris metrik untuk satu sel; None bila belum dibangun."""
    return metrik()["nilai"].get(f"{subset}|{metode}|{skenario}")


def tersedia():
    """Subset dan skenario yang benar-benar ada di db (untuk menu)."""
    out = {}
    for s in SUBSET:
        scen = sorted({k.split("|")[2] for k in metrik()["nilai"] if k.startswith(s + "|")})
        if scen:
            out[s] = scen
    return out


def skenario_semua(subset):
    return sorted({k.split("|")[2] for k in metrik()["nilai"] if k.startswith(subset + "|")})


@functools.lru_cache(maxsize=8)
def meta(subset):
    return _baca_json(os.path.join(DB, subset, "meta.json"))


def label_metode(subset):
    """Label tiap metode; label klasik mengikuti deskriptor yang dipakai subset itu."""
    lab = dict(metrik()["metode"])
    desk = meta(subset)["parameter"].get("klasik_s1", {}).get("deskriptor")
    lab["klasik"] = "Klasik: histogram HSV" if desk == "Warna HSV" else "Klasik: gabungan"
    return lab


def kelas(subset):
    return meta(subset)["kelas"]


def kode_kelas(subset):
    return meta(subset)["kode"]


@functools.lru_cache(maxsize=8)
def label(subset, split):
    return np.load(os.path.join(DB, subset, f"label_{split}.npy"))


@functools.lru_cache(maxsize=16)
def galeri(subset, nama):
    """Vektor galeri float16, dipetakan ke memori supaya RAM tetap kecil."""
    return np.load(os.path.join(DB, subset, "galeri", f"{nama}.npy"), mmap_mode="r")


@functools.lru_cache(maxsize=16)
def topk(subset, metode, skenario):
    z = np.load(os.path.join(DB, subset, "topk", f"{metode}_{skenario}.npz"))
    return z["idx"], z["sim"]


@functools.lru_cache(maxsize=8)
def peringkat_m2(subset):
    p = os.path.join(DB, subset, "peringkat_m2_untuk_m3.npy")
    if not os.path.exists(p):
        return None
    return np.load(p, mmap_mode="r")


@functools.lru_cache(maxsize=8)
def contoh(subset):
    return _baca_json(os.path.join(DB, subset, "contoh.json"))


@functools.lru_cache(maxsize=8)
def ambang_ood(subset):
    return _baca_json(os.path.join(DB, subset, "ambang_ood.json"), {})


@functools.lru_cache(maxsize=8)
def klasik_stat(subset):
    return _baca_json(os.path.join(DB, subset, "klasik_stat.json"))


@functools.lru_cache(maxsize=16)
def ubun(subset, split):
    """(offset, panjang) tiap ubin WebP dalam berkas .bin."""
    return np.load(os.path.join(DB, subset, "gambar", f"{split}.idx.npy"))


def ubin_bytes(subset, split, i, asli=False):
    """Berkas WebP satu ubin. `asli` memakai gambar ukuran asli (kueri uji)."""
    nama = "test_native" if asli else split
    off, pan = ubun(subset, "test_native" if asli else split)[i]
    with open(os.path.join(DB, subset, "gambar", f"{nama}.bin"), "rb") as f:
        f.seek(int(off))
        return f.read(int(pan))


@functools.lru_cache(maxsize=1)
def config():
    """`dashboard/config.local.toml` bila ada, selain itu nilai contoh."""
    path = os.path.join(BASE, "config.local.toml")
    isi = {}
    if os.path.exists(path):
        try:
            import tomllib
            with open(path, "rb") as f:
                isi = tomllib.load(f)
        except Exception:
            isi = {}
    baku = {"sitasi": "contoh", "penulis": "", "pembimbing": "", "program": "",
            "tautan_laporan": "", "tautan_kode": "", "judul": "Temu Kembali Citra Medis Zero-Shot"}
    situs = dict(baku)
    situs.update({k: v for k, v in (isi.get("situs") or {}).items() if v})
    situs["ada_config"] = os.path.exists(path)
    return situs


def format_angka(x, desimal=2):
    """Format Indonesia: desimal koma."""
    if x is None:
        return "–"
    s = f"{x:.{desimal}f}"
    return s.replace(".", ",")


def persen(x, desimal=1):
    return format_angka(x, desimal)
