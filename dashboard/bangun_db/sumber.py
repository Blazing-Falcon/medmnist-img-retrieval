"""Baca data riset: fitur tersimpan, label, dan nama kelas."""
import json
import os

import numpy as np

SUBSET = ("bloodmnist", "pathmnist")
SPLIT = ("train", "val", "test")
SKENARIO = ("s1", "s2", "s3")
UKURAN = {"bloodmnist": 224, "pathmnist": 128}
NCLS = {"bloodmnist": 8, "pathmnist": 9}


def riset_dir():
    """Folder eksperimen yang berisi `kerja/fitur` dan `kerja/data`.

    `RISET_DIR` boleh menunjuk akar klon riset atau langsung folder eksperimennya. Dari akar,
    `eksperimen/lokal` dipakai bila fiturnya masih ada (run di balik angka laporan),
    selain itu `eksperimen/lengkap`.
    """
    p = os.environ.get("RISET_DIR")
    if not p:
        raise SystemExit("RISET_DIR belum diisi; arahkan ke akar klon medmnist-retrieval")
    p = os.path.abspath(p)
    if os.path.isdir(_fitur_dir(p)):
        return p
    for nama in ("lokal", "lengkap"):
        calon = os.path.join(p, "eksperimen", nama)
        if os.path.isdir(_fitur_dir(calon)):
            return calon
    raise SystemExit(f"tidak ada kerja/fitur di bawah {p}")


def akar_riset(d):
    """Akar klon riset (folder yang memuat .git) dari folder eksperimen."""
    p = d
    while p != os.path.dirname(p):
        if os.path.exists(os.path.join(p, ".git")):
            return p
        p = os.path.dirname(p)
    return None


def _fitur_dir(d):
    return os.path.join(d, "kerja", "fitur")


def muat_fitur(d, subset, scen, nama, split=None):
    f = os.path.join(_fitur_dir(d), f"{subset}_{scen}_{nama}_{split}.npy")
    return np.load(f)


def muat_semua_fitur(d, subset, scen, nama):
    return {s: muat_fitur(d, subset, scen, nama, s) for s in SPLIT}


def muat_label(d, subset):
    uk = UKURAN[subset]
    return {s: np.load(os.path.join(d, "kerja", "data", f"{subset}_{uk}_{s}_labels.npy")).ravel().astype(np.int16)
            for s in SPLIT}


def muat_citra(d, subset, split):
    f = os.path.join(d, "kerja", "data", f"{subset}_{UKURAN[subset]}_{split}_images.npy")
    return np.load(f, mmap_mode="r")


def nama_kelas(d):
    p = os.path.join(d, "kerja", "data", "kelas.json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    return None


def nomor_kelas(fitur_dir, subset):
    """Urutan kelas tersimpan di riset; dicek lewat jumlah kelas tiap subset."""
    return NCLS[subset]
