"""Vektor temu kembali: DBA, alpha-QE, gabung berbobot, dan ambang OOD.

Rumusnya sama dengan eksperimen/lokal/medret.py (dba, alpha_qe, _knn, _wsum, gabung);
di sini dipakai numpy float32 per potongan supaya galeri PathMNIST (90 ribu x 896)
muat di RAM.
"""
import numpy as np

from .metrik import l2n


def knn(A, G, k, chunk=512):
    I = np.empty((len(A), k), np.int32)
    S = np.empty((len(A), k), np.float32)
    for i in range(0, len(A), chunk):
        s = A[i:i + chunk] @ G.T
        part = np.argpartition(-s, k - 1, axis=1)[:, :k]
        val = np.take_along_axis(s, part, axis=1)
        order = np.argsort(-val, axis=1, kind="stable")
        I[i:i + chunk] = np.take_along_axis(part, order, axis=1)
        S[i:i + chunk] = np.take_along_axis(val, order, axis=1)
    return I, S


def wsum(G, idx, S, alpha):
    w = np.clip(S, 0, None) ** alpha
    out = np.empty((len(idx), G.shape[1]), np.float32)
    for i in range(0, len(idx), 1024):
        out[i:i + 1024] = np.einsum("nk,nkd->nd", w[i:i + 1024], G[idx[i:i + 1024]])
    return out


def dba(G, k, alpha):
    idx, S = knn(G, G, k + 1)
    return l2n(wsum(G, idx, S, alpha))


def alpha_qe(Q, G, k, alpha):
    idx, S = knn(Q, G, k)
    return l2n(Q + wsum(G, idx, S, alpha))


def gabung(A, H, w):
    """[sqrt(w) A, sqrt(1 - w) H]: baris unit-norm tetap unit norm."""
    return np.hstack([np.sqrt(w) * A, np.sqrt(1 - w) * H]).astype(np.float32)


def fuse(a, b):
    return (np.hstack([a, b]) / np.sqrt(2)).astype(np.float32)


def siap_klasik(raw):
    """fitur_klasik_siap riset: tiap bagian dinormalkan, GLCM dibakukan dengan statistik train."""
    gl = slice(156, 174)
    mu, sd = raw["train"][:, gl].mean(0), raw["train"][:, gl].std(0) + 1e-8
    fk = {}
    for nama, sl in (("Warna HSV", slice(0, 128)), ("LBP", slice(128, 156)), ("GLCM", gl)):
        if nama == "GLCM":
            fk[nama] = {s: l2n((raw[s][:, sl] - mu) / sd) for s in raw}
        else:
            v = raw[s] if False else None  # noqa: F841
            fk[nama] = {s: l2n(np.sqrt(raw[s][:, sl] / np.maximum(raw[s][:, sl].sum(1, keepdims=True), 1e-12)))
                        for s in raw}
    fk["Gabungan klasik"] = {s: (np.hstack([fk[n][s] for n in ("Warna HSV", "LBP", "GLCM")]) / np.sqrt(3)).astype(np.float32)
                             for s in raw}
    return fk, {"glcm_mean": mu.tolist(), "glcm_sd": sd.tolist()}
