"""Metrik temu kembali, disalin dari eksperimen/lokal/medret.py (per_query, ringkas).

Kode di sini harus tetap sama dengan riset: ACC@1, ACC@5, mMV@5, mAP@5, P@10 dihitung
dari lima peringkat teratas saja, sedangkan mAP penuh butuh seluruh peringkat.
"""
import numpy as np

METRIK = ("ACC@1", "ACC@5", "mMV@5", "mAP@5", "P@10", "mAP")


def l2n(x):
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def peringkat_lima(idx, yq, yg, ncls):
    """Skor per kueri dari 10 tetangga teratas (idx urut mirip menurun).

    P@10 memakai sepuluh kolom; ACC@k, mMV@5, mAP@5, P@1 dan P@5 hanya lima kolom
    teratas, sama seperti riset.
    """
    lab = yg[idx[:, :5]]
    rel = (lab == yq[:, None]).astype(np.float64)
    rel10 = (yg[idx[:, :10]] == yq[:, None]).astype(np.float64)
    ranks = np.arange(1, 6, dtype=np.float64)
    out = {}
    for k in (1, 3, 5):
        out[f"ACC@{k}"] = rel[:, :k].max(1)
    # majority vote 5 tetangga; seri dihitung benar bila label kueri ikut terikat
    votes = np.zeros((len(idx), ncls))
    for j in range(5):
        np.add.at(votes, (np.arange(len(idx)), lab[:, j]), 1.0)
    out["mMV@5"] = (votes[np.arange(len(idx)), yq] == votes.max(1)).astype(np.float64)
    p5 = rel.cumsum(1) / ranks
    out["mAP@5"] = (p5 * rel).sum(1) / np.maximum(rel.sum(1), 1.0)
    for k in (1, 5):
        out[f"P@{k}"] = rel[:, :k].mean(1)
    out["P@10"] = rel10.mean(1)
    return out


def per_query_penuh(sim, yq, yg, ncls):
    """Seperti per_query riset: dari matriks kemiripan penuh, satu potongan kueri."""
    lab = yg[np.argsort(-sim, axis=1)]
    rel = (lab == yq[:, None]).astype(np.float64)
    ranks = np.arange(1, sim.shape[1] + 1, dtype=np.float64)
    out = {}
    for k in (1, 3, 5):
        out[f"ACC@{k}"] = rel[:, :k].max(1)
    votes = np.zeros((len(sim), ncls))
    for j in range(5):
        np.add.at(votes, (np.arange(len(sim)), lab[:, j]), 1.0)
    out["mMV@5"] = (votes[np.arange(len(sim)), yq] == votes.max(1)).astype(np.float64)
    p5 = rel[:, :5].cumsum(1) / ranks[:5]
    out["mAP@5"] = (p5 * rel[:, :5]).sum(1) / np.maximum(rel[:, :5].sum(1), 1.0)
    for k in (1, 5, 10):
        out[f"P@{k}"] = rel[:, :k].mean(1)
    out["mAP"] = (rel.cumsum(1) / ranks * rel).sum(1) / np.maximum(rel.sum(1), 1.0)
    return out


def ringkas(pq, yq, ncls, ci=False):
    s = {k: float(100 * np.asarray(v).mean()) for k, v in pq.items()}
    pc = [float(100 * np.asarray(pq["ACC@1"])[yq == c].mean()) if (yq == c).any() else float("nan")
          for c in range(ncls)]
    s["ACC@1 per kelas"] = pc
    s["ACC@1 makro"] = float(np.nanmean(pc))
    if ci:
        idx = np.random.default_rng(0).integers(0, len(yq), (1000, len(yq)))
        for m in ("ACC@1", "mAP"):
            if m not in pq:
                continue
            b = 100 * np.asarray(pq[m])[idx].mean(1)
            s[f"{m} CI95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    return s


def ringkas_dari_topk(idx, sim, yq, yg, ncls, ci=False):
    return ringkas(peringkat_lima(idx, yq, yg, ncls), yq, ncls, ci=ci)


def topk(A, G, k=10, chunk=512):
    """Top-k tetangga per baris A terhadap G (baris sudah unit norm), float32, per potongan."""
    I = np.empty((len(A), k), np.int32)
    S = np.empty((len(A), k), np.float32)
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk]
        s = a @ G.T
        part = np.argpartition(-s, k - 1, axis=1)[:, :k]
        val = np.take_along_axis(s, part, axis=1)
        order = np.argsort(-val, axis=1, kind="stable")
        I[i:i + chunk] = np.take_along_axis(part, order, axis=1)
        S[i:i + chunk] = np.take_along_axis(val, order, axis=1)
    return I, S
