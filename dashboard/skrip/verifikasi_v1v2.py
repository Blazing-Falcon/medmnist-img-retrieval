"""V1 + V2: buktikan angka db sama dengan riset.

V1  Hitung ulang ACC@1, ACC@5, mMV@5, mAP@5, P@10 dari top-k db untuk ketujuh metode,
    dua subset, S2 (plus sel lain yang juga dibangun), lalu bandingkan dengan
    `angka_rujukan.json` milik juan.
V2  Bandingkan daftar top-10 dengan `eksperimen/lokal/hasil/analisis/topk_*.npz`.

Jalankan: python skrip/verifikasi_v1v2.py   (menulis .agent/bukti/v1v2.json)
"""
import json
import os

import numpy as np

from bangun_db.metrik import ringkas_dari_topk

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(HERE, "db")
BUKTI = os.path.join(os.path.dirname(HERE), ".agent", "bukti")


def muat_metrik():
    with open(os.path.join(DB, "metrik.json"), encoding="utf-8") as f:
        return json.load(f)


def hitung_ulang(sub, metode, scen, M):
    yq = np.load(os.path.join(DB, sub, "label_test.npy"))
    yg = np.load(os.path.join(DB, sub, "label_train.npy"))
    z = np.load(os.path.join(DB, sub, "topk", f"{metode}_{scen}.npz"))
    ncls = len(M["kelas"][sub])
    return ringkas_dari_topk(z["idx"], z["sim"].astype(np.float32), yq, yg, ncls)


def v1(M):
    baris, gagal = [], 0
    for kunci, v in sorted(M["nilai"].items()):
        sub, metode, scen = kunci.split("|")
        if v.get("sumber") != "db":
            continue
        ulang = hitung_ulang(sub, metode, scen, M)
        ruj = M["rujukan"].get(kunci)
        for met in ("ACC@1", "ACC@5", "mMV@5", "mAP@5", "P@10"):
            a = ulang[met]
            b = v["test"][met]
            c = ruj["test"][met] if ruj else None
            beda_db = round(a - b, 6)
            beda_ruj = round(a - c, 4) if c is not None else None
            ok = abs(beda_db) < 1e-6
            if not ok:
                gagal += 1
            baris.append({"sel": kunci, "metrik": met, "hitung_ulang": round(a, 4),
                          "db": round(b, 4), "rujukan": c, "beda_db": beda_db,
                          "beda_rujukan": beda_ruj, "sama": ok})
    return baris, gagal


def v2(M):
    """Bandingkan indeks top-10 db dengan npz analisis riset (kedua arah)."""
    riset = os.environ.get("RISET_DIR", "")
    ana = os.path.join(riset, "..", "lokal", "hasil", "analisis")
    ana = os.path.abspath(ana)
    pasangan = {"model3_fusi_rerank_s2": "topk_model3_s2", "model2_fusi_s2": "topk_model2_s2",
                "biomedclip_s2": "topk_biomedclip_s2", "klasik_s1": "topk_klasik_s1"}
    keluar = []
    for sel, pola in pasangan.items():
        metode, _, scen = sel.rpartition("_")
        for sub in ("bloodmnist", "pathmnist"):
            p = os.path.join(ana, f"{pola}_{sub}.npz")
            q = os.path.join(DB, sub, "topk", f"{sel}.npz")
            if not (os.path.exists(q) and os.path.exists(p)):
                keluar.append({"sel": sel, "subset": sub, "status": "berkas belum ada"})
                continue
            r = np.load(p)
            d = np.load(q)
            # berkas riset menyimpan kunci berbeda-beda; ambil larik (n, k) yang bentuknya cocok
            rr = _larik_indeks(r)
            dd = d["idx"]
            if rr.shape != dd.shape:
                keluar.append({"sel": sel, "subset": sub, "status": "bentuk beda",
                               "riset": list(rr.shape), "db": list(dd.shape)})
                continue
            sama = (rr == dd).all(1)
            beda = int((~sama).sum())
            keluar.append({"sel": sel, "subset": sub, "status": "ok" if beda == 0 else "beda",
                           "n": int(len(rr)), "baris_beda": beda,
                           "fraksi": round(beda / len(rr), 6)})
    return keluar


def _larik_indeks(z):
    for k in z.files:
        a = z[k]
        if a.ndim == 2 and a.shape[1] == 10 and np.issubdtype(a.dtype, np.integer):
            return a
    raise SystemExit(f"tidak menemukan larik indeks (n,10) di {z.files}")


def main():
    os.makedirs(BUKTI, exist_ok=True)
    M = muat_metrik()
    baris, gagal = v1(M)
    beda_ruj = [b for b in baris if b["beda_rujukan"] is not None and abs(b["beda_rujukan"]) > 1e-6]
    v2_hasil = v2(M)
    keluar = {"v1_sel": len({b["sel"] for b in baris}), "v1_baris": len(baris), "v1_gagal": gagal,
              "v1_beda_vs_rujukan": beda_ruj, "v1": baris, "v2": v2_hasil}
    with open(os.path.join(BUKTI, "v1v2.json"), "w", encoding="utf-8") as f:
        json.dump(keluar, f, ensure_ascii=False, indent=1)
    print(f"V1: {len({b['sel'] for b in baris})} sel, {len(baris)} angka, gagal={gagal}, "
          f"beda vs rujukan={len(beda_ruj)}")
    for b in beda_ruj[:20]:
        print(f"  rujukan  {b['sel']:42s} {b['metrik']:6s} db={b['hitung_ulang']:8.4f} "
              f"rujukan={b['rujukan']:8.4f} d={b['beda_rujukan']:+.4f}")
    for x in v2_hasil:
        print("V2", x)


if __name__ == "__main__":
    main()
