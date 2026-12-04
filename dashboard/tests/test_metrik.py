"""V1 dan V2: angka dan daftar top-10 di db sama dengan riset."""
import os

import numpy as np
import pytest

from bangun_db.metrik import ringkas_dari_topk

KUNCI = ("ACC@1", "ACC@5", "mMV@5", "mAP@5", "P@10")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Sel yang selisihnya lebih dari satu kueri, dengan nilai yang diharapkan dan sebabnya.
# DenseNet121 BloodMNIST S1: fitur `eksperimen/lokal` (sumber angka rujukan) tidak ada lagi di disk;
# fitur `eksperimen/lengkap` memberi 85,5013, sama persis dengan ringkasan_hasil.json run lengkap.
PENGECUALIAN = {("bloodmnist", "densenet121_s1", "ACC@1"): 85.5013}


def rujukan():
    from bangun_db.bangun import baca_rujukan
    return baca_rujukan()


def hitung_ulang(D, sub, metode, scen):
    idx, sim = D.topk(sub, metode, scen)
    return ringkas_dari_topk(idx, sim.astype(np.float32), D.label(sub, "test"),
                             D.label(sub, "train"), len(D.kelas(sub)))


def test_angka_db_dari_topk(db_siap):
    """Setiap angka di metrik.json bisa dihitung ulang dari top-k yang tersimpan."""
    D = db_siap
    beda = []
    for kunci, v in sorted(D.metrik()["nilai"].items()):
        sub, metode, scen = kunci.split("|")
        m = hitung_ulang(D, sub, metode, scen)
        beda += [(kunci, k, v["test"][k], m[k]) for k in KUNCI if abs(m[k] - v["test"][k]) > 1e-6]
    assert not beda, beda[:5]


def test_angka_sama_dengan_rujukan(db_siap):
    """V1: tiap sel riset (S1, S2, S3, Model 4) berselisih paling banyak satu kueri dari rujukan."""
    D = db_siap
    beda = []
    for sub, sel in rujukan()["subset"].items():
        satu_kueri = 100 / len(D.label(sub, "test"))
        for nama, r in sel.items():
            metode, _, scen = nama.rpartition("_")
            m = hitung_ulang(D, sub, metode, scen)
            for k in KUNCI:
                harap = PENGECUALIAN.get((sub, nama, k))
                if harap is not None:
                    ok = abs(m[k] - harap) < 1e-3
                else:
                    # rujukan dibulatkan ke 4 desimal
                    ok = abs(m[k] - r["test"][k]) <= satu_kueri + 1e-4
                if not ok:
                    beda.append((sub, nama, k, r["test"][k], round(m[k], 4)))
    assert not beda, beda


@pytest.mark.parametrize("sub", ["bloodmnist", "pathmnist"])
def test_map_penuh_model3(db_siap, sub):
    """mAP atas peringkat penuh (bukan dari top-10) untuk Model 3 S2."""
    v = db_siap.sel(sub, "model3_fusi_rerank", "s2")["test"]["mAP"]
    assert abs(v - rujukan()["subset"][sub]["model3_fusi_rerank_s2"]["test"]["mAP"]) < 0.01


ANALISIS = {"model3_fusi_rerank_s2": "topk_model3_s2", "model2_fusi_s2": "topk_model2_s2",
            "biomedclip_s2": "topk_biomedclip_s2", "klasik_s1": "topk_klasik_s1"}


@pytest.mark.riset
@pytest.mark.parametrize("sub", ["bloodmnist", "pathmnist"])
@pytest.mark.parametrize("sel", sorted(ANALISIS))
def test_top10_sama_dengan_analisis_riset(db_siap, sub, sel):
    """V2: baris yang berbeda hanya bertukar urutan di antara skor yang hampir sama.

    Batas |dsim| < 1e-3 per peringkat. PathMNIST Model 2/3 boleh melewatinya pada paling banyak
    0,1% baris (maks 5e-3): fitur run lokal di balik berkas analisis tidak ada lagi, dan DBA
    PathMNIST punya 52 tetangga berskor seri di batas k yang dipecah berbeda oleh GPU dan CPU.
    """
    akar = os.environ.get("RISET_DIR", r"H:\Project\medmnist-retrieval")
    p = os.path.join(akar, "eksperimen", "lokal", "hasil", "analisis", f"{ANALISIS[sel]}_{sub}.npz")
    assert os.path.exists(p), f"berkas analisis riset tidak ada: {p} (setel RISET_DIR)"
    r = np.load(p)
    metode, _, scen = sel.rpartition("_")
    idx, sim = db_siap.topk(sub, metode, scen)
    ds = np.abs(r["sim"].astype(np.float32) - sim.astype(np.float32)).max(1)
    lewat = ds > 1e-3
    if sub == "pathmnist" and sel in ("model2_fusi_s2", "model3_fusi_rerank_s2"):
        assert lewat.mean() <= 0.001 and ds.max() < 5e-3, (int(lewat.sum()), float(ds.max()))
    else:
        assert not lewat.any(), (int(lewat.sum()), float(ds.max()))
    # baris yang daftar indeksnya beda tetap sebagian kecil
    assert (r["idx"] != idx).any(1).mean() < 0.05
