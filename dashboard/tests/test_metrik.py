"""V1: setiap angka yang ditampilkan dapat dihitung ulang dari db/<subset>/topk/."""
import numpy as np
import pytest

from bangun_db.metrik import ringkas_dari_topk

KUNCI = ("ACC@1", "ACC@5", "mMV@5", "mAP@5", "P@10")


def test_angka_cocok_dengan_topk(db_siap):
    D = db_siap
    M = D.metrik()
    beda = []
    for kunci, v in sorted(M["nilai"].items()):
        sub, metode, scen = kunci.split("|")
        if v.get("sumber") != "db":
            continue
        idx, sim = D.topk(sub, metode, scen)
        m = ringkas_dari_topk(idx, sim.astype(np.float32),
                              D.label(sub, "test"), D.label(sub, "train"), len(D.kelas(sub)))
        for k in KUNCI:
            if abs(m[k] - v["test"][k]) > 1e-6:
                beda.append((kunci, k, v["test"][k], m[k]))
    assert not beda, beda[:5]


def test_topk_bentuk_dan_urut(db_siap):
    D = db_siap
    idx, sim = D.topk("bloodmnist", "model3_fusi_rerank", "s2")
    assert idx.shape[1] == 10
    assert idx.shape[0] == len(D.label("bloodmnist", "test"))
    assert (idx >= 0).all() and (idx < len(D.label("bloodmnist", "train"))).all()
    assert np.all(np.diff(sim.astype(np.float32), axis=1) <= 1e-6)


@pytest.mark.parametrize("metode", ["model2_fusi", "model3_fusi_rerank", "biomedclip", "klasik"])
def test_metrik_naik_dari_s1_ke_s2(db_siap, metode):
    D = db_siap
    s1 = D.sel("bloodmnist", metode, "s1")
    s2 = D.sel("bloodmnist", metode, "s2")
    if not s1 or not s2:
        pytest.skip("sel tidak dibangun")
    assert s2["test"]["ACC@1"] >= s1["test"]["ACC@1"] - 1e-9
