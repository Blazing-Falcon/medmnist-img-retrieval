# Helpers for 09_s3m_macenko.ipynb and 10_model4_lanjutan.ipynb: guarded Macenko check, Model 4 (Model 3 + HSV)
# chosen on val only, and val/test domain-shift analyses. Features and metrics come from medret.
import os, json
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import medret as mr
import praproses
from analisis import KELAS

OUT = os.path.join(mr.HASIL, 'tahap08')
GAMBAR = os.path.join(OUT, 'gambar')
os.makedirs(GAMBAR, exist_ok=True)


def simpan_json(obj, nama):
    with open(os.path.join(OUT, nama), 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def tampil(nama, lebar=1000):
    """Downscaled preview of a saved figure, so the notebook does not embed the full-resolution PNG."""
    import io
    from PIL import Image as PImage
    from IPython.display import Image, display
    im = PImage.open(os.path.join(GAMBAR, nama))
    im.thumbnail((lebar, 10 * lebar))
    buf = io.BytesIO(); im.save(buf, format='PNG', optimize=True)
    display(Image(buf.getvalue()))


# ---------------------------------------------------------------- guarded Macenko (S3m)

def status_macenko(split, sub='pathmnist'):
    """macenko_status for every image of a split, in parallel over CPU cores."""
    from joblib import Parallel, delayed
    X, ref = mr.citra(sub, split, 's1'), mr.referensi_macenko()
    parts = np.array_split(np.arange(len(X)), 64)
    res = Parallel(n_jobs=-1)(delayed(praproses.macenko_status)(np.array(X[p[0]:p[-1] + 1]), ref) for p in parts if len(p))
    return np.concatenate(res)


def beda_rata(split, scen, sub='pathmnist', chunk=4096):
    """Mean absolute difference per image between the S1 image and its S3 or S3m copy, in grey levels."""
    A, B = mr.citra(sub, split, 's1'), mr.citra(sub, split, scen)
    return np.concatenate([np.abs(np.asarray(B[i:i + chunk], np.float32) - np.asarray(A[i:i + chunk], np.float32))
                           .reshape(min(chunk, len(A) - i), -1).mean(1) for i in range(0, len(A), chunk)])


def gambar_s3m(contoh, nama, sub='pathmnist'):
    """Columns = images, rows = S1, S3, S3m."""
    fig, axes = plt.subplots(3, len(contoh), figsize=(1.9 * len(contoh), 6.2), squeeze=False)
    for c, (split, i) in enumerate(contoh):
        y = int(mr.label(sub, split)[i])
        for r, scen in enumerate(('s1', 's3', 's3m')):
            ax = axes[r, c]
            ax.imshow(mr.citra(sub, split, scen)[i]); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f'{split} {i} {scen.upper()}\n{KELAS[sub][y]}' if r == 0 else scen.upper(), fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(GAMBAR, nama), dpi=150); plt.close(fig)


# ---------------------------------------------------------------- Model 4: Model 3 S2 + HSV, chosen on val only

BOBOT = tuple(round(0.1 * i, 1) for i in range(11))
GRID_KA = tuple((k, a) for k in (2, 5, 10, 20) for a in (1, 3, 5))


def gabung(A, H, w):
    """[sqrt(w) A, sqrt(1 - w) H]: unit-norm rows stay unit norm; w = 1 keeps A, w = 0 keeps H."""
    return np.hstack([np.sqrt(w) * A, np.sqrt(1 - w) * H]).astype(np.float32)


def bahan(sub):
    """S2 features of Model 3 and HSV (S1 = S2 for HSV), with Model 3's val-chosen k and alpha."""
    tok = mr.token_dinov2(sub, 's2')
    d, b = mr.fitur(sub, 's2', f'dinov2s-{tok}'), mr.fitur(sub, 's2', 'biomedclip-img')
    f2 = {s: mr.fuse(d[s], b[s]) for s in mr.SPLIT}
    j3 = mr.baca('model3_fusi_rerank', sub, 's2')
    k, a = j3['parameter']['k'], j3['parameter']['alpha']
    Qt, Gd = mr.rerank(f2['test'], f2['train'], k, a)
    m3 = {'train': Gd, 'val': mr.alpha_qe(f2['val'], Gd, k, a), 'test': Qt}
    hsv = mr.fitur_klasik_siap(sub, 's1')['Warna HSV']
    return {'f2': f2, 'm3': m3, 'hsv': hsv, 'j3': j3, 'y': mr.labels(sub), 'nc': mr.NCLS[sub]}


def vektor_akhir(B, split, w):
    """Late fusion: Model 3 vectors after re-ranking joined with HSV; the gallery side is the DBA gallery."""
    return gabung(B['m3'][split], B['hsv'][split], w)


def vektor_awal(B, w, k, a, splits=('val',)):
    """Early fusion: Model 2 vector joined with HSV, then DBA and alpha-QE on the joined vector."""
    f = {s: gabung(B['f2'][s], B['hsv'][s], w) for s in ('train', *splits)}
    Gd = mr.dba(f['train'], k, a)
    return Gd, {s: mr.alpha_qe(f[s], Gd, k, a) for s in splits}


def pq_val(Q, G, B):
    pq = mr.per_query(Q, G, B['y']['val'], B['y']['train'], B['nc'])
    return pq['ACC@1'].astype(np.float32), pq['mAP'].astype(np.float32)


def grid_val(B):
    """Per-query val ACC@1 and mAP for every candidate: late fusion over BOBOT and early fusion over BOBOT x GRID_KA."""
    out = {}
    for w in BOBOT:
        out[('akhir', w, None, None)] = pq_val(vektor_akhir(B, 'val', w), vektor_akhir(B, 'train', w), B)
    for w in BOBOT:
        for k, a in GRID_KA:
            Gd, Q = vektor_awal(B, w, k, a)
            out[('awal', w, k, a)] = pq_val(Q['val'], Gd, B)
    return out


def pilih(grid, kunci=None):
    """Highest mean val ACC@1, ties broken by mean val mAP (the study's selection rule)."""
    kunci = kunci or list(grid)
    return max(kunci, key=lambda c: (float(grid[c][0].sum()), float(grid[c][1].mean())))


def stabilitas(grid, kunci, n_boot=1000, seed=1):
    """How often each candidate is chosen when the val queries are resampled with replacement."""
    acc = np.stack([grid[c][0] for c in kunci], 1).astype(np.float64)
    mp = np.stack([grid[c][1] for c in kunci], 1).astype(np.float64)
    n = len(acc)
    rng = np.random.default_rng(seed)
    hit = np.zeros(len(kunci), np.int64)
    for _ in range(0, n_boot, 100):
        W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(100)]).astype(np.float64)
        # counts of correct queries are integers, so adding mAP / (n + 1) only breaks exact ties
        skor = W @ acc + (W @ mp) / (n + 1)
        np.add.at(hit, skor.argmax(1), 1)
    return {c: int(h) for c, h in zip(kunci, hit) if h}


def ci_boot(pq, metrik=('ACC@1', 'mAP@5', 'mMV@5', 'mAP'), n_boot=1000):
    """95% bootstrap CI with the same query resamples as medret.ringkas (rng 0)."""
    n = len(pq['ACC@1'])
    idx = np.random.default_rng(0).integers(0, n, (n_boot, n))
    return {m: [float(np.percentile(100 * pq[m][idx].mean(1), q)) for q in (2.5, 97.5)] for m in metrik}


def ci_selisih(pa, pb, metrik=('ACC@1', 'mAP@5', 'mAP'), n_boot=1000):
    """Paired bootstrap CI of the mean difference a - b (same resamples for both systems)."""
    n = len(pa['ACC@1'])
    idx = np.random.default_rng(0).integers(0, n, (n_boot, n))
    out = {}
    for m in metrik:
        d = 100 * (pa[m] - pb[m])
        b = d[idx].mean(1)
        out[m] = {'selisih': float(d.mean()), 'CI95': [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
    return out


def nama_kandidat(c):
    jenis, w, k, a = c
    return f'akhir w={w:.1f}' if jenis == 'akhir' else f'awal w={w:.1f} k={k} a={a}'


def gambar_bobot(val, test, pilih_w, sub, judul, nama):
    """ACC@1 and full mAP against w; val dashed, test solid (test is post-hoc, not used for the choice)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, m in zip(axes, ('ACC@1', 'mAP')):
        ax.plot(BOBOT, [val[f'{w:.1f}'][m] for w in BOBOT], '--o', color='C0', ms=3, label='val (seleksi)')
        ax.plot(BOBOT, [test[f'{w:.1f}'][m] for w in BOBOT], '-o', color='C1', ms=3, label='test (pasca-seleksi)')
        ax.axvline(pilih_w, color='k', lw=0.8, ls=':')
        ax.set_xlabel('w (bobot Model 3; 1 - w untuk HSV)'); ax.set_ylabel(m + ' (%)'); ax.grid(alpha=0.3)
        ax.set_title(f'{sub} {judul}: {m} (w terpilih {pilih_w:.1f})')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(GAMBAR, nama), dpi=150); plt.close(fig)


# ---------------------------------------------------------------- val/test domain shift

def top1(Q, G, chunk=1024):
    """Top-1 gallery index and cosine similarity per query."""
    Gt = torch.from_numpy(G).to(mr.dev)
    I, S = [], []
    for i in range(0, len(Q), chunk):
        q = torch.from_numpy(Q[i:i + chunk]).to(mr.dev)

        def hitung():
            s, idx = (q @ Gt.T).max(1)
            return mr._kemiripan_sah(s), (s, idx)

        s, idx = mr._gpu_ulang(hitung, 'top-1')
        I.append(idx.cpu().numpy()); S.append(s.float().cpu().numpy())
    del Gt
    return np.concatenate(I), np.concatenate(S)


def auroc(skor, benar):
    """Probability that a correct query scores higher than a wrong one (ties count half)."""
    from scipy.stats import rankdata
    r = rankdata(skor)
    n1, n0 = int(benar.sum()), int((~benar).sum())
    return float((r[benar].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float('nan')


def statistik_warna(sub, split, chunk=4096):
    """Per class: mean R, G, B over all pixels and mean HSV saturation (0-255), from the S1 images."""
    import cv2
    X, y = mr.citra(sub, split, 's1'), mr.label(sub, split)
    jum = np.zeros((mr.NCLS[sub], 4)); n = np.zeros(mr.NCLS[sub])
    for i in range(0, len(X), chunk):
        b = np.asarray(X[i:i + chunk]); yc = y[i:i + chunk]
        rgb = b.reshape(len(b), -1, 3).mean(1)
        sat = np.array([cv2.cvtColor(im, cv2.COLOR_RGB2HSV)[..., 1].mean() for im in b])
        np.add.at(jum, yc, np.hstack([rgb, sat[:, None]])); np.add.at(n, yc, 1)
    return jum / n[:, None], n


def cek_kembar(nama, sub='pathmnist'):
    """Cosine between each S3m feature and its twin, per split. The twin is the S3 feature when the image was
    normalised in both copies (status 0); otherwise the S3m image equals the S1 image, so the twin is the S2 feature
    (both use the 8-view TTA). Two extractions of the same input differ only by fp16 rounding."""
    st = np.load(os.path.join(OUT, 'status_s3m.npz'))
    out = {}
    for split in mr.SPLIT:
        A = mr.l2n(np.load(os.path.join(mr.FITUR, f'{sub}_s3m_{nama}_{split}.npy')))
        S3 = mr.l2n(np.load(os.path.join(mr.FITUR, f'{sub}_s3_{nama}_{split}.npy')))
        S2 = mr.l2n(np.load(os.path.join(mr.FITUR, f'{sub}_s2_{nama}_{split}.npy')))
        s = st[split] == 0
        cos = np.where(s, (A * S3).sum(1), (A * S2).sum(1))
        out[split] = {'cos': cos, 'min': float(cos.min()), 'persentil 0,1': float(np.percentile(cos, 0.1)),
                      'cos < 0,999': int((cos < 0.999).sum()), 'tidak hingga': int((~np.isfinite(A)).any(1).sum())}
    return out


# ---------------------------------------------------------------- recheck of the saved scenario grid

def _beda(ref, baru, jalur, out):
    """Collect |ref - baru| for every shared numeric metric under ref, keyed by its path."""
    for m in mr.METRIK + ('ACC@1 makro',):
        if m in ref and m in baru:
            out[f'{jalur} {m}'] = abs(float(ref[m]) - float(baru[m]))


def ulang_sel(metode, sub, scen):
    """Recompute one saved cell from the cached features (same selection rule as notebooks 01-06) and return the
    absolute difference of every val, test and variant metric against its JSON, plus the recomputed choice."""
    j, y, nc = mr.baca(metode, sub, scen), mr.labels(sub), mr.NCLS[sub]
    uji = lambda f, s: mr.uji(f[s], f['train'], y[s], y['train'], nc)[1]
    d = {}
    if metode == 'klasik':
        fk = mr.fitur_klasik_siap(sub, scen)
        var = {n: {'val': uji(f, 'val'), 'test': uji(f, 'test')} for n, f in fk.items()}
        pilih = max(var, key=lambda n: (var[n]['val']['ACC@1'], var[n]['val']['mAP']))
        for n, v in var.items():
            _beda(j['varian'][n]['val'], v['val'], f'{n} val', d); _beda(j['varian'][n]['test'], v['test'], f'{n} test', d)
        return d, pilih == j['parameter']['deskriptor']
    if metode in ('densenet121', 'biomedclip'):
        f = mr.fitur(sub, scen, 'densenet121-gap' if metode == 'densenet121' else 'biomedclip-img')
        _beda(j['val'], uji(f, 'val'), 'val', d); _beda(j['test'], uji(f, 'test'), 'test', d)
        return d, True
    if metode == 'model1_dinov2':
        var = {}
        for tok in ('cls', 'patchmean'):
            f = mr.fitur(sub, scen, f'dinov2s-{tok}')
            var[tok] = {'val': uji(f, 'val'), 'test': uji(f, 'test')}
            _beda(j['varian'][f'token {tok}']['val'], var[tok]['val'], f'{tok} val', d)
            _beda(j['varian'][f'token {tok}']['test'], var[tok]['test'], f'{tok} test', d)
        pilih = max(var, key=lambda t: (var[t]['val']['ACC@1'], var[t]['val']['mAP']))
        return d, pilih == j['parameter']['token']
    tok = mr.token_dinov2(sub, scen)
    dn, b = mr.fitur(sub, scen, f'dinov2s-{tok}'), mr.fitur(sub, scen, 'biomedclip-img')
    f2 = {s: mr.fuse(dn[s], b[s]) for s in mr.SPLIT}
    if metode == 'model2_fusi':
        _beda(j['val'], uji(f2, 'val'), 'val', d); _beda(j['test'], uji(f2, 'test'), 'test', d)
        return d, True
    sama = True
    for f, kunci, kp in ((f2, 'grid validasi Model 3', j['parameter']),
                         (dn, 'grid validasi DINOv2 + re-ranking', j['parameter ablasi DINOv2 + DBA, aQE'])):
        g = {}
        for k, a in GRID_KA:
            Qv, Gd = mr.rerank(f['val'], f['train'], k, a)
            s = mr.uji(Qv, Gd, y['val'], y['train'], nc)[1]
            g[(k, a)] = (s['ACC@1'], s['mAP'])
            _beda(j[kunci][f'k={k},a={a}'], s, f'{kunci} k={k},a={a}', d)
        sama &= max(g, key=g.get) == (kp['k'], kp['alpha'])
    k3, a3 = j['parameter']['k'], j['parameter']['alpha']
    k1, a1 = j['parameter ablasi DINOv2 + DBA, aQE']['k'], j['parameter ablasi DINOv2 + DBA, aQE']['alpha']
    runs = {'Model 3 (fusi + DBA, aQE)': mr.rerank(f2['test'], f2['train'], k3, a3),
            'Ablasi: fusi + aQE saja': mr.rerank(f2['test'], f2['train'], k3, a3, use_dba=False),
            'Ablasi: fusi + DBA saja': mr.rerank(f2['test'], f2['train'], k3, a3, use_qe=False),
            'Ablasi: DINOv2 + DBA, aQE': mr.rerank(dn['test'], dn['train'], k1, a1)}
    for n, (Q, G) in runs.items():
        _beda(j['varian'][n]['test'], mr.uji(Q, G, y['test'], y['train'], nc)[1], f'{n} test', d)
    return d, sama
