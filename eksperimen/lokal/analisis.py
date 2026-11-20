# Helpers for 08_analisis.ipynb: follow-up analyses on the cached features of the full local run.
# Feature loading, re-ranking and metrics come from medret; this module only adds search, counting and figures.
import os, json, time
import numpy as np, torch, torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import medret as mr

OUT = os.path.join(mr.HASIL, 'analisis')
GAMBAR = os.path.join(OUT, 'gambar')
os.makedirs(GAMBAR, exist_ok=True)

KELAS = {
    'bloodmnist': ['basofil', 'eosinofil', 'eritroblas', 'granulosit imatur', 'limfosit', 'monosit', 'neutrofil', 'trombosit'],
    'pathmnist': ['adiposa', 'latar', 'debris', 'limfosit', 'mukus', 'otot polos', 'mukosa normal', 'stroma kanker',
                  'epitel adenokarsinoma'],
}
KONFIG = ('model3_s2', 'model2_s2', 'biomedclip_s2', 'klasik_s1')


def simpan_json(obj, nama):
    with open(os.path.join(OUT, nama), 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def konfigurasi(sub):
    """The four studied configurations as {name: (Q_test, G_train, Q_val, json)} with parameters read from the saved JSON."""
    tok = mr.token_dinov2(sub, 's2')
    d, b = mr.fitur(sub, 's2', f'dinov2s-{tok}'), mr.fitur(sub, 's2', 'biomedclip-img')
    f2 = {s: mr.fuse(d[s], b[s]) for s in mr.SPLIT}
    j3 = mr.baca('model3_fusi_rerank', sub, 's2')
    k, a = j3['parameter']['k'], j3['parameter']['alpha']
    Qt, Gd = mr.rerank(f2['test'], f2['train'], k, a)
    Qv = mr.alpha_qe(f2['val'], Gd, k, a)
    jk = mr.baca('klasik', sub, 's1')
    fk = mr.fitur_klasik_siap(sub, 's1')[jk['parameter']['deskriptor']]
    return {
        'model3_s2': (Qt, Gd, Qv, j3),
        'model2_s2': (f2['test'], f2['train'], f2['val'], mr.baca('model2_fusi', sub, 's2')),
        'biomedclip_s2': (b['test'], b['train'], b['val'], mr.baca('biomedclip', sub, 's2')),
        'klasik_s1': (fk['test'], fk['train'], fk['val'], jk),
    }, f2


def topk(Q, G, k=10, chunk=1024):
    """Top-k gallery indices (int32) and float32 similarities per query, chunked matmul on the GPU."""
    Gt = torch.from_numpy(G).to(mr.dev)
    I, S = [], []
    for i in range(0, len(Q), chunk):
        s, idx = torch.topk(torch.from_numpy(Q[i:i + chunk]).to(mr.dev) @ Gt.T, k, dim=1)
        I.append(idx.int().cpu().numpy()); S.append(s.cpu().numpy())
    del Gt
    return np.vstack(I), np.vstack(S)


def konfusi(y_true, y_pred, ncls):
    """Counts, rows = true class, columns = top-1 class."""
    m = np.zeros((ncls, ncls), np.int64)
    np.add.at(m, (y_true, y_pred), 1)
    return m


def simpan_konfusi_csv(m, sub, nama):
    import pandas as pd
    pd.DataFrame(m, index=KELAS[sub], columns=KELAS[sub]).to_csv(os.path.join(OUT, f'konfusi_{nama}_{sub}.csv'), encoding='utf-8')


def terbesar_luar_diagonal(m, sub, n=5):
    off = m.copy(); np.fill_diagonal(off, 0)
    flat = np.argsort(off, axis=None)[::-1][:n]
    rows = []
    for f in flat:
        i, j = np.unravel_index(f, m.shape)
        rows.append({'kelas benar': KELAS[sub][i], 'top-1': KELAS[sub][j], 'jumlah': int(m[i, j]),
                     'persen dari kelas benar': float(100 * m[i, j] / m[i].sum())})
    return rows


def gambar_konfusi(mats, sub, judul):
    fig, axes = plt.subplots(1, len(mats), figsize=(7.2 * len(mats), 6.4))
    for ax, (nama, m) in zip(np.atleast_1d(axes), mats.items()):
        r = m / np.maximum(m.sum(1, keepdims=True), 1)
        ax.imshow(r, cmap='Blues', vmin=0, vmax=1)
        for i in range(len(m)):
            for j in range(len(m)):
                ax.text(j, i, f'{100 * r[i, j]:.1f}'.replace('.', ','), ha='center', va='center', fontsize=7,
                        color='white' if r[i, j] > 0.5 else 'black')
        ax.set_xticks(range(len(m)), KELAS[sub], rotation=45, ha='right', fontsize=8)
        ax.set_yticks(range(len(m)), KELAS[sub], fontsize=8)
        ax.set_xlabel('kelas top-1'); ax.set_ylabel('kelas benar'); ax.set_title(f'{judul[nama]} (% per baris)')
    fig.tight_layout()
    fig.savefig(os.path.join(GAMBAR, f'konfusi_{sub}.png'), dpi=150); plt.close(fig)


def gambar_sensitivitas(val, test, pilih, sub):
    """ACC@1 and full mAP against k, one line per alpha; val dashed, test solid, the chosen (k, alpha) marked."""
    ks, als = (2, 5, 10, 20), (1, 3, 5)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, m in zip(axes, ('ACC@1', 'mAP')):
        for c, a in zip(('C0', 'C1', 'C2'), als):
            ax.plot(ks, [val[f'k={k},a={a}'][m] for k in ks], '--o', color=c, ms=3, label=f'α={a} val')
            ax.plot(ks, [test[f'k={k},a={a}'][m] for k in ks], '-o', color=c, ms=3, label=f'α={a} test')
        kp, ap = pilih
        for src, mk in ((val, 'D'), (test, '*')):
            ax.plot([kp], [src[f'k={kp},a={ap}'][m]], mk, color='k', ms=10, mfc='none')
        ax.set_xscale('log', base=2); ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel('k'); ax.set_ylabel(m + ' (%)'); ax.grid(alpha=0.3)
        ax.set_title(f'{sub} Model 3 S2: {m} (terpilih k={kp}, α={ap})')
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(GAMBAR, f'sensitivitas_k_{sub}.png'), dpi=150); plt.close(fig)


def pilih_contoh(benar, salah, y_test, target, rng, n=4):
    """n correct and n wrong test queries; at least 2 wrong ones from the target classes when such errors exist."""
    q_benar = rng.choice(benar, n, replace=False)
    salah_t = salah[np.isin(y_test[salah], target)]
    q1 = rng.choice(salah_t, min(2, len(salah_t)), replace=False)
    sisa = np.setdiff1d(salah, q1)
    q2 = rng.choice(sisa, n - len(q1), replace=False)
    return [int(i) for i in q_benar], [int(i) for i in np.concatenate([q1, q2])]


def gambar_contoh(sub, queries, idx, y_test, y_train, img_test, img_train, n=5):
    # cell size chosen so the dpi-200 PNG stays under 5 MB
    fig, axes = plt.subplots(len(queries), n + 1, figsize=(1.3 * (n + 1), 1.5 * len(queries)))
    for r, q in enumerate(queries):
        cells = [('kueri', img_test[q], y_test[q], None)] + \
                [(f'#{j + 1}', img_train[g], y_train[g], y_train[g] == y_test[q]) for j, g in enumerate(idx[q, :n])]
        for c, (tag, im, lab, cocok) in enumerate(cells):
            ax = axes[r, c]
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f'{tag}: {KELAS[sub][lab]}', fontsize=5)
            warna = 'black' if cocok is None else ('#1a9e3a' if cocok else '#d62728')
            for s in ax.spines.values():
                s.set_edgecolor(warna); s.set_linewidth(1 if cocok is None else 3)
    fig.tight_layout()
    fig.savefig(os.path.join(GAMBAR, f'contoh_temu_kembali_{sub}.png'), dpi=200); plt.close(fig)


def tampil(nama, lebar=1000):
    """Show a saved figure in the notebook as a downscaled copy, so the notebook does not embed the full-resolution PNG."""
    import io
    from PIL import Image as PImage
    from IPython.display import Image, display
    im = PImage.open(os.path.join(GAMBAR, nama))
    im.thumbnail((lebar, 10 * lebar))
    buf = io.BytesIO(); im.save(buf, format='PNG', optimize=True)
    display(Image(buf.getvalue()))


def tsne(X):
    from sklearn.manifold import TSNE
    t0 = time.time()
    Z = TSNE(n_components=2, init='pca', perplexity=30, random_state=0).fit_transform(X)
    return Z, time.time() - t0


def panel_tsne(ax, Z, warna_idx, nama, judul):
    cmap = plt.get_cmap('tab10')
    for c, n in enumerate(nama):
        m = warna_idx == c
        ax.scatter(Z[m, 0], Z[m, 1], s=3, color=cmap(c % 10), label=n, alpha=0.7, linewidths=0)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(judul)
    ax.legend(fontsize=7, markerscale=4, loc='best')


def waktu_kueri(Q, Gd, k, alpha, device, n=500, warmup=20, ntop=10):
    """Per-query alpha-QE plus full-gallery top-ntop search with the gallery resident on `device`, one query at a time.
    Same arithmetic as medret.alpha_qe followed by a search; returns per-query times in ms and the expanded queries."""
    G = torch.from_numpy(Gd).to(device)
    sync = torch.cuda.synchronize if device == 'cuda' else (lambda: None)

    def satu(q):
        q = torch.from_numpy(q).to(device)[None]
        s, idx = torch.topk(q @ G.T, k, dim=1)
        w = s.clamp(min=0) ** alpha
        qe = F.normalize(q + (w[..., None] * G[idx]).sum(1), dim=1)
        top = torch.topk(qe @ G.T, ntop, dim=1)[1].cpu()
        return qe, top

    with torch.inference_mode():
        for i in range(warmup):
            satu(Q[i])
        sync()
        t, out = [], []
        for i in range(n):
            t0 = time.perf_counter()
            qe, _ = satu(Q[i])
            sync()
            t.append(1000 * (time.perf_counter() - t0)); out.append(qe.cpu().numpy())
    del G
    return np.array(t), np.vstack(out)


def cek_macenko(sub='pathmnist', chunk=4096, batas_beda=80):
    """Per split: S3 images with NaN, constant images, and images whose mean |S3 - S1| exceeds batas_beda grey levels."""
    hasil, contoh = {}, []
    for split in mr.SPLIT:
        A, B = mr.citra(sub, split, 's1'), mr.citra(sub, split, 's3')
        n_nan = n_konst = n_beda = 0
        for i in range(0, len(A), chunk):
            a = np.asarray(A[i:i + chunk], np.float32); b = np.asarray(B[i:i + chunk], np.float32)
            nan = np.isnan(b).reshape(len(b), -1).any(1)
            konst = b.reshape(len(b), -1).max(1) == b.reshape(len(b), -1).min(1)
            beda = np.abs(b - a).reshape(len(b), -1).mean(1) > batas_beda
            n_nan += int(nan.sum()); n_konst += int(konst.sum()); n_beda += int(beda.sum())
            for j in np.flatnonzero(nan | konst | beda):
                if len(contoh) < 8:
                    contoh.append({'split': split, 'indeks': int(i + j), 'nan': bool(nan[j]), 'konstan': bool(konst[j]),
                                   'beda rata-rata': float(np.abs(b[j] - a[j]).mean())})
        hasil[split] = {'citra': int(len(A)), 'nan': n_nan, 'konstan': n_konst, f'beda rata-rata > {batas_beda}': n_beda}
    return hasil, contoh


def gambar_macenko(contoh, sub='pathmnist'):
    fig, axes = plt.subplots(2, len(contoh), figsize=(1.9 * len(contoh), 4.2), squeeze=False)
    for c, e in enumerate(contoh):
        for r, scen in enumerate(('s1', 's3')):
            ax = axes[r, c]
            ax.imshow(mr.citra(sub, e['split'], scen)[e['indeks']]); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{e['split']} {e['indeks']} {scen.upper()}", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(GAMBAR, 'cek_macenko.png'), dpi=150); plt.close(fig)
