# Retrieval metrics on MedMNIST+ features: queries = test split, gallery = train split.
import sys, os, glob
import numpy as np

feat_dir = sys.argv[1]


def l2n(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def metrics(Q, G, yq, yg, k=5, chunk=512):
    acc1 = mv5 = map5 = mapfull = 0.0
    ncls = int(max(yq.max(), yg.max())) + 1
    for i in range(0, len(Q), chunk):
        S = Q[i:i + chunk] @ G.T
        order = np.argsort(-S, axis=1)
        rel = yg[order] == yq[i:i + chunk, None]
        acc1 += rel[:, 0].sum()
        top = yg[order[:, :k]]
        votes = np.stack([(top == c).sum(1) for c in range(ncls)], 1)
        mv5 += (votes.argmax(1) == yq[i:i + chunk]).sum()
        r = rel[:, :k]; prec = np.cumsum(r, 1) / np.arange(1, k + 1)
        map5 += ((prec * r).sum(1) / np.maximum(r.sum(1), 1)).sum()
        cum = np.cumsum(rel, 1); precf = cum / np.arange(1, rel.shape[1] + 1)
        mapfull += ((precf * rel).sum(1) / np.maximum(rel.sum(1), 1)).sum()
    n = len(Q)
    return 100 * acc1 / n, 100 * mv5 / n, 100 * map5 / n, 100 * mapfull / n


def alpha_qe(Q, G, k, alpha):
    S = Q @ G.T
    idx = np.argsort(-S, axis=1)[:, :k]
    w = np.clip(np.take_along_axis(S, idx, axis=1), 0, None) ** alpha
    return l2n(Q + (w[:, :, None] * G[idx]).sum(1))


def dba(G, k, alpha, chunk=2048):
    out = np.empty_like(G)
    for i in range(0, len(G), chunk):
        S = G[i:i + chunk] @ G.T
        idx = np.argsort(-S, axis=1)[:, :k + 1]
        w = np.clip(np.take_along_axis(S, idx, axis=1), 0, None) ** alpha
        out[i:i + chunk] = (w[:, :, None] * G[idx]).sum(1)
    return l2n(out)


for sub in sorted({os.path.basename(p).split('_')[0] for p in glob.glob(f'{feat_dir}/*_train.npy') if '_y' not in p}):
    yq = np.load(f'{feat_dir}/{sub}_test_y.npy'); yg = np.load(f'{feat_dir}/{sub}_train_y.npy')
    print(f'\n== {sub}: {len(yq)} queries, {len(yg)} gallery')
    print(f'  {"feature":32s} ACC@1  mMV@5  mAP@5  mAP(full)')
    for p in sorted(glob.glob(f'{feat_dir}/{sub}_*_train.npy')):
        name = os.path.basename(p)[len(sub) + 1:-len('_train.npy')]
        if name == 'train_y':
            continue
        G = l2n(np.load(p)); Q = l2n(np.load(p.replace('_train.npy', '_test.npy')))
        rows = [('', Q, G)]
        if name == 'dinov2s-patchmean' and os.path.exists(f'{feat_dir}/{sub}_biomedclip-img_train.npy'):
            Gb = l2n(np.load(f'{feat_dir}/{sub}_biomedclip-img_train.npy')); Qb = l2n(np.load(f'{feat_dir}/{sub}_biomedclip-img_test.npy'))
            rows.append(('+concat biomedclip', l2n(np.hstack([Q, Qb])), l2n(np.hstack([G, Gb]))))
        rows.append(('+aQE k=2', alpha_qe(Q, G, 2, 3), G))
        Gd = dba(G, 2, 3)
        rows.append(('+DBA+aQE k=2', alpha_qe(Q, Gd, 2, 3), Gd))
        if len(G) > 5000:
            for k in (5, 10):
                Gk = dba(G, k, 3)
                rows.append((f'+DBA+aQE k={k}', alpha_qe(Q, Gk, k, 3), Gk))
        for tag, q, g in rows:
            a1, mv, m5, mf = metrics(q, g, yq, yg)
            print(f'  {(name + " " + tag):32s} {a1:5.1f}  {mv:5.1f}  {m5:5.1f}  {mf:5.1f}', flush=True)
