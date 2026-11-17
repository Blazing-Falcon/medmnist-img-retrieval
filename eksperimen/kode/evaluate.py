# Retrieval evaluation for MedMNIST+ frozen features.
# Gallery = train. Parameters (DINOv2 token, k, alpha) are chosen with val queries; test queries are used once.
# usage: python evaluate.py FEAT_DIR SUBSET SCENARIO OUT_DIR
import sys, os, json
import numpy as np
from scipy.stats import binomtest
import torch

dev = 'cuda' if torch.cuda.is_available() else 'cpu'

feat_dir, sub, scen, out_dir = sys.argv[1:5]
os.makedirs(out_dir, exist_ok=True)
rng = np.random.default_rng(0)


def l2n(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def load(name, split):
    return l2n(np.load(f'{feat_dir}/{sub}_{scen}_{name}_{split}.npy'))


y = {s: np.load(f'{feat_dir}/{sub}_{s}_y.npy') for s in ('train', 'val', 'test')}
ncls = int(y['train'].max()) + 1


def per_query(Q, G, yq, yg, chunk=256):
    """Per-query scores over the full ranking, computed in chunks so that large galleries fit in memory."""
    Gt = torch.from_numpy(G).to(dev); ygt = torch.from_numpy(yg).long().to(dev)
    ranks = torch.arange(1, len(G) + 1, device=dev, dtype=torch.float32)
    out = {}
    for i in range(0, len(Q), chunk):
        q = torch.from_numpy(Q[i:i + chunk]).to(dev); yc = torch.from_numpy(yq[i:i + chunk]).long().to(dev)
        lab = ygt[torch.argsort(q @ Gt.T, dim=1, descending=True)]
        rel = (lab == yc[:, None]).float()
        r = {}
        for k in (1, 3, 5):
            r[f'ACC@{k}'] = rel[:, :k].amax(1)
        # majority vote over top-5; on a tie the query counts as correct if its label is among the tied labels
        votes = torch.nn.functional.one_hot(lab[:, :5], ncls).sum(1)
        r['mMV@5'] = (votes.gather(1, yc[:, None])[:, 0] == votes.amax(1)).float()
        r5 = rel[:, :5]; p5 = r5.cumsum(1) / ranks[:5]
        r['mAP@5'] = (p5 * r5).sum(1) / r5.sum(1).clamp(min=1)
        for k in (1, 5, 10):
            r[f'P@{k}'] = rel[:, :k].mean(1)
        r['mAP'] = (rel.cumsum(1) / ranks * rel).sum(1) / rel.sum(1).clamp(min=1)
        for k, v in r.items():
            out.setdefault(k, []).append(v.cpu().numpy())
    return {k: np.concatenate(v).astype(float) for k, v in out.items()}


def summarize(pq, yq):
    s = {k: 100 * v.mean() for k, v in pq.items()}
    pc = [100 * pq['ACC@1'][yq == c].mean() for c in range(ncls)]
    s['ACC@1 per kelas'] = pc; s['ACC@1 makro'] = float(np.mean(pc))
    return s


def evaluate(Q, G, yq, yg):
    pq = per_query(Q, G, yq, yg)
    return pq, summarize(pq, yq)


def _knn(A, G, k, chunk=1024):
    """Top-k gallery indices and similarities for each row of A."""
    Gt = torch.from_numpy(G).to(dev); I, W = [], []
    for i in range(0, len(A), chunk):
        w, idx = torch.topk(torch.from_numpy(A[i:i + chunk]).to(dev) @ Gt.T, k, dim=1)
        I.append(idx.cpu().numpy()); W.append(w.cpu().numpy())
    return np.vstack(I), np.vstack(W)


def _wsum(G, idx, S, alpha, chunk=4096):
    """Sum of neighbour vectors weighted by similarity**alpha, in chunks to bound memory."""
    w = np.clip(S, 0, None) ** alpha
    out = np.empty((len(idx), G.shape[1]), np.float32)
    for i in range(0, len(idx), chunk):
        out[i:i + chunk] = np.einsum('nk,nkd->nd', w[i:i + chunk], G[idx[i:i + chunk]])
    return out


def alpha_qe(Q, G, k, alpha):
    idx, S = _knn(Q, G, k)
    return l2n(Q + _wsum(G, idx, S, alpha))


def dba(G, k, alpha):
    # each gallery vector becomes the weighted mean of itself and its k nearest gallery neighbours
    idx, S = _knn(G, G, k + 1)
    return l2n(_wsum(G, idx, S, alpha))


def rerank(Q, G, k, alpha, use_dba=True, use_qe=True):
    Gd = dba(G, k, alpha) if use_dba else G
    Qe = alpha_qe(Q, Gd, k, alpha) if use_qe else Q
    return Qe, Gd


def fuse(a, b):
    return (np.hstack([a, b]) / np.sqrt(2)).astype(np.float32)


def feats(name):
    return {s: load(name, s) for s in ('train', 'val', 'test')}


F = {'DenseNet121': feats('densenet121-gap'), 'BiomedCLIP': feats('biomedclip-img')}
tok = {t: feats(f'dinov2s-{t}') for t in ('cls', 'patchmean')}

log = {'subset': sub, 'scenario': scen, 'n': {s: int(len(v)) for s, v in y.items()}, 'val': {}, 'test': {}}

# 1) DINOv2 token type on val
val_tok = {t: evaluate(f['val'], f['train'], y['val'], y['train'])[1] for t, f in tok.items()}
best_tok = max(val_tok, key=lambda t: (val_tok[t]['ACC@1'], val_tok[t]['mAP']))
log['val']['dinov2 token'] = {t: {m: val_tok[t][m] for m in ('ACC@1', 'mAP')} for t in val_tok}
log['dinov2 token terpilih'] = best_tok
F['Model 1 (DINOv2)'] = tok[best_tok]
F['Model 2 (fusi)'] = {s: fuse(tok[best_tok][s], F['BiomedCLIP'][s]) for s in ('train', 'val', 'test')}

# 2) k and alpha for re-ranking on val (ACC@1, then full mAP as tie-break)
def grid(f):
    res = {}
    for k in (2, 5, 10, 20):
        for a in (1, 3, 5):
            Qv, Gd = rerank(f['val'], f['train'], k, a)
            s = evaluate(Qv, Gd, y['val'], y['train'])[1]
            res[(k, a)] = (s['ACC@1'], s['mAP'])
            print(f'  val k={k:2d} a={a} ACC@1={s["ACC@1"]:.2f} mAP={s["mAP"]:.2f}', flush=True)
    return max(res, key=res.get), {f'k={k},a={a}': v for (k, a), v in res.items()}

print('grid Model 3 (fusi)')
(k3, a3), g3 = grid(F['Model 2 (fusi)'])
print('grid DINOv2 + re-ranking (ablasi)')
(k1, a1), g1 = grid(F['Model 1 (DINOv2)'])
log['val']['grid Model 3'] = g3; log['val']['grid Model 1 + re-ranking'] = g1
log['parameter terpilih'] = {'Model 3': {'k': k3, 'alpha': a3}, 'Model 1 + DBA+aQE': {'k': k1, 'alpha': a1}}

# 3) test, once per configuration
runs = {}
for name, f in F.items():
    runs[name] = (f['test'], f['train'])
f2 = F['Model 2 (fusi)']; f1 = F['Model 1 (DINOv2)']
runs['Model 3 (fusi + DBA, aQE)'] = rerank(f2['test'], f2['train'], k3, a3)
# ablations with the Model 3 parameters
runs['Ablasi: fusi + aQE saja'] = rerank(f2['test'], f2['train'], k3, a3, use_dba=False)
runs['Ablasi: fusi + DBA saja'] = rerank(f2['test'], f2['train'], k3, a3, use_qe=False)
runs['Ablasi: DINOv2 + DBA, aQE'] = rerank(f1['test'], f1['train'], k1, a1)
other = 'patchmean' if best_tok == 'cls' else 'cls'
runs[f'Ablasi: DINOv2 token {other}'] = (tok[other]['test'], tok[other]['train'])

pqs = {}
for name, (Q, G) in runs.items():
    pq, s = evaluate(Q, G, y['test'], y['train'])
    pqs[name] = pq
    # 95% bootstrap CI over queries
    idx = rng.integers(0, len(Q), (1000, len(Q)))
    for m in ('ACC@1', 'mAP'):
        b = 100 * pq[m][idx].mean(1)
        s[f'{m} CI95'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    log['test'][name] = s
    print(f'{name:34s} ' + ' '.join(f'{m}={s[m]:.2f}' for m in ('ACC@1', 'ACC@5', 'mMV@5', 'mAP@5', 'P@10', 'mAP')), flush=True)

# 4) McNemar (exact) on ACC@1: Model 3 vs each comparison
log['mcnemar ACC@1'] = {}
a = pqs['Model 3 (fusi + DBA, aQE)']['ACC@1'].astype(bool)
for name in ('DenseNet121', 'BiomedCLIP', 'Model 1 (DINOv2)', 'Model 2 (fusi)'):
    b = pqs[name]['ACC@1'].astype(bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    log['mcnemar ACC@1'][name] = {'Model 3 benar, pembanding salah': n10, 'Model 3 salah, pembanding benar': n01, 'p': float(p)}

json.dump(log, open(f'{out_dir}/{sub}_{scen}.json', 'w'), indent=1, ensure_ascii=False)
np.savez(f'{out_dir}/{sub}_{scen}_perquery_acc1.npz', **{k: v['ACC@1'] for k, v in pqs.items()})
print('saved', f'{out_dir}/{sub}_{scen}.json')
