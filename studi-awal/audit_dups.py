# Exact and near-duplicate audit between gallery (train) and queries (test) of MedMNIST+ subsets.
import sys, hashlib
import numpy as np

data_dir, feat_dir = sys.argv[1:3]


def l2n(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


for sub in ('bloodmnist', 'retinamnist', 'breastmnist'):
    d = np.load(f'{data_dir}/{sub}_224.npz')
    tr, te = d['train_images'], d['test_images']
    va = d['val_images']
    h = lambda X: [hashlib.md5(x.tobytes()).hexdigest() for x in X]
    htr, hte, hva = h(tr), h(te), h(va)
    s_tr = set(htr)
    exact_cross = sum(x in s_tr for x in hte)
    exact_within = len(htr) - len(s_tr) + len(hte) - len(set(hte))
    G = l2n(np.load(f'{feat_dir}/{sub}_dinov2s-cls_train.npy'))
    Q = l2n(np.load(f'{feat_dir}/{sub}_dinov2s-cls_test.npy'))
    best = np.empty(len(Q)); arg = np.empty(len(Q), int)
    for i in range(0, len(Q), 1024):
        S = Q[i:i + 1024] @ G.T
        arg[i:i + 1024] = S.argmax(1); best[i:i + 1024] = S.max(1)
    # pixel correlation for the most similar gallery image of each query
    def corr(a, b):
        a = a.astype(np.float32).ravel(); b = b.astype(np.float32).ravel()
        a -= a.mean(); b -= b.mean()
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
    order = np.argsort(-best)
    pc = np.array([corr(te[q], tr[arg[q]]) for q in order[:300]])
    print(f'== {sub}: train {len(tr)}, val {len(va)}, test {len(te)}')
    print(f'  exact duplicates test-in-train: {exact_cross}; exact duplicates within splits: {exact_within}; val-in-train: {sum(x in s_tr for x in hva)}')
    for t in (0.99, 0.98, 0.95, 0.90):
        print(f'  queries whose nearest gallery image has DINOv2 cosine >= {t}: {(best >= t).sum()}')
    print(f'  among 300 most similar pairs: pixel corr >= 0.95: {(pc >= 0.95).sum()}, >= 0.90: {(pc >= 0.90).sum()}; max pixel corr {pc.max():.3f}')
    print(f'  quantiles of nearest cosine (50/90/99%): {np.quantile(best, [0.5, 0.9, 0.99]).round(3).tolist()}')
