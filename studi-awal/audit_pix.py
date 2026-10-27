# Pixel-level nearest neighbour between each query and the gallery; label agreement of near-duplicates.
import sys
import numpy as np

data_dir, feat_dir = sys.argv[1:3]


def l2n(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def prep(X, size=64):
    # downsample to 64x64 grayscale, zero-mean, unit-norm vectors so dot product = pixel correlation
    X = X.astype(np.float32)
    if X.ndim == 4:
        X = X.mean(3)
    n, h, w = X.shape
    f = h // size
    X = X[:, :f * size, :f * size].reshape(n, size, f, size, f).mean((2, 4)).reshape(n, -1)
    X -= X.mean(1, keepdims=True)
    return l2n(X)


for sub in ('bloodmnist', 'retinamnist', 'breastmnist'):
    d = np.load(f'{data_dir}/{sub}_224.npz')
    G, Q = prep(d['train_images']), prep(d['test_images'])
    yg, yq = d['train_labels'].ravel(), d['test_labels'].ravel()
    best = np.empty(len(Q)); arg = np.empty(len(Q), int)
    for i in range(0, len(Q), 1024):
        S = Q[i:i + 1024] @ G.T
        arg[i:i + 1024] = S.argmax(1); best[i:i + 1024] = S.max(1)
    agree = yq == yg[arg]
    print(f'== {sub}: {len(Q)} queries; label agreement of pixel nearest neighbour overall {agree.mean() * 100:.1f}%')
    for t in (0.99, 0.97, 0.95):
        m = best >= t
        print(f'  pixel corr >= {t}: {m.sum()} queries ({m.mean() * 100:.1f}%), label agreement {agree[m].mean() * 100 if m.any() else float("nan"):.1f}%')
    # effect on DINOv2-S CLS ACC@1 when near-duplicate queries (corr >= 0.97) are dropped
    Fg = l2n(np.load(f'{feat_dir}/{sub}_dinov2s-cls_train.npy')); Fq = l2n(np.load(f'{feat_dir}/{sub}_dinov2s-cls_test.npy'))
    top1 = np.concatenate([(Fq[i:i + 1024] @ Fg.T).argmax(1) for i in range(0, len(Fq), 1024)])
    ok = yg[top1] == yq
    keep = best < 0.97
    print(f'  DINOv2-S CLS ACC@1 all queries {ok.mean() * 100:.1f}, without near-duplicate queries {ok[keep].mean() * 100:.1f} (n={keep.sum()})')
