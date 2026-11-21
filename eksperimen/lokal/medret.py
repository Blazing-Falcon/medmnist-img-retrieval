# Shared code for the local MedMNIST+ retrieval notebooks (one notebook per method).
# Gallery = train, tuning queries = val, final queries = test (used once per configuration).
# Settings come from environment variables so the same notebooks serve the smoke test, the timing run and the full run:
#   MEDRET_SUBSETS   bloodmnist,pathmnist   subsets to process
#   MEDRET_SKENARIO  s1,s2,s3               scenarios to process (s3m: S3 with guarded Macenko, PathMNIST only)
#   MEDRET_BATAS     0                      >0: only the first N images per split (smoke test, separate output folders)
#   MEDRET_BS        64                     GPU batch size (halved automatically on out-of-memory)
#   MEDRET_KERJA     <this folder>/kerja    data, features and logs (never committed)
#   MEDRET_IZINKAN_CPU 0                    1: allow running without CUDA (very slow, smoke test only)
import os, sys, json, time, glob, shutil, zipfile, platform
import numpy as np, torch, torch.nn.functional as F
from scipy.stats import binomtest

LOKAL = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LOKAL)
import praproses, klasik
from klasik import fitur_klasik

BATAS = int(os.environ.get('MEDRET_BATAS', '0'))
_SUF = f'_uji{BATAS}' if BATAS else ''
KERJA = os.environ.get('MEDRET_KERJA', os.path.join(LOKAL, 'kerja'))
DATA = os.path.join(KERJA, 'data')
FITUR = os.path.join(KERJA, 'fitur' + _SUF)
HASIL = os.path.join(LOKAL, 'hasil' + _SUF)
PERQUERY = os.path.join(HASIL, 'perquery')
for _p in (DATA, FITUR, HASIL, PERQUERY):
    os.makedirs(_p, exist_ok=True)

UKURAN = {'bloodmnist': 224, 'pathmnist': 128}
NCLS = {'bloodmnist': 8, 'pathmnist': 9}
SPLIT = ('train', 'val', 'test')
SUBSETS = [s for s in os.environ.get('MEDRET_SUBSETS', 'bloodmnist,pathmnist').split(',') if s]
SKENARIO = [s for s in os.environ.get('MEDRET_SKENARIO', 's1,s2,s3').split(',') if s]
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
_state = {'bs': int(os.environ.get('MEDRET_BS', '64'))}
if dev == 'cuda':
    torch.backends.cudnn.benchmark = True
elif os.environ.get('MEDRET_IZINKAN_CPU') != '1':
    raise RuntimeError('CUDA tidak terdeteksi. Pasang PyTorch versi CUDA, atau set MEDRET_IZINKAN_CPU=1 untuk uji kecil.')
_LOG = os.path.join(KERJA, 'progres.log')


def log(*a):
    """Print and append to kerja/progres.log, so a long run can be followed from outside the notebook."""
    msg = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
    print(msg, flush=True)
    with open(_LOG, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def lingkungan():
    i = {'python': platform.python_version(), 'os': platform.platform(), 'torch': torch.__version__,
         'cuda': torch.version.cuda, 'perangkat': torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU',
         'batas_citra': BATAS}
    if dev == 'cuda':
        i['vram_gb'] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    return i


# ---------------------------------------------------------------- data

def _npz_ke_npy(npz, prefix):
    """Stream each array of a (compressed) .npz into its own .npy so it can be memory-mapped instead of held in RAM."""
    with zipfile.ZipFile(npz) as z:
        for name in z.namelist():
            out_path = f'{prefix}_{name[:-4]}.npy'
            if os.path.exists(out_path):
                continue
            with z.open(name) as f:
                ver = np.lib.format.read_magic(f)
                shape, fortran, dtype = (np.lib.format.read_array_header_1_0(f) if ver == (1, 0)
                                         else np.lib.format.read_array_header_2_0(f))
                assert not fortran
                tmp = out_path + '.tmp'
                out = np.lib.format.open_memmap(tmp, mode='w+', dtype=dtype, shape=shape)
                flat, n, step = out.reshape(-1), int(np.prod(shape)), 1 << 26
                for i in range(0, n, step):
                    m = min(step, n - i)
                    flat[i:i + m] = np.frombuffer(f.read(m * dtype.itemsize), dtype)
                out.flush(); del out, flat
            os.replace(tmp, out_path)


def siapkan_data(subset):
    """Download the official MedMNIST+ file once and convert it to per-split .npy files."""
    size = UKURAN[subset]
    prefix = os.path.join(DATA, f'{subset}_{size}')
    if os.path.exists(prefix + '_siap'):
        return
    import medmnist
    from medmnist import INFO
    npz = prefix + '.npz'
    if not os.path.exists(npz):
        log(f'unduh {subset} {size} px')
        getattr(medmnist, INFO[subset]['python_class'])(split='train', download=True, size=size, root=DATA)
    log(f'konversi {npz} ke .npy')
    _npz_ke_npy(npz, prefix)
    open(prefix + '_siap', 'w').close()


def label(subset, split):
    y = np.load(os.path.join(DATA, f'{subset}_{UKURAN[subset]}_{split}_labels.npy')).ravel().astype(np.int64)
    return y[:BATAS] if BATAS else y


def citra(subset, split, scen='s1'):
    """Memory-mapped uint8 images (N, H, W, 3). S3 and S3m use the color-preprocessed copies made by siapkan_s3."""
    suf = f'_{scen}' if scen in ('s3', 's3m') else ''
    X = np.load(os.path.join(DATA, f'{subset}_{UKURAN[subset]}_{split}_images{suf}.npy'), mmap_mode='r')
    return X[:BATAS] if BATAS else X


def referensi_macenko():
    # fixed reference: first training patch of class 6 (normal colon mucosa), shared by gallery and queries
    y = np.load(os.path.join(DATA, f'pathmnist_128_train_labels.npy')).ravel()
    X = np.load(os.path.join(DATA, 'pathmnist_128_train_images.npy'), mmap_mode='r')
    return praproses.macenko_fit(np.array(X[int(np.flatnonzero(y == 6)[0])]))


def siapkan_s3(subset, chunk=2048, scen='s3'):
    """Color-preprocess every image once (CLAHE for Blood, Macenko for Path) and store it, resumable per chunk.
    scen='s3m' stores the guarded-Macenko copy of PathMNIST next to the original S3 copy."""
    from joblib import Parallel, delayed
    if scen == 's3m' and subset != 'pathmnist':
        raise ValueError('s3m hanya untuk pathmnist')
    ref = referensi_macenko() if subset == 'pathmnist' else None
    for split in SPLIT:
        base = os.path.join(DATA, f'{subset}_{UKURAN[subset]}_{split}_images')
        out_path, prog = base + f'_{scen}.npy', base + f'_{scen}.progres'
        if os.path.exists(out_path) and not os.path.exists(prog):
            continue
        if os.path.exists(prog) and BATAS and int(open(prog).read() or 0) >= BATAS:
            continue
        X = np.load(base + '.npy', mmap_mode='r')
        if not os.path.exists(out_path):
            np.lib.format.open_memmap(out_path, mode='w+', dtype=np.uint8, shape=X.shape).flush()
            open(prog, 'w').write('0')
        out = np.load(out_path, mmap_mode='r+')
        start, t0 = int(open(prog).read() or 0), time.time()
        end = min(BATAS, len(X)) if BATAS else len(X)
        with Parallel(n_jobs=-1) as par:
            for i in range(start, end, chunk):
                j = min(i + chunk, end)
                parts = np.array_split(np.arange(i, j), os.cpu_count() or 4)
                res = par(delayed(praproses.color_batch)(subset, np.array(X[p[0]:p[-1] + 1]), ref, scen == 's3m')
                          for p in parts if len(p))
                out[i:j] = np.concatenate(res)
                out.flush(); open(prog, 'w').write(str(j))
                log(f'  {scen} {subset} {split} {j}/{len(X)} {time.time() - t0:.0f}s')
        del out
        if end == len(X):
            os.remove(prog)


# ---------------------------------------------------------------- deep features

def buat_model(nama):
    """Frozen backbone, its input normalisation, and a forward function returning named embeddings."""
    if nama == 'densenet121':
        import torchvision
        m = torchvision.models.densenet121(weights='IMAGENET1K_V1').eval()
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        def fwd1(x):
            return {'gap': F.adaptive_avg_pool2d(F.relu(m.features(x)), 1).flatten(1)}
    elif nama == 'biomedclip':
        import open_clip
        m, _, pre = open_clip.create_model_and_transforms('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
        m = m.eval()
        mean, std = list(pre.transforms[-1].mean), list(pre.transforms[-1].std)
        def fwd1(x):
            return {'img': m.encode_image(x).float()}
    elif nama == 'dinov2s':
        import timm
        m = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, img_size=224, num_classes=0).eval()
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        def fwd1(x):
            t = m.forward_features(x).float()
            return {'cls': t[:, 0], 'patchmean': t[:, m.num_prefix_tokens:].mean(1)}
    else:
        raise ValueError(nama)
    m.to(dev)
    return fwd1, torch.tensor(mean, device=dev).view(1, 3, 1, 1), torch.tensor(std, device=dev).view(1, 3, 1, 1)


def tta(fwd1):
    """Mean of L2-normalised embeddings over the 8 dihedral views (4 rotations x optional flip)."""
    def fwd(x):
        acc = None
        for flip in (False, True):
            xf = torch.flip(x, dims=(3,)) if flip else x
            for r in range(4):
                o = {k: F.normalize(v, dim=1) for k, v in fwd1(torch.rot90(xf, r, dims=(2, 3))).items()}
                acc = o if acc is None else {k: acc[k] + o[k] for k in acc}
        return {k: v / 8 for k, v in acc.items()}
    return fwd


def _to_tensor(x):
    t = torch.from_numpy(x).to(dev).float() / 255.0
    t = t.permute(0, 3, 1, 2)
    if t.shape[-1] != 224:
        t = F.interpolate(t, size=224, mode='bicubic', align_corners=False).clamp(0, 1)
    return t


def _jalankan(X, fwd, mean_t, std_t):
    outs, i = {}, 0
    while i < len(X):
        b = np.array(X[i:i + _state['bs']])
        try:
            with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
                o = fwd((_to_tensor(b) - mean_t) / std_t)
        except torch.cuda.OutOfMemoryError:
            if _state['bs'] == 1:
                raise
            torch.cuda.empty_cache(); _state['bs'] //= 2
            log(f'  GPU kehabisan memori, batch diturunkan ke {_state["bs"]}')
            continue
        for k, v in o.items():
            outs.setdefault(k, []).append(v.float().cpu().numpy())
        i += len(b)
    return {k: np.concatenate(v) for k, v in outs.items()}


def _catat_waktu(tag, split, detik, n):
    path = os.path.join(HASIL, 'waktu_ekstraksi.json')
    w = json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {}
    w.setdefault(tag, {})[split] = {'detik': round(detik, 1), 'citra': int(n), 'citra_per_detik': round(n / max(detik, 1e-9), 1),
                                    'perangkat': lingkungan()['perangkat']}
    json.dump(w, open(path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)


def _ekstrak(tag, subset, scen, hitung, shard):
    """Generic resumable extraction: `hitung(X)` maps an image chunk to {name: features}; chunks are saved as they finish."""
    for split in SPLIT:
        done = os.path.join(FITUR, f'{tag}-done_{split}')
        if os.path.exists(done):
            log(f'{tag} {split}: sudah ada, dilewati'); continue
        X = citra(subset, split, scen)
        tmp = os.path.join(FITUR, '_bagian', f'{tag}_{split}')
        os.makedirs(tmp, exist_ok=True)
        t0, n_baru = time.time(), 0
        for j, i in enumerate(range(0, len(X), shard)):
            part = os.path.join(tmp, f'{j:05d}.npz')
            if os.path.exists(part):
                continue
            o = hitung(X[i:i + shard])
            np.savez(part[:-4] + '_tmp.npz', **o); os.replace(part[:-4] + '_tmp.npz', part)
            n_baru += len(X[i:i + shard]); dt = time.time() - t0
            sisa = (len(X) - min(i + shard, len(X))) * dt / max(n_baru, 1)
            log(f'  {tag} {split} {min(i + shard, len(X))}/{len(X)}  {n_baru / dt:.1f} citra/s  sisa ~{sisa / 60:.0f} menit')
        parts = sorted(glob.glob(os.path.join(tmp, '[0-9]*.npz')))
        loaded = [np.load(p) for p in parts]
        for k in loaded[0].files:
            np.save(os.path.join(FITUR, f'{tag}-{k}_{split}.npy'), np.concatenate([d[k] for d in loaded]))
        np.save(os.path.join(FITUR, f'{subset}_{split}_y.npy'), label(subset, split))
        del loaded
        open(done, 'w').close(); shutil.rmtree(tmp)
        if n_baru:
            _catat_waktu(tag, split, time.time() - t0, n_baru)
        log(f'{tag} {split} selesai: {len(X)} citra, {time.time() - t0:.0f}s')


def ekstrak_deep(subset, scen, model, shard=2048):
    tag = f'{subset}_{scen}_{model}'
    if all(os.path.exists(os.path.join(FITUR, f'{tag}-done_{s}')) for s in SPLIT):
        log(f'{tag}: fitur sudah lengkap, dilewati'); return
    fwd1, mean_t, std_t = buat_model(model)
    fwd = fwd1 if scen == 's1' else tta(fwd1)
    _ekstrak(tag, subset, scen, lambda X: _jalankan(X, fwd, mean_t, std_t), shard)
    del fwd1, fwd
    if dev == 'cuda':
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- classical features

def cek_invarian_klasik(subset, n=64):
    """Largest relative change of each classical descriptor over the 8 dihedral views, on n training images.
    HSV and GLCM are exactly invariant; LBP (16, 2) changes by a few pixel counts through interpolation rounding."""
    X, worst = np.array(citra(subset, 'train')[:n]), {k: 0.0 for k in BAGIAN_KLASIK}
    for img in X:
        base = fitur_klasik(img)
        for flip in (False, True):
            xf = img[:, ::-1] if flip else img
            for r in range(4):
                v = fitur_klasik(np.ascontiguousarray(np.rot90(xf, r)))
                for k, sl in BAGIAN_KLASIK.items():
                    worst[k] = max(worst[k], float(np.abs(v[sl] - base[sl]).max() / (np.abs(base[sl]).max() + 1e-12)))
    return worst


def ekstrak_klasik(subset, scen, shard=4096):
    """S1 uses the original images and S3 the color-preprocessed ones. S2 reuses the S1 vectors, because these
    descriptors are invariant to the 8 dihedral views (checked numerically by cek_invarian_klasik)."""
    from joblib import Parallel, delayed
    src = 's1' if scen == 's2' else scen
    if scen == 's2':
        ekstrak_klasik(subset, 's1', shard)
        for split in SPLIT:
            a = os.path.join(FITUR, f'{subset}_s1_klasik-raw_{split}.npy')
            b = os.path.join(FITUR, f'{subset}_s2_klasik-raw_{split}.npy')
            if not os.path.exists(b):
                shutil.copyfile(a, b)
            open(os.path.join(FITUR, f'{subset}_s2_klasik-done_{split}'), 'w').close()
        return
    nj = os.cpu_count() or 4
    def hitung(X):
        parts = np.array_split(np.arange(len(X)), nj)
        res = Parallel(n_jobs=nj)(delayed(klasik.batch)(np.array(X[p[0]:p[-1] + 1])) for p in parts if len(p))
        return {'raw': np.concatenate(res)}
    _ekstrak(f'{subset}_{src}_klasik', subset, src, hitung, shard)


BAGIAN_KLASIK = {'Warna HSV': slice(0, 128), 'LBP': slice(128, 156), 'GLCM': slice(156, 174)}


def fitur_klasik_siap(subset, scen):
    """The four classical descriptors, normalised as in the phase-1 notebook (sqrt + L2 for histograms, z-score GLCM)."""
    raw = {s: np.load(os.path.join(FITUR, f'{subset}_{scen}_klasik-raw_{s}.npy')) for s in SPLIT}
    gl = BAGIAN_KLASIK['GLCM']
    mu, sd = raw['train'][:, gl].mean(0), raw['train'][:, gl].std(0) + 1e-8
    fk = {}
    for nama, sl in BAGIAN_KLASIK.items():
        if nama == 'GLCM':
            fk[nama] = {s: l2n((raw[s][:, sl] - mu) / sd) for s in SPLIT}
        else:
            fk[nama] = {s: l2n(np.sqrt(raw[s][:, sl] / np.maximum(raw[s][:, sl].sum(1, keepdims=True), 1e-12))) for s in SPLIT}
    fk['Gabungan klasik'] = {s: (np.hstack([fk[n][s] for n in BAGIAN_KLASIK]) / np.sqrt(3)).astype(np.float32) for s in SPLIT}
    return fk


# ---------------------------------------------------------------- GPU result checks

_GPU = {'ulang': 0}


def _kemiripan_sah(s):
    """Cosine similarities of unit-norm vectors are finite and lie in [-1, 1] up to rounding."""
    return bool(torch.isfinite(s).all() and s.abs().max() <= 1.01)


def _gpu_ulang(hitung, apa, coba=5):
    """Run hitung() -> (valid, result) until the result is valid. Some GPUs (for example with a memory overclock)
    occasionally return corrupted values; a chunk whose result breaks an invariant of exact arithmetic is recomputed."""
    for _ in range(coba):
        sah, out = hitung()
        if sah:
            return out
        _GPU['ulang'] += 1
        log(f'  hasil GPU tidak valid ({apa}), dihitung ulang; total {_GPU["ulang"]} kali')
    raise RuntimeError(f'hasil GPU tetap tidak valid setelah {coba} kali: {apa}')


# ---------------------------------------------------------------- retrieval and metrics (same as eksperimen/kode/evaluate.py)

def l2n(x):
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def fitur(subset, scen, nama):
    """{split: L2-normalised features} for a saved deep feature, e.g. nama='dinov2s-cls'."""
    return {s: l2n(np.load(os.path.join(FITUR, f'{subset}_{scen}_{nama}_{s}.npy'))) for s in SPLIT}


def labels(subset):
    return {s: np.load(os.path.join(FITUR, f'{subset}_{s}_y.npy')) for s in SPLIT}


def per_query(Q, G, yq, yg, ncls, chunk=256):
    """Per-query scores over the full ranking, computed in chunks so that large galleries fit in memory."""
    Gt = torch.from_numpy(G).to(dev); ygt = torch.from_numpy(yg).long().to(dev)
    ranks = torch.arange(1, len(G) + 1, device=dev, dtype=torch.float32)
    n_kelas = torch.bincount(ygt, minlength=ncls)
    out = {}
    for i in range(0, len(Q), chunk):
        q = torch.from_numpy(Q[i:i + chunk]).to(dev); yc = torch.from_numpy(yq[i:i + chunk]).long().to(dev)

        def hitung():
            s = q @ Gt.T
            lab = ygt[torch.argsort(s, dim=1, descending=True)]
            rel = (lab == yc[:, None]).float()
            r = {}
            for k in (1, 3, 5):
                r[f'ACC@{k}'] = rel[:, :k].amax(1)
            # majority vote over top-5; on a tie the query counts as correct if its label is among the tied labels
            votes = F.one_hot(lab[:, :5], ncls).sum(1)
            r['mMV@5'] = (votes.gather(1, yc[:, None])[:, 0] == votes.amax(1)).float()
            r5 = rel[:, :5]; p5 = r5.cumsum(1) / ranks[:5]
            r['mAP@5'] = (p5 * r5).sum(1) / r5.sum(1).clamp(min=1)
            for k in (1, 5, 10):
                r[f'P@{k}'] = rel[:, :k].mean(1)
            r['mAP'] = (rel.cumsum(1) / ranks * rel).sum(1) / rel.sum(1).clamp(min=1)
            # a full ranking holds every gallery item of the query's class exactly once
            sah = (_kemiripan_sah(s) and bool((rel.sum(1) == n_kelas[yc]).all())
                   and all(bool(((v >= 0) & (v <= 1)).all()) for v in r.values()))
            return sah, r

        r = _gpu_ulang(hitung, 'per_query')
        for k, v in r.items():
            out.setdefault(k, []).append(v.cpu().numpy())
    del Gt
    return {k: np.concatenate(v).astype(float) for k, v in out.items()}


def ringkas(pq, yq, ncls, ci=False):
    s = {k: float(100 * v.mean()) for k, v in pq.items()}
    pc = [float(100 * pq['ACC@1'][yq == c].mean()) if (yq == c).any() else float('nan') for c in range(ncls)]
    s['ACC@1 per kelas'] = pc; s['ACC@1 makro'] = float(np.nanmean(pc))
    if ci:  # 95% bootstrap CI over queries
        idx = np.random.default_rng(0).integers(0, len(yq), (1000, len(yq)))
        for m in ('ACC@1', 'mAP'):
            b = 100 * pq[m][idx].mean(1)
            s[f'{m} CI95'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    return s


def uji(Q, G, yq, yg, ncls, ci=False):
    pq = per_query(Q, G, yq, yg, ncls)
    return pq, ringkas(pq, yq, ncls, ci)


def _knn(A, G, k, chunk=1024):
    """Top-k gallery indices and similarities for each row of A (rows of A and G are unit norm)."""
    Gt = torch.from_numpy(G).to(dev); I, W = [], []
    for i in range(0, len(A), chunk):
        a = torch.from_numpy(A[i:i + chunk]).to(dev)

        def hitung():
            w, idx = torch.topk(a @ Gt.T, k, dim=1)
            return _kemiripan_sah(w) and bool(((idx >= 0) & (idx < len(G))).all()), (w, idx)

        w, idx = _gpu_ulang(hitung, 'kNN')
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


def mcnemar(a, b):
    """Exact McNemar test on per-query ACC@1 (a = proposed, b = comparison)."""
    a, b = a.astype(bool), b.astype(bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {'usulan benar, pembanding salah': n10, 'usulan salah, pembanding benar': n01, 'p': float(p)}


# ---------------------------------------------------------------- results

METRIK = ('ACC@1', 'ACC@5', 'mMV@5', 'mAP@5', 'P@10', 'mAP')


def simpan(metode, subset, scen, hasil, perquery):
    """hasil/<metode>_<subset>_<scen>.json and hasil/perquery/<same>.npz (test ACC@1 per query, for McNemar)."""
    hasil = {'metode': metode, 'subset': subset, 'skenario': scen, 'lingkungan': lingkungan(),
             'waktu': time.strftime('%Y-%m-%d %H:%M'), **hasil}
    name = f'{metode}_{subset}_{scen}'
    json.dump(hasil, open(os.path.join(HASIL, name + '.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(PERQUERY, name + '.npz'), **{k: v.astype(bool) for k, v in perquery.items()})
    log(f'simpan {name}: test ' + ' '.join(f'{m}={hasil["test"][m]:.2f}' for m in METRIK))
    return hasil


def baca(metode, subset, scen):
    p = os.path.join(HASIL, f'{metode}_{subset}_{scen}.json')
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def token_dinov2(subset, scen):
    r = baca('model1_dinov2', subset, scen)
    if r is None:
        raise RuntimeError(f'belum ada hasil model1_dinov2 untuk {subset} {scen}: jalankan notebook 04 dulu')
    return r['parameter']['token']


def baca_perquery(metode, subset, scen):
    p = os.path.join(PERQUERY, f'{metode}_{subset}_{scen}.npz')
    return dict(np.load(p)) if os.path.exists(p) else None


def tabel(rows, cols=METRIK):
    """Small markdown table for notebook display."""
    from IPython.display import Markdown, display
    head = '| konfigurasi | ' + ' | '.join(cols) + ' |\n|---|' + '---|' * len(cols) + '\n'
    body = ''.join(f'| {n} | ' + ' | '.join(f'{s[c]:.2f}' for c in cols) + ' |\n' for n, s in rows.items())
    display(Markdown(head + body))
