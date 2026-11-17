# Frozen feature extraction for MedMNIST+ (train = gallery, val = tuning queries, test = final queries).
# usage: python extract.py DATA_NPZ OUT_DIR SUBSET MODEL SCENARIO
#   MODEL    densenet121 | biomedclip | dinov2s
#   SCENARIO s1 (original) | s2 (8 dihedral TTA) | s3 (color preprocessing + 8 dihedral TTA)
import sys, os, time
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get('THREADS', '4')))
npz, out_dir, subset, model_name, scen = sys.argv[1:6]
d = np.load(npz)
os.makedirs(out_dir, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
BS = 256 if dev == 'cuda' else 64


def to_tensor(x):
    t = torch.from_numpy(x).to(dev).float() / 255.0
    if t.ndim == 3:
        t = t[..., None].repeat(1, 1, 1, 3)
    t = t.permute(0, 3, 1, 2)
    if t.shape[-1] != 224:
        t = F.interpolate(t, size=224, mode='bicubic', align_corners=False).clamp(0, 1)
    return t


if model_name == 'densenet121':
    import torchvision
    m = torchvision.models.densenet121(weights='IMAGENET1K_V1').eval()
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    def fwd1(x):
        return {'gap': F.adaptive_avg_pool2d(F.relu(m.features(x)), 1).flatten(1)}
elif model_name == 'biomedclip':
    import open_clip
    m, _, pre = open_clip.create_model_and_transforms('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    m = m.eval()
    mean, std = list(pre.transforms[-1].mean), list(pre.transforms[-1].std)
    def fwd1(x):
        return {'img': m.encode_image(x).float()}
elif model_name == 'dinov2s':
    import timm
    m = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, img_size=224, num_classes=0).eval()
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    def fwd1(x):
        t = m.forward_features(x).float()
        return {'cls': t[:, 0], 'patchmean': t[:, m.num_prefix_tokens:].mean(1)}

m = m.to(dev)

if scen == 's1':
    fwd = fwd1
else:
    # mean of L2-normalised embeddings over the 8 dihedral views (4 rotations x optional flip)
    def fwd(x):
        acc = None
        for flip in (False, True):
            xf = torch.flip(x, dims=(3,)) if flip else x
            for r in range(4):
                o = fwd1(torch.rot90(xf, r, dims=(2, 3)))
                o = {k: F.normalize(v, dim=1) for k, v in o.items()}
                acc = o if acc is None else {k: acc[k] + o[k] for k in acc}
        return {k: v / 8 for k, v in acc.items()}

if scen == 's3':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from preprocess import color_preprocess, set_macenko_reference
    if subset == 'pathmnist':
        # fixed reference: first training patch of class 6 (normal colon mucosa), shared by gallery and queries
        ref_i = int(np.flatnonzero(d['train_labels'].ravel() == 6)[0])
        set_macenko_reference(d['train_images'][ref_i])
else:
    color_preprocess = None

mean_t = torch.tensor(mean, device=dev).view(1, 3, 1, 1); std_t = torch.tensor(std, device=dev).view(1, 3, 1, 1)
for split in ('train', 'val', 'test'):
    done = os.path.join(out_dir, f'{subset}_{scen}_{model_name}-done_{split}')
    if os.path.exists(done):  # lets an interrupted Colab run resume
        print('skip', split); continue
    X = d[f'{split}_images']
    outs = {}
    t0 = time.time()
    with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
        for i in range(0, len(X), BS):
            xb = X[i:i + BS]
            if color_preprocess is not None:
                xb = color_preprocess(subset, xb)
            x = (to_tensor(xb).to(dev) - mean_t) / std_t
            for k, v in fwd(x).items():
                outs.setdefault(k, []).append(v.float().cpu().numpy())
            if i % (BS * 20) == 0:
                print(f'  {split} {i}/{len(X)} {time.time() - t0:.0f}s', flush=True)
    for k, v in outs.items():
        np.save(os.path.join(out_dir, f'{subset}_{scen}_{model_name}-{k}_{split}.npy'), np.concatenate(v))
    np.save(os.path.join(out_dir, f'{subset}_{split}_y.npy'), d[f'{split}_labels'].ravel())
    open(done, 'w').close()
    print(subset, scen, model_name, split, len(X), f'{time.time() - t0:.0f}s', flush=True)
