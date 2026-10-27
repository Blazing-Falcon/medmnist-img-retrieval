# Extract frozen features for MedMNIST+ subsets (train = gallery, test = queries).
import sys, os, time
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4)
data_dir, out_dir, subset, model_name = sys.argv[1:5]
d = np.load(os.path.join(data_dir, f'{subset}_224.npz'))
dev = 'cpu'


def to_tensor(x):
    t = torch.from_numpy(x).float() / 255.0
    if t.ndim == 3:
        t = t[..., None].repeat(1, 1, 1, 3)
    return t.permute(0, 3, 1, 2)


if model_name == 'densenet121':
    import torchvision
    m = torchvision.models.densenet121(weights='IMAGENET1K_V1').eval()
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    def fwd(x):
        f = m.features(x); f = F.relu(f)
        return {'gap': F.adaptive_avg_pool2d(f, 1).flatten(1)}
elif model_name == 'biomedclip':
    import open_clip
    m, _, pre = open_clip.create_model_and_transforms('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    m = m.eval()
    mean, std = list(pre.transforms[-1].mean), list(pre.transforms[-1].std)
    def fwd(x):
        return {'img': m.encode_image(x)}
elif model_name.startswith('dinov2'):
    import timm
    arch = {'dinov2s': 'vit_small_patch14_dinov2.lvd142m', 'dinov2b': 'vit_base_patch14_dinov2.lvd142m', 'dinov2s_tta': 'vit_small_patch14_dinov2.lvd142m'}[model_name]
    m = timm.create_model(arch, pretrained=True, img_size=224, num_classes=0).eval()
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    def fwd1(x):
        t = m.forward_features(x)
        n = m.num_prefix_tokens
        return {'cls': t[:, 0], 'patchmean': t[:, n:].mean(1)}
    if model_name.endswith('_tta'):
        # average features over the four 90-degree rotations
        def fwd(x):
            outs = [fwd1(torch.rot90(x, r, dims=(2, 3))) for r in range(4)]
            return {k: sum(F.normalize(o[k], dim=1) for o in outs) / 4 for k in outs[0]}
    else:
        fwd = fwd1

mean_t = torch.tensor(mean).view(1, 3, 1, 1); std_t = torch.tensor(std).view(1, 3, 1, 1)
for split in ('train', 'test'):
    X = d[f'{split}_images']
    outs = {}
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(X), 64):
            x = (to_tensor(X[i:i + 64]) - mean_t) / std_t
            for k, v in fwd(x).items():
                outs.setdefault(k, []).append(v.numpy().astype(np.float32))
    for k, v in outs.items():
        np.save(os.path.join(out_dir, f'{subset}_{model_name}-{k}_{split}.npy'), np.concatenate(v))
    np.save(os.path.join(out_dir, f'{subset}_{split}_y.npy'), d[f'{split}_labels'].ravel())
    print(subset, model_name, split, len(X), f'{time.time() - t0:.0f}s', flush=True)
