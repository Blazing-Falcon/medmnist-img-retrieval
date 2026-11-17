# Color preprocessing for scenario S3.
# BloodMNIST: CLAHE on the L channel of CIELAB. PathMNIST: Macenko stain normalisation to one fixed reference patch.
import os
import numpy as np, cv2

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def clahe_l(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = _clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _macenko_fit(img, Io=240, alpha=1, beta=0.15):
    od = -np.log((img.reshape(-1, 3).astype(np.float64) + 1) / Io)
    odh = od[(od >= beta).all(1)]
    if len(odh) < 50:
        return None, None
    _, V = np.linalg.eigh(np.cov(odh.T))
    V = V[:, 1:3]
    th = odh @ V
    phi = np.arctan2(th[:, 1], th[:, 0])
    mn, mx = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = V @ np.array([np.cos(mn), np.sin(mn)]); v2 = V @ np.array([np.cos(mx), np.sin(mx)])
    HE = np.array([v1, v2]).T if v1[0] > v2[0] else np.array([v2, v1]).T
    C = np.linalg.lstsq(HE, od.T, rcond=None)[0]
    maxC = np.percentile(C, 99, axis=1)
    return HE, maxC


_ref = {}


def set_macenko_reference(img):
    _ref['HE'], _ref['maxC'] = _macenko_fit(img)


def macenko(img, Io=240):
    HE, maxC = _macenko_fit(img)
    if HE is None:  # almost no tissue (e.g. background patches): leave unchanged
        return img
    od = -np.log((img.reshape(-1, 3).astype(np.float64) + 1) / Io)
    C = np.linalg.lstsq(HE, od.T, rcond=None)[0]
    C *= (_ref['maxC'] / maxC)[:, None]
    out = Io * np.exp(-(_ref['HE'] @ C))
    return np.clip(out.T.reshape(img.shape), 0, 255).astype(np.uint8)


def color_preprocess(subset, batch):
    if subset == 'bloodmnist':
        return np.stack([clahe_l(x) for x in batch])
    if subset == 'pathmnist':
        if not _ref:
            raise RuntimeError('call set_macenko_reference(img) first')
        return np.stack([macenko(x) for x in batch])
    raise ValueError(subset)
