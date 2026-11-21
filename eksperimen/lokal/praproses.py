# Color preprocessing for scenario S3 (same math as eksperimen/kode/preprocess.py).
# BloodMNIST: CLAHE on the L channel of CIELAB. PathMNIST: Macenko stain normalisation to one fixed reference patch.
# Scenario S3m is S3 with a guarded Macenko (aman=True); S3 itself is kept unchanged so its results stay reproducible.
# The Macenko reference is passed explicitly so the functions also work in joblib worker processes.
import numpy as np, cv2


def clahe_l(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def macenko_fit(img, Io=240, alpha=1, beta=0.15):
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


def macenko_layak(HE, maxC, ref, faktor=2.0):
    """True when a fit is a plausible H&E stain: every stain vector has non-negative optical density and the
    concentration scale ref/maxC of both stains lies in [1/faktor, faktor]. Fits that fail come from patches with
    little stain (saturated channels, background) and turn into strong false colours when applied."""
    if HE is None:
        return False
    with np.errstate(divide='ignore', invalid='ignore'):
        skala = ref[1] / maxC
    return bool((HE >= 0).all() and ((skala >= 1 / faktor) & (skala <= faktor)).all())


def macenko(img, ref, Io=240, aman=False):
    """aman=True also leaves the image unchanged when macenko_layak rejects its fit."""
    HE, maxC = macenko_fit(img)
    if HE is None:  # almost no tissue (e.g. background patches): leave unchanged
        return img
    if aman and not macenko_layak(HE, maxC, ref):
        return img
    od = -np.log((img.reshape(-1, 3).astype(np.float64) + 1) / Io)
    C = np.linalg.lstsq(HE, od.T, rcond=None)[0]
    C *= (ref[1] / maxC)[:, None]
    out = Io * np.exp(-(ref[0] @ C))
    return np.clip(out.T.reshape(img.shape), 0, 255).astype(np.uint8)


def color_batch(subset, batch, ref=None, aman=False):
    if subset == 'bloodmnist':
        return np.stack([clahe_l(x) for x in batch])
    if subset == 'pathmnist':
        return np.stack([macenko(x, ref, aman=aman) for x in batch])
    raise ValueError(subset)


def macenko_status(batch, ref):
    """Per image: 0 normalised in S3 and S3m, 1 left unchanged in both (too little tissue to fit),
    2 normalised in S3 but left unchanged in S3m (fit rejected by macenko_layak)."""
    out = []
    for x in batch:
        HE, maxC = macenko_fit(x)
        out.append(1 if HE is None else (0 if macenko_layak(HE, maxC, ref) else 2))
    return np.array(out, np.int8)
