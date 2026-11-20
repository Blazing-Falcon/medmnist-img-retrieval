# Classical hand-crafted descriptors (kept in a light module so joblib workers do not import torch).
import numpy as np, cv2
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops


def fitur_klasik(img):
    """HSV histogram 8x4x4, uniform LBP (8,1)+(16,2), GLCM 6 properties x 3 distances (mean of 4 directions)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    warna = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    abu = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lbp = np.concatenate([np.bincount(local_binary_pattern(abu, P, R, 'uniform').astype(int).ravel(), minlength=P + 2)
                          for P, R in ((8, 1), (16, 2))])
    g = graycomatrix(abu // 8, [1, 2, 4], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    glcm = np.concatenate([graycoprops(g, p).mean(1) for p in ('contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM')])
    return np.concatenate([warna, lbp, glcm]).astype(np.float32)


def batch(X):
    return np.stack([fitur_klasik(x) for x in X])


