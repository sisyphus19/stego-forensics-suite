# src/steganalysis/features.py
import numpy as np
import cv2
from scipy.fftpack import dct


# ------------------------------------------------------------
# 1. SPAM-like noise residual features (strong for LSB)
# ------------------------------------------------------------
def spam_features(img):
    img = img.astype(np.float32)
    r = img - cv2.GaussianBlur(img, (3, 3), 0)
    r = np.clip(r, -3, 3)

    feats = []
    dirs = [(0,1), (1,0), (1,1), (1,-1)]
    for dy, dx in dirs:
        shifted = np.roll(r, shift=(-dy, -dx), axis=(0,1))
        diff = r - shifted
        diff = np.clip(diff, -3, 3)

        hist, _ = np.histogram(diff, bins=np.arange(-3.5, 4.5, 1))
        hist = hist / (hist.sum() + 1e-9)
        feats.extend(hist)

    return np.array(feats)


# ------------------------------------------------------------
# 2. Improved DCT midband features (strong for DCT stego)
# ------------------------------------------------------------
MIDBAND = [
    (0,3),(0,4),(1,2),(1,3),(1,4),
    (2,1),(2,2),(2,3),(3,0),(3,1),(3,2)
]

def dct_features(img):
    H, W = img.shape
    H -= H % 8
    W -= W % 8

    out = []
    for y in range(0, H, 8):
        for x in range(0, W, 8):
            blk = img[y:y+8, x:x+8].astype(np.float32)
            D = dct(dct(blk.T, norm="ortho").T, norm="ortho")
            mid = [D[u,v] for (u,v) in MIDBAND]
            out.append(mid)

    A = np.array(out)
    return np.concatenate([
        A.mean(axis=0),
        A.std(axis=0),
        np.median(A, axis=0),
        np.percentile(A, 75, axis=0) - np.percentile(A, 25, axis=0)
    ])


# ------------------------------------------------------------
# 3. Histogram + moments
# ------------------------------------------------------------
def histogram_features(img):
    h = cv2.calcHist([img], [0], None, [64], [0,256]).flatten()
    h = h / (h.sum() + 1e-9)
    mean = (h * np.arange(64)).sum()
    var = ((np.arange(64) - mean)**2 * h).sum()
    skew = ((np.arange(64) - mean)**3 * h).sum() / (var**1.5 + 1e-9)
    return np.concatenate([h, [mean, var, skew]])


# ------------------------------------------------------------
# FINAL COMBINED FEATURE SET
# ------------------------------------------------------------
def extract_all_features(img):
    return np.concatenate([
        histogram_features(img),
        dct_features(img),
        spam_features(img)
    ])
