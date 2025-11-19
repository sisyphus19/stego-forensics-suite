# src/steganalysis/metrics.py
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

def psnr(a,b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    mse = np.mean((a-b)**2)
    if mse == 0: return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

def ber(original, extracted):
    bo = ''.join(format(ord(c),'08b') for c in original)
    be = ''.join(format(ord(c),'08b') for c in extracted)
    L = min(len(bo), len(be))
    if L == 0: return 1.0
    mismatches = sum(1 for i in range(L) if bo[i] != be[i])
    return mismatches / L

def chi_square(cover_path, stego_path):
    c = cv2.imread(cover_path, cv2.IMREAD_GRAYSCALE).ravel()
    s = cv2.imread(stego_path, cv2.IMREAD_GRAYSCALE).ravel()
    h1, _ = np.histogram(c, bins=256, range=(0,256))
    h2, _ = np.histogram(s, bins=256, range=(0,256))
    h1 = h1.astype(float) + 1e-12
    return float(np.sum((h1 - h2)**2 / h1))
