import cv2
import numpy as np
from scipy.stats import chisquare

def chi_square_test(cover_path, stego_path):
    c = cv2.imread(cover_path, cv2.IMREAD_GRAYSCALE).ravel()
    s = cv2.imread(stego_path, cv2.IMREAD_GRAYSCALE).ravel()
    h1, _ = np.histogram(c, bins=256, range=(0,256))
    h2, _ = np.histogram(s, bins=256, range=(0,256))
    # avoid zero
    h1 = h1.astype(float) + 1e-12
    h2 = h2.astype(float) + 1e-12
    chi = np.sum((h1 - h2)**2 / h1)
    print(f"Chi-Square Statistic ≈ {chi:.4f}")
    return chi
