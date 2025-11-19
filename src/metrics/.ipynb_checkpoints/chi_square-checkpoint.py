# src/metrics/chi_square.py

import numpy as np

def chi_square_distance(img1, img2):
    """
    Computes Chi-Square distance between two grayscale images using histograms.
    """
    if img1 is None or img2 is None:
        raise ValueError("Images must not be None.")

    # compute histograms (256 bins)
    hist1, _ = np.histogram(img1.flatten(), bins=256, range=(0, 255))
    hist2, _ = np.histogram(img2.flatten(), bins=256, range=(0, 255))

    # avoid division by zero
    hist_sum = hist1 + hist2
    mask = hist_sum != 0

    chi = np.sum((hist1[mask] - hist2[mask])**2 / (hist_sum[mask] + 1e-8))
    return float(chi)
