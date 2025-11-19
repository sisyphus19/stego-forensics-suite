import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chisquare

def compute_hist(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    hist, _ = np.histogram(img.ravel(), bins=256, range=(0,256))
    return hist

def compare_histograms(a_path, b_path, plot=False):
    h1 = compute_hist(a_path)
    h2 = compute_hist(b_path)
    # normalize
    h1n = h1 / (h1.sum() + 1e-12)
    h2n = h2 / (h2.sum() + 1e-12)
    chi = np.sum((h1n - h2n)**2 / (h1n + 1e-12))
    if plot:
        plt.plot(h1n, label='cover')
        plt.plot(h2n, label='stego')
        plt.legend()
        plt.show()
    return chi

