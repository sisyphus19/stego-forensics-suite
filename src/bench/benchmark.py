# src/bench/benchmark.py
import cv2, os
from src.steganography.lsb_embed import lsb_embed
from src.steganography.dct_embed import dct_embed
from src.steganography.lsb_extract import lsb_extract
from src.steganography.dct_extract import dct_extract
from src.steganalysis.attacks import add_gaussian_noise, jpeg_compress, crop_center
from src.steganalysis.metrics import ber, psnr
import numpy as np

def run_attacks(cover_path, stego_path, message, ecc_r=5):
    os.makedirs("data/attacked", exist_ok=True)
    results = {}

    # load original stego grayscale for PSNR baseline
    base = cv2.imread(stego_path, cv2.IMREAD_GRAYSCALE)

    # Gaussian
    noisy = add_gaussian_noise(base, sigma=12)
    cv2.imwrite("data/attacked/noisy.png", noisy)
    extracted = dct_extract("data/attacked/noisy.png", None, ecc_r=ecc_r)
    results['gaussian'] = {'ber': ber(message, extracted), 'psnr': psnr(base, noisy)}

    # JPEG
    jpeg_p = jpeg_compress(stego_path, "data/attacked/jpeg80.jpg", quality=80)
    extracted = dct_extract(jpeg_p, None, ecc_r=ecc_r)
    results['jpeg_q80'] = {'ber': ber(message, extracted), 'psnr': psnr(base, cv2.imread(jpeg_p,0))}

    # Crop
    cropped = crop_center(base, frac=0.1)
    cv2.imwrite("data/attacked/crop10.png", cropped)
    extracted = dct_extract("data/attacked/crop10.png", None, ecc_r=ecc_r)
    results['crop10'] = {'ber': ber(message, extracted), 'psnr': psnr(base, cropped)}

    # Blur
    blur = cv2.GaussianBlur(base, (3,3), 0)
    cv2.imwrite("data/attacked/blur3.png", blur)
    extracted = dct_extract("data/attacked/blur3.png", None, ecc_r=ecc_r)
    results['blur3'] = {'ber': ber(message, extracted), 'psnr': psnr(base, blur)}

    return results
