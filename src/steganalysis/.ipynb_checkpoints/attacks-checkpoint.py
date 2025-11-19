# src/steganalysis/attacks.py

import cv2
import numpy as np


# --------------------------------------------------------
# Gaussian Noise (with alias)
# --------------------------------------------------------
def gaussian_noise(img, sigma=10):
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    attacked = img.astype(np.float32) + noise
    return np.clip(attacked, 0, 255).astype(np.uint8)

def add_gaussian_noise(img, sigma=10):
    return gaussian_noise(img, sigma)


# --------------------------------------------------------
# JPEG Compression
# --------------------------------------------------------
# steganalysis/attacks.py

import cv2
import numpy as np

def jpeg_compress(img_path, out_path, quality=80):
    """
    JPEG recompression attack.
    Reads image -> re-encodes as JPEG -> reloads into PNG-safe img.
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)

    # Encode to JPEG in memory
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    ok, enc = cv2.imencode(".jpg", img, encode_param)
    if not ok:
        raise RuntimeError("JPEG compression failed")

    # Save JPEG file
    with open(out_path, "wb") as f:
        f.write(enc.tobytes())

    return out_path



# --------------------------------------------------------
# Crop Attack (generic crop)
# --------------------------------------------------------
def crop_attack(img, crop_percent=0.1):
    h, w = img.shape
    ch = int(h * crop_percent)
    cw = int(w * crop_percent)

    cropped = img[ch:h-ch, cw:w-cw]
    resized = cv2.resize(cropped, (w, h))
    return resized


# --------------------------------------------------------
# Center Crop Variant (requested by main.py)
# --------------------------------------------------------
def crop_center(img, crop_percent=0.1):
    h, w = img.shape
    ch = int(h * crop_percent)
    cw = int(w * crop_percent)

    # crop around center
    start_h = ch // 2
    start_w = cw // 2
    cropped = img[start_h:h-start_h, start_w:w-start_w]

    # resize back to original size
    resized = cv2.resize(cropped, (w, h))
    return resized


# --------------------------------------------------------
# Gaussian Blur
# --------------------------------------------------------
def blur3(img):
    return cv2.GaussianBlur(img, (3, 3), 0)
