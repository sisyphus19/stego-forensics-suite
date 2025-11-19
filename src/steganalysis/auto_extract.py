import cv2
import numpy as np
from src.steganography.lsb_extract import lsb_extract
from src.steganography.dct_extract import dct_extract

def detect_embedding_type(img):
    flat = img.flatten()

    # LSB test: check randomness of LSBs
    lsb = flat & 1
    ratio = np.mean(lsb)

    if 0.45 < ratio < 0.55:
        return "LSB"

    # DCT test: energy shape
    dct = cv2.dct(np.float32(img[:8, :8]))
    if abs(dct[4,4]) % 1 < 0.2:
        return "DCT"

    return "Unknown"

def extract_hidden_data(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return "Error: image not found"

    stego_type = detect_embedding_type(img)

    if stego_type == "LSB":
        lsb_extract(image_path, "data/auto_extracted_lsb.txt")
        return "[AUTO] LSB detected → LSB extractor used."

    elif stego_type == "DCT":
        dct_extract(image_path, "data/auto_extracted_dct.txt")
        return "[AUTO] DCT detected → DCT extractor used."

    return "Could not classify embedding method."
