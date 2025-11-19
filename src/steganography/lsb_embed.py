# src/steganography/lsb_embed.py
import cv2
import numpy as np
import os
from src.utils.ecc import repeat_encode, int_to_bits

DELIM = "###END###"

def text_to_bits(text):
    return ''.join(format(ord(c), '08b') for c in text)

def lsb_embed(cover_path, message, out_path, ecc_r=5):
    img = cv2.imread(cover_path)
    if img is None:
        raise FileNotFoundError(cover_path)

    # Prepare payload: [16-bit length][message][DELIM]
    payload = message + DELIM
    raw_bits = text_to_bits(payload)
    payload_len = len(raw_bits)
    header = int_to_bits(payload_len, 16)  # store payload length in bits
    bits = header + raw_bits
    bits = repeat_encode(bits, r=ecc_r)

    flat = img.flatten()
    if len(bits) > flat.size:
        raise ValueError("Message too large for cover image (LSB).")

    for i, b in enumerate(bits):
        flat[i] = (int(flat[i]) & ~1) | int(b)

    stego = flat.reshape(img.shape).astype(np.uint8)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, stego)
    print(f"[+] LSB embedded -> {out_path} (payload bits={payload_len}, ecc_r={ecc_r})")
    return out_path
