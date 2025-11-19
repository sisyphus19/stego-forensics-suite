# src/debug/header_check.py
import sys, os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE)   # Add src/ as import root

import cv2
import numpy as np

from utils.ecc import hamming74_encode_4bits
from steganography.dct_embed import MID, Q, ensure_mult8


def build_expected_header_stream(payload_len, R_HEADER=3):
    header16 = format(payload_len, '016b')
    header_codewords = []
    for i in range(0,16,4):
        nibble = header16[i:i+4]
        cw = hamming74_encode_4bits(nibble)
        header_codewords.append(cw)
    # replicate
    return ''.join(cw * R_HEADER for cw in header_codewords)

def read_raw_header_bits_from_stego(stego_path, need_header_bits):
    img = cv2.imread(stego_path, 0)
    img = ensure_mult8(img)
    H,W = img.shape
    bits = []
    for i in range(0, H, 8):
        for j in range(0, W, 8):
            D = cv2.dct(img[i:i+8, j:j+8].astype(float))
            for (u,v) in MID:
                k = int(np.round(D[u,v] / (2*Q)))
                # reconstruct what embedding would have set:
                # we can extract candidate bit by comparing distance to even/odd bins:
                diff_even = abs(D[u,v] - (2*k)*Q)
                diff_odd  = abs(D[u,v] - (2*k+1)*Q)
                bit = '1' if diff_odd < diff_even else '0'
                bits.append(bit)
                if len(bits) >= need_header_bits:
                    return ''.join(bits)
    return ''.join(bits)

if __name__ == "__main__":
    # set the same params used during embed
    R_HEADER = 9      # set to whatever you used
    ecc_r = 5         # payload ecc
    payload_len = 264 # set your original payload bit length (e.g. 264)
    stego_path = "data/stego_images/output_dct.png"

    expected = build_expected_header_stream(payload_len, R_HEADER=R_HEADER)
    raw = read_raw_header_bits_from_stego(stego_path, need_header_bits=len(expected))

    print("expected header stream (first 112 bits):", expected[:112])
    print("raw header stream      (first 112 bits):", raw[:112])
    # compute per-bit mismatch
    mismatches = [i for i,(a,b) in enumerate(zip(expected, raw)) if a!=b]
    print("mismatch count:", len(mismatches))
    print("mismatch indices (first 40):", mismatches[:40])
