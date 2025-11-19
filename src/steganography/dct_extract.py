# src/steganography/dct_extract.py

import os
import cv2
import numpy as np
import math

from src.utils.ecc import repeat_decode
from src.steganography.header_qim import extract_header_dct
from src.steganography.dct_midband import (
    get_midband_positions,
    pixels_to_blocks_list,
)

DELIM = "###END###"


def ensure_mult8(img):
    h, w = img.shape
    return img[: h - (h % 8), : w - (w % 8)]


def _round_nearest(x: float) -> int:
    return int(math.floor(x + 0.5))


def qim_extract_bit(coeff, q):
    k = _round_nearest(float(coeff) / float(q))
    return int(k & 1)


def bits_to_text(bits):
    chars = [bits[i:i + 8] for i in range(0, len(bits), 8)]
    return "".join(chr(int(b, 2)) for b in chars if len(b) == 8)


def dct_extract(
    stego_path,
    out_path=None,
    ecc_r=5,
    Q_payload=8.0,
    Q_header=8.0,
    mid_count_payload=15,
    mid_count_header=15,
    header_ecc_r=3,
):
    """
    Full DCT extraction with:
    - Robust DCT-QIM header extraction
    - DCT-QIM payload extraction
    """

    # ----------------------------------------------------------
    # STEP 1: Load stego (NPY or PNG)
    # ----------------------------------------------------------
    if stego_path.endswith(".npy"):
        img = np.load(stego_path).astype(np.uint8)
    else:
        img = cv2.imread(stego_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(stego_path)

    img = ensure_mult8(img)
    img_float = img.astype(np.float32)
    H, W = img.shape

    # ----------------------------------------------------------
    # STEP 2: Extract robust header from DCT midband
    # ----------------------------------------------------------
    payload_len, header_bits_28 = extract_header_dct(
        img_float,
        Q=Q_header,
        mid_count=mid_count_header,
        ecc_r=header_ecc_r,
    )

    print(f"[DEBUG] header bits = {header_bits_28} -> payload_len = {payload_len}")

    # ----------------------------------------------------------
    # STEP 3: Determine which blocks contained the header
    # ----------------------------------------------------------
    num_header_bits_total = 28 * header_ecc_r
    header_block_positions = pixels_to_blocks_list(num_header_bits_total, W, H)
    header_block_set = set(header_block_positions)

    blocks = [(bi, bj) for bi in range(0, H, 8) for bj in range(0, W, 8)]
    payload_blocks = [b for b in blocks if b not in header_block_set]

    # ----------------------------------------------------------
    # STEP 4: Extract payload bits via DCT-QIM
    # ----------------------------------------------------------
    MID_payload = get_midband_positions(count=mid_count_payload)

    total_ecc_bits = payload_len * ecc_r
    payload_bits = []

    for (bi, bj) in payload_blocks:
        if len(payload_bits) >= total_ecc_bits:
            break

        block = img_float[bi:bi + 8, bj:bj + 8]
        D = cv2.dct(block)

        for (u, v) in MID_payload:
            if len(payload_bits) >= total_ecc_bits:
                break

            bit = qim_extract_bit(D[u, v], Q_payload)
            payload_bits.append(str(bit))

    # ----------------------------------------------------------
    # STEP 5: ECC decode
    # ----------------------------------------------------------
    payload_bits = "".join(payload_bits)
    decoded_bits = repeat_decode(payload_bits, ecc_r)

    decoded_bits = decoded_bits[:payload_len]

    # ----------------------------------------------------------
    # STEP 6: Convert bits → text and trim delimiter
    # ----------------------------------------------------------
    msg = bits_to_text(decoded_bits)

    if DELIM in msg:
        msg = msg.split(DELIM)[0]
    else:
        print("[!] WARNING: delimiter missing")

    # ----------------------------------------------------------
    # STEP 7: Save output
    # ----------------------------------------------------------
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(msg)
        print(f"[+] extracted text saved: {out_path}")

    return msg
