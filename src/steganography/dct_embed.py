# src/steganography/dct_embed.py
import os
import cv2
import numpy as np
import math

from src.utils.ecc import repeat_encode, hamming74_encode_4bits
from src.steganography.dct_midband import get_midband_positions, pixels_to_blocks_list

DELIM = "###END###"


def ensure_mult8(img):
    h, w = img.shape
    return img[: h - (h % 8), : w - (w % 8)]


def _round_nearest(x: float) -> int:
    return int(math.floor(x + 0.5))


def qim_embed_bit(coeff, bit, q, nudge_small=True):
    # stabilize low-magnitude coefficients
    if nudge_small and abs(coeff) < (0.6 * q):
        coeff = np.sign(coeff) * q if coeff != 0 else q

    k = _round_nearest(float(coeff) / float(q))
    k = (k & ~1) | (1 if bit else 0)
    return float(k * q)


def text_to_bits(s):
    return ''.join(format(ord(c), "08b") for c in s)



def dct_embed(
    cover_path,
    message,
    out_path,
    ecc_r=5,
    R_HEADER_rep=15,
    Q_payload=8.0,
    mid_count=15,
):

    # Load cover
    img = cv2.imread(cover_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(cover_path)

    img = ensure_mult8(img)
    H_img, W_img = img.shape

    # payload bits
    raw_bits = text_to_bits(message + DELIM)
    payload_len = len(raw_bits)

    # header bits (16-bit length encoded as 4 Hamming(7,4) words)
    payload_len_16 = format(payload_len, "016b")
    header_codewords = []
    for i in range(0, 16, 4):
        nib = payload_len_16[i:i+4]
        header_codewords.append(hamming74_encode_4bits(nib))

    header_bits = ''.join(header_codewords)           # 28 bits
    header_bits_rep = ''.join(b * R_HEADER_rep for b in header_bits)
    header_bits_list = list(header_bits_rep)          # 28 * rep

    # write header in raster LSBs
    flat = img.flatten()
    for i, b in enumerate(header_bits_list):
        flat[i] = (int(flat[i]) & ~1) | int(b)
    img = flat.reshape(img.shape).astype(np.uint8)

    # prepare DCT embedding
    stego = img.astype(np.float32)

    blocks = [(bi, bj) for bi in range(0, H_img, 8) for bj in range(0, W_img, 8)]

    # header blocks
    header_block_set = set(pixels_to_blocks_list(len(header_bits_list), W_img, H_img))


    # payload blocks
    payload_positions = [b for b in blocks if b not in header_block_set]

    # ECC
    payload_ecc = repeat_encode(raw_bits, r=ecc_r)
    payload_ecc_list = list(payload_ecc)

    MID = get_midband_positions(count=mid_count)

    # embed payload
    p_idx = 0
    for (bi, bj) in payload_positions:
        if p_idx >= len(payload_ecc_list):
            break

        block = stego[bi:bi+8, bj:bj+8].astype(np.float32)
        D = cv2.dct(block)

        for (u, v) in MID:
            if p_idx >= len(payload_ecc_list):
                break
            bit = int(payload_ecc_list[p_idx])
            D[u, v] = qim_embed_bit(D[u, v], bit, Q_payload)
            p_idx += 1

        stego[bi:bi+8, bj:bj+8] = cv2.idct(D)

    # clip and save in NPY (no PNG corruption!)
    stego = np.clip(stego, 0, 255).astype(np.uint8)

    # save .npy instead of PNG
    safe_path = out_path.replace(".png", ".npy")
    np.save(safe_path, stego)

    print(f"[+] DCT embed (NPY) saved: {safe_path}")
    return safe_path
