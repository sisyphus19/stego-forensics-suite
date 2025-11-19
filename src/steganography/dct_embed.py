# src/steganography/dct_embed.py
import os
import cv2
import numpy as np
import math

from src.utils.ecc import repeat_encode
from src.steganography.dct_midband import get_midband_positions, pixels_to_blocks_list
from src.steganography.header_qim import encode_header_len, embed_header_dct

DELIM = "###END###"


def ensure_mult8(img):
    h, w = img.shape
    return img[: h - (h % 8), : w - (w % 8)]


def _round_nearest(x: float) -> int:
    return int(math.floor(x + 0.5))


def qim_embed_bit(coeff, bit, q, nudge_small=True):
    if nudge_small and abs(coeff) < (0.6 * q):
        coeff = np.sign(coeff) * q if coeff != 0 else q

    k = _round_nearest(float(coeff) / float(q))
    k = (k & ~1) | (1 if bit else 0)
    return float(k * q)


def text_to_bits(s):
    return "".join(format(ord(c), "08b") for c in s)


def dct_embed(
    cover_path,
    message,
    out_path,
    ecc_r=5,
    Q_payload=8.0,
    Q_header=8.0,
    mid_count_payload=15,
    mid_count_header=15,
    header_ecc_r=3,
):
    """
    Full DCT steganography with:
    - QIM header embedded in DCT midband (robust)
    - QIM payload embedded in DCT midband of remaining blocks
    """

    # ----------------------------------------------------------
    # STEP 1: Load cover (grayscale) and ensure multiples of 8
    # ----------------------------------------------------------
    img = cv2.imread(cover_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(cover_path)

    img = ensure_mult8(img)
    H_img, W_img = img.shape
    stego = img.astype(np.float32)

    # ----------------------------------------------------------
    # STEP 2: Prepare payload bits
    # ----------------------------------------------------------
    raw_bits = text_to_bits(message + DELIM)
    payload_len = len(raw_bits)

    # ECC on payload
    payload_ecc_bits = repeat_encode(raw_bits, r=ecc_r)
    payload_ecc_list = list(payload_ecc_bits)

    # ----------------------------------------------------------
    # STEP 3: EMBED ROBUST HEADER (QIM + ECC)
    # ----------------------------------------------------------
    # header bits = 28 bits (Hamming-coded length)
    # optionally repeated via header_ecc_r
    header_bits_28 = encode_header_len(payload_len)
    if header_ecc_r > 1:
        header_bits_rep = "".join(b * header_ecc_r for b in header_bits_28)
    else:
        header_bits_rep = header_bits_28

    num_header_bits = len(header_bits_rep)

    # embed header using DCT-QIM
    stego = embed_header_dct(
        stego,
        payload_len=payload_len,
        Q=Q_header,
        mid_count=mid_count_header,
        ecc_r=header_ecc_r,
    )

    # ----------------------------------------------------------
    # STEP 4: Compute header block positions so we SKIP them for payload
    # ----------------------------------------------------------
    header_block_positions = pixels_to_blocks_list(num_header_bits, W_img, H_img)
    header_block_set = set(header_block_positions)

    # all blocks
    blocks = [(bi, bj) for bi in range(0, H_img, 8) for bj in range(0, W_img, 8)]

    # payload blocks = all except header blocks
    payload_blocks = [b for b in blocks if b not in header_block_set]

    MID_payload = get_midband_positions(count=mid_count_payload)

    # ----------------------------------------------------------
    # STEP 5: Embed payload (QIM)
    # ----------------------------------------------------------
    p_idx = 0
    for (bi, bj) in payload_blocks:
        if p_idx >= len(payload_ecc_list):
            break

        block = stego[bi:bi + 8, bj:bj + 8]
        D = cv2.dct(block.astype(np.float32))

        for (u, v) in MID_payload:
            if p_idx >= len(payload_ecc_list):
                break

            bit = int(payload_ecc_list[p_idx])
            D[u, v] = qim_embed_bit(D[u, v], bit, Q_payload)
            p_idx += 1

        stego[bi:bi + 8, bj:bj + 8] = cv2.idct(D)

    # ----------------------------------------------------------
    # STEP 6: Final output
    # ----------------------------------------------------------
    stego = np.clip(stego, 0, 255).astype(np.uint8)

    # Save in .npy for no quantization loss
    safe_path = out_path.replace(".png", ".npy")
    np.save(safe_path, stego)

    print(f"[+] DCT embed (NPY) saved: {safe_path}")
    print(f"[INFO] Payload bits: {len(raw_bits)}, ECC payload bits: {len(payload_ecc_bits)}")
    print(f"[INFO] Header bits (with repetition): {num_header_bits}")

    return safe_path
