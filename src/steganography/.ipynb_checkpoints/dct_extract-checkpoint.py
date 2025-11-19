import os
import cv2
import numpy as np
import math

from src.utils.ecc import repeat_decode, hamming74_decode_7bits
from src.steganography.dct_midband import get_midband_positions, pixels_to_blocks_list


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
    R_HEADER_rep=15,
    Q_payload=8.0,
    mid_count=15,
    mid_low_skip=0,
):

    # detect npy or image
    if stego_path.endswith(".npy"):
        img = np.load(stego_path).astype(np.uint8)
    else:
        img = cv2.imread(stego_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(stego_path)

    img = ensure_mult8(img)
    H, W = img.shape
    flat = img.flatten()

    # HEADER
    num_header_bits_rep = 28 * R_HEADER_rep
    raw_header_bits = [str(flat[i] & 1) for i in range(num_header_bits_rep)]

    # repetition decode → Hamming decode
    header_bits = []
    cw_len = 7

    for cw_i in range(4):
        start = cw_i * cw_len * R_HEADER_rep
        end = (cw_i + 1) * cw_len * R_HEADER_rep
        chunk = raw_header_bits[start:end]

        decoded_bits = []
        for pos in range(cw_len):
            sub = chunk[pos * R_HEADER_rep:(pos + 1) * R_HEADER_rep]
            ones = sum(b == "1" for b in sub)
            decoded_bits.append("1" if ones > (R_HEADER_rep // 2) else "0")

        nibble, _ = hamming74_decode_7bits("".join(decoded_bits))
        header_bits.append(nibble)

    header_str = "".join(header_bits)
    payload_len = int(header_str, 2)
    print(f"[DEBUG] header bits = {header_str} -> payload_len = {payload_len}")

    # BLOCKS
    blocks = [(bi, bj) for bi in range(0, H, 8) for bj in range(0, W, 8)]
    header_set = set(pixels_to_blocks_list(28 * R_HEADER_rep, W, H))
    payload_positions = [b for b in blocks if b not in header_set]

    MID = get_midband_positions(mid_count, mid_low_skip)

    # PAYLOAD
    total_ecc_bits = payload_len * ecc_r
    payload_bits = []

    for (bi, bj) in payload_positions:
        if len(payload_bits) >= total_ecc_bits:
            break

        block = img[bi:bi + 8, bj:bj + 8].astype(np.float32)
        D = cv2.dct(block)

        for (u, v) in MID:
            if len(payload_bits) >= total_ecc_bits:
                break
            bit = qim_extract_bit(D[u, v], Q_payload)
            payload_bits.append(str(bit))

    decoded = repeat_decode("".join(payload_bits), ecc_r)
    decoded = decoded[:payload_len]

    msg = bits_to_text(decoded)
    if DELIM in msg:
        msg = msg.split(DELIM)[0]
    else:
        print("[!] WARNING: delimiter missing")

    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(msg)
        print(f"[+] extracted text saved: {out_path}")

    return msg
