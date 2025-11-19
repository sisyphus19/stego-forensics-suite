# src/steganography/header_qim.py
import numpy as np
import cv2
import math
from src.steganography.dct_midband import get_midband_positions, pixels_to_blocks_list
from src.utils.ecc import hamming74_encode_4bits, hamming74_decode_7bits

# Reuse your qim functions if available; otherwise include simple versions:
def _round_nearest(x: float) -> int:
    return int(math.floor(x + 0.5))

def qim_embed_bit(coeff, bit, q, nudge_small=True):
    if nudge_small and abs(coeff) < (0.6 * q):
        coeff = np.sign(coeff) * q if coeff != 0 else q
    k = _round_nearest(float(coeff) / float(q))
    k = (k & ~1) | (1 if bit else 0)
    return float(k * q)

def qim_extract_bit(coeff, q):
    k = _round_nearest(float(coeff) / float(q))
    return int(k & 1)

# Header encode/decode: 16-bit length as 4 Hamming(7,4) codewords (same as your existing header)
def encode_header_len(payload_len):
    payload_len_16 = format(payload_len, "016b")
    header_codewords = []
    for i in range(0, 16, 4):
        nib = payload_len_16[i:i+4]
        header_codewords.append(hamming74_encode_4bits(nib))
    header_bits = ''.join(header_codewords)  # 28 bits
    return header_bits

def decode_header_bits(header_bits_28):
    # header_bits_28: string length 28 (4 * 7)
    cw_len = 7
    nibs = []
    for cw_i in range(4):
        start = cw_i * cw_len
        end = (cw_i + 1) * cw_len
        cw = header_bits_28[start:end]
        nib, ok = hamming74_decode_7bits(cw)
        nibs.append(nib)
    header_str = "".join(nibs)
    payload_len = int(header_str, 2)
    return payload_len

def embed_header_dct(stego_img_float, payload_len, Q=8.0, mid_count=15, ecc_r=1):
    """
    Embed header (payload length) into the DCT midband of the FIRST N blocks (deterministic).
    stego_img_float: float32 image (H,W)
    returns modified image (float32)
    """
    img = stego_img_float.copy()
    H, W = img.shape
    header_bits = encode_header_len(payload_len)  # 28 bits
    # Optionally apply repetition ECC (ecc_r >1) to header bits
    if ecc_r > 1:
        header_bits = ''.join(b * ecc_r for b in header_bits)
    # choose blocks to embed header: use pixels_to_blocks_list so positions match LSB mapping
    num_header_bits = len(header_bits)
    header_positions = pixels_to_blocks_list(num_header_bits, W, H)
    MID = get_midband_positions(count=mid_count)
    # embed in order across blocks
    bit_idx = 0
    for (bi,bj) in header_positions:
        if bit_idx >= num_header_bits:
            break
        block = img[bi:bi+8, bj:bj+8].astype(np.float32)
        D = cv2.dct(block)
        for (u,v) in MID:
            if bit_idx >= num_header_bits:
                break
            bit = int(header_bits[bit_idx])
            D[u,v] = qim_embed_bit(D[u,v], bit, Q, nudge_small=True)
            bit_idx += 1
        img[bi:bi+8, bj:bj+8] = cv2.idct(D)
    return img

def extract_header_dct(img_float, Q=8.0, mid_count=15, ecc_r=1):
    """
    Extract header bits from DCT midbands of first blocks.
    returns payload_len, raw_header_bits_string
    """
    img = img_float.copy()
    H, W = img.shape
    # compute expected total header bits
    base_bits = 28
    num_header_bits = base_bits * (ecc_r if ecc_r > 1 else 1)
    header_positions = pixels_to_blocks_list(num_header_bits, W, H)
    MID = get_midband_positions(count=mid_count)
    bits = []
    for (bi,bj) in header_positions:
        block = img[bi:bi+8, bj:bj+8].astype(np.float32)
        D = cv2.dct(block)
        for (u,v) in MID:
            if len(bits) >= num_header_bits:
                break
            b = qim_extract_bit(D[u,v], Q)
            bits.append(str(b))
    raw = "".join(bits)
    # if ecc_r>1 we majority-decode per repeated segment
    if ecc_r > 1:
        decoded = []
        for i in range(base_bits):
            seg = raw[i*ecc_r:(i+1)*ecc_r]
            ones = seg.count("1")
            decoded.append("1" if ones > (ecc_r//2) else "0")
        raw_28 = "".join(decoded)
    else:
        raw_28 = raw
    payload_len = decode_header_bits(raw_28)
    return payload_len, raw_28
