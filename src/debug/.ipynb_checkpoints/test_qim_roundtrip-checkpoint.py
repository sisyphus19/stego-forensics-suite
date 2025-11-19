# src/debug/qim_roundtrip_check.py
import os
import cv2
import numpy as np
from src.steganography.dct_embed import qim_embed_bit, ensure_mult8
from src.steganography.dct_extract import _round_nearest
from src.steganography.dct_midband import get_midband_positions

COVER = "data/cover/cover.png"
TMP = "data/stego_images/tmp_roundtrip.png"
Q = 8.0
MID = get_midband_positions(count=15, low_skip=0)

def round_k(x, q):
    return int(_round_nearest(float(x)/float(q)))

img = cv2.imread(COVER, cv2.IMREAD_GRAYSCALE)
img = ensure_mult8(img)
H, W = img.shape
stego = img.astype(np.float32)

# choose a small set of blocks to test (first 6)
blocks = [(bi, bj) for bi in range(0, H, 8) for bj in range(0, W, 8)]
test_blocks = blocks[:6]

report = []
for (bi, bj) in test_blocks:
    block = stego[bi:bi+8, bj:bj+8].astype(np.float32)
    D0 = cv2.dct(block).copy()

    # embed 1 into each MID coeff (simulate embed)
    D_emb = D0.copy()
    for (u, v) in MID:
        D_emb[u, v] = qim_embed_bit(D_emb[u, v], 1, Q, nudge_small=True)

    # idct -> save -> reload -> dct (simulate real pipeline)
    stego_block = cv2.idct(D_emb)
    stego_copy = stego.copy()
    stego_copy[bi:bi+8, bj:bj+8] = stego_block
    os.makedirs("data/stego_images", exist_ok=True)
    cv2.imwrite(TMP, np.clip(stego_copy, 0, 255).astype(np.uint8))
    reloaded = cv2.imread(TMP, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    D_after = cv2.dct(reloaded[bi:bi+8, bj:bj+8])

    # inspect each MID
    for (u, v) in MID:
        k_emb = round_k(D_emb[u, v], Q)
        k_after = round_k(D_after[u, v], Q)
        parity_emb = k_emb & 1
        parity_after = k_after & 1
        changed = parity_emb != parity_after
        report.append(((bi,bj,u,v), float(D_emb[u,v]), float(D_after[u,v]), parity_emb, parity_after, changed))

# Print summary
tot = len(report)
changed_count = sum(1 for r in report if r[5])
print("Checked positions:", tot)
print("Parity changed after save/reload:", changed_count, "rate:", changed_count/tot)
print("First 20 examples (pos, D_emb, D_after, parity_emb, parity_after, changed):")
for r in report[:20]:
    print(r)
