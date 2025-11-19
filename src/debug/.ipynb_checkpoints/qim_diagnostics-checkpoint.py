# src/debug/qim_diagnostic.py
import os
import cv2
import numpy as np
from src.steganography.dct_midband import get_midband_positions
from src.steganography.dct_embed import qim_embed_bit, ensure_mult8
from src.steganography.dct_extract import qim_extract_bit
from src.utils.ecc import repeat_encode, repeat_decode

def block_dct(block):
    return cv2.dct(block.astype(np.float32))

def block_idct(D):
    return cv2.idct(D).astype(np.float32)

def diag_roundtrip_single_block(block, MID, Qp):
    D0 = block_dct(block)
    # embed bits (take MID order)
    D_emb = D0.copy()
    embedded_bits = []
    for (u, v) in MID:
        # choose 1 if original magnitude positive else 0 as an example embed
        b = 1 if (int(abs(D0[u,v])) % 2 == 0) else 0
        embedded_bits.append(b)
        D_emb[u, v] = qim_embed_bit(D_emb[u, v], b, Qp, nudge_small=True)

    # idct -> recalc dct
    rec = block_idct(D_emb)
    D1 = cv2.dct(rec)
    extracted_bits = [qim_extract_bit(D1[u, v], Qp) for (u, v) in MID]
    return D0, D_emb, D1, embedded_bits, extracted_bits

def tile_blocks_from_image(img, block_indices, block_size=8):
    blocks = []
    for (bi, bj) in block_indices:
        block = img[bi:bi+block_size, bj:bj+block_size].astype(np.float32)
        blocks.append(((bi,bj), block))
    return blocks

def test_repeat_roundtrip():
    s = "010101001110"
    enc = repeat_encode(s, r=5)
    dec = repeat_decode(enc, r=5)
    print("repeat test length:", len(s), "-> enc len", len(enc), "-> dec len", len(dec))
    print("equal:", dec == s)

def main():
    cover = "data/cover/cover.png"
    img = cv2.imread(cover, 0)
    if img is None:
        print("Cover not found:", cover); return
    img = ensure_mult8(img)

    H, W = img.shape
    MID = get_midband_positions(count=15, low_skip=0)
    Qp = 8.0

    # pick first 6 payload blocks used previously (read from debug list if present)
    # fallback: choose first 6 blocks (but skip top-left reserved region)
    blocks_all = [(bi, bj) for bi in range(0, H, 8) for bj in range(0, W, 8)]
    # attempt read of embed payload positions file
    embed_positions_file = "data/debug/payload_positions_embed.txt"
    selected = []
    if os.path.exists(embed_positions_file):
        with open(embed_positions_file, "r") as f:
            data = f.read().strip()
            if data:
                pairs = data.split(",")
                for p in pairs[:6]:
                    try:
                        bi, bj = p.split("-")
                        selected.append((int(bi), int(bj)))
                    except:
                        pass
    if not selected:
        selected = blocks_all[10:16]  # some mid image area

    print("Selected blocks for diag:", selected[:6])

    blocks = tile_blocks_from_image(img, selected, 8)
    total = 0
    mismatches = 0
    examples = []
    for (pos, block) in blocks:
        D0, D_emb, D1, emb_bits, ext_bits = diag_roundtrip_single_block(block, MID, Qp)
        for idx, (be, bx) in enumerate(zip(emb_bits, ext_bits)):
            total += 1
            if be != bx:
                mismatches += 1
                if len(examples) < 10:
                    examples.append((pos, idx, be, bx, D0[MID[idx]], D_emb[MID[idx]], D1[MID[idx]]))

    print("Total positions checked (in-memory):", total)
    print("Mismatches:", mismatches, "rate:", (mismatches/total*100) if total else None)
    print("First mismatch examples (pos, mid_idx, embedded, extracted, D0_value, D_emb_value, D1_value):")
    for e in examples:
        print(e)

    # Now test using saved+reloaded image (full pipeline)
    from src.steganography.dct_embed import dct_embed
    tmp_out = "data/stego_images/tmp_diag_dct.png"
    dct_embed(cover, "DIAG", tmp_out, ecc_r=5, R_HEADER_rep=15, Q_header=64.0, Q_payload=Qp, header_blocks_step=1)
    stego = cv2.imread(tmp_out, 0)
    stego = ensure_mult8(stego)
    blocks2 = tile_blocks_from_image(stego, selected, 8)
    # check D on reloaded image (no idct roundtrip, just D)
    print("--- after writing+reloading ---")
    for (pos, block) in blocks2:
        D = cv2.dct(block.astype(np.float32))
        print("pos", pos, "first MID D:", D[MID[0]])

    test_repeat_roundtrip()

if __name__ == "__main__":
    main()
