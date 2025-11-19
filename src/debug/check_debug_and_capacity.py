# src/debug/check_debug_and_capacity.py
import os
from pathlib import Path

def show_file_info(p):
    if not Path(p).exists():
        print(f"NOT FOUND: {p}")
        return
    s = Path(p).read_text()
    print(f"{p}: len={len(s)}")
    print(" first100:", s[:100])
    print(" last100:", s[-100:])
    print(" ones:", s.count("1"), " zeros:", s.count("0"))
    print()

files = [
    "data/debug/raw_payload_bits.txt",
    "data/debug/payload_ecc_embedded.txt",
    "data/debug/header_bits_rep_embedded.txt",
    "data/debug/payload_enc_extracted.txt",
    "data/debug/payload_enc_stats.txt",
]

for f in files:
    show_file_info(f)

# Also show image sizes & block counts
import cv2
cover = "data/cover/cover.png"
stego = "data/stego_images/output_dct.png"
for p in [cover, stego]:
    try:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"{p}: NOT LOADED")
            continue
        h,w = img.shape
        print(f"{p}: shape={img.shape}, blocks={(h//8)*(w//8)}, h%8={h%8}, w%8={w%8}")
    except Exception as e:
        print("error reading", p, e)
