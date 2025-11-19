# src/main.py

import os
import cv2
import numpy as np

# LSB
from src.steganography.lsb_embed import lsb_embed
from src.steganography.lsb_extract import lsb_extract

# DCT (Robust)
from src.steganography.dct_embed import dct_embed
from src.steganography.dct_extract import dct_extract

# Metrics
from src.metrics.psnr import psnr  # If this fails, change to compute_psnr
from src.metrics.chi_square import chi_square
from src.metrics.ber import ber

# Attacks
from src.attacks.attacks import (
    apply_gaussian, apply_blur, apply_jpeg,
    apply_salt_pepper, apply_crop, apply_resize, apply_rotate
)

COVER_DIR = "data/cover"
OUTPUT_DIR = "data/stego_images"
EXTRACT_DIR = "data/extracted"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(EXTRACT_DIR, exist_ok=True)


def main():

    print("\n=== IMAGE FORENSICS: LSB vs DCT STEGANOGRAPHY (ROBUST VERSION) ===")

    covers = [f for f in os.listdir(COVER_DIR) if f.endswith(".png")]
    if not covers:
        print("No cover images found in data/cover/")
        return

    cover_path = os.path.join(COVER_DIR, covers[0])
    message = "Hello World!"

    print(f"[+] Using cover: {cover_path}")
    print(f"[+] Message: {message}")

    # ================================================================
    # LSB
    # ================================================================

    print("\n=== LSB STEGANOGRAPHY ===")
    out_lsb = os.path.join(OUTPUT_DIR, "output_lsb.png")
    out_lsb_extract = os.path.join(EXTRACT_DIR, "extracted_lsb.txt")

    lsb_embed(cover_path, message, out_lsb)
    lsb_extract(out_lsb, out_lsb_extract)

    print("[+] LSB embedded/extracted saved.")

    # ================================================================
    # DCT
    # ================================================================

    print("\n=== DCT STEGANOGRAPHY (ROBUST QIM HEADER) ===")

    out_dct = os.path.join(OUTPUT_DIR, "output_dct.png")
    out_dct_extract = os.path.join(EXTRACT_DIR, "extracted_dct.txt")

    dct_out_npy = dct_embed(
        cover_path,
        message,
        out_dct,
        ecc_r=5,
        Q_payload=8.0,
        Q_header=8.0,
        mid_count_payload=15,
        mid_count_header=15,
        header_ecc_r=3
    )

    msg_dct = dct_extract(
        dct_out_npy,
        out_path=out_dct_extract,
        ecc_r=5,
        Q_payload=8.0,
        Q_header=8.0,
        mid_count_payload=15,
        mid_count_header=15,
        header_ecc_r=3
    )

    print(f"[+] DCT embedded/extracted. recovered_len={len(msg_dct)}")

    # ================================================================
    # METRICS
    # ================================================================

    print("\n=== METRICS ===")

    cover = cv2.imread(cover_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    lsb = cv2.imread(out_lsb, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    dct = np.load(dct_out_npy).astype(np.float32)

    print(f"LSB PSNR: {psnr(cover, lsb):.4f}")
    print(f"DCT PSNR: {psnr(cover, dct):.4f}")

    print(f"LSB χ²: {chi_square(cover, lsb):.4f}")
    print(f"DCT χ²: {chi_square(cover, dct):.4f}")

    print(f"LSB BER: {ber(message.encode(), open(out_lsb_extract).read().encode()):.4f}")
    print(f"DCT BER: {ber(message.encode(), msg_dct.encode()):.4f}")

    # ================================================================
    # QUICK ATTACK CHECKS
    # ================================================================

    print("\n=== QUICK ATTACK CHECK ===")

    dct_u8 = dct.astype(np.uint8)

    ATTACKS = {
        "gauss_5": lambda im: apply_gaussian(im, 5),
        "blur_3": lambda im: apply_blur(im, 3),
        "jpeg_80": lambda im: apply_jpeg(im, 80),
        "salt_005": lambda im: apply_salt_pepper(im, 0.005),
        "resize_50": lambda im: apply_resize(im, 0.5),
        "rotate_1": lambda im: apply_rotate(im, 1)
    }

    for name, atk_fn in ATTACKS.items():
        print(f"\n--- Attack: {name} ---")

        attacked = atk_fn(dct_u8)
        atk_path = os.path.join(OUTPUT_DIR, f"tmp_{name}.png")
        cv2.imwrite(atk_path, attacked)

        try:
            recovered = dct_extract(
                atk_path,
                out_path=os.path.join(EXTRACT_DIR, f"tmp_{name}.txt"),
                ecc_r=5,
                Q_payload=8.0,
                Q_header=8.0,
                mid_count_payload=15,
                mid_count_header=15,
                header_ecc_r=3
            )
            print("Recovered length:", len(recovered))

        except Exception as e:
            print("[!] Extraction failed:", e)

        print("PSNR:", psnr(cover, attacked.astype(np.float32)))
        print("χ²:", chi_square(cover, attacked.astype(np.float32)))

    print("\n=== DONE ===")


if __name__ == "__main__":
    main()
