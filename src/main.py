import os
import cv2
import numpy as np

from src.steganography.lsb_embed import lsb_embed
from src.steganography.lsb_extract import lsb_extract
from src.steganography.dct_embed import dct_embed
from src.steganography.dct_extract import dct_extract

from src.metrics.psnr import compute_psnr
from src.metrics.chi_square import chi_square_distance
from src.metrics.ber import bit_error_rate

from src.steganalysis.attacks import gaussian_noise


def main():
    cover = "data/cover/cover.png"
    message = "Hello World!"

    os.makedirs("data/stego_images", exist_ok=True)
    os.makedirs("data/extracted", exist_ok=True)
    os.makedirs("data/debug", exist_ok=True)

    # -------------------------------------------------
    # LSB METHOD
    # -------------------------------------------------
    print("\n=== LSB STEGANOGRAPHY ===")
    lsb_out = "data/stego_images/output_lsb.png"
    lsb_ext = "data/extracted/extracted_lsb.txt"

    lsb_embed(cover, message, lsb_out)
    lsb_extract(lsb_out, lsb_ext)

    print(f"[+] LSB embedded/extracted saved.")

    # -------------------------------------------------
    # DCT QIM METHOD
    # -------------------------------------------------
    print("\n=== DCT STEGANOGRAPHY ===")
    dct_out = "data/stego_images/output_dct.npy"
    dct_ext = "data/extracted/extracted_dct.txt"

    dct_embed(
        cover,
        message,
        dct_out,
        ecc_r=7,
        R_HEADER_rep=15,
        Q_payload=8.0,
        mid_count=15
    )

    recovered = dct_extract(
        dct_out,
        out_path=dct_ext,
        ecc_r=7,
        R_HEADER_rep=15,
        Q_payload=8.0,
        mid_count=15
    )

    print(f"[+] DCT embedded/extracted. recovered_len={len(recovered) if recovered else 0}")

    # -------------------------------------------------
    # METRICS
    # -------------------------------------------------
    print("\n=== METRICS ===")
    cover_img = cv2.imread(cover, 0)
    lsb_img = cv2.imread(lsb_out, 0)
    dct_img = np.load(dct_out).astype(np.uint8)

    psnr_lsb = compute_psnr(cover_img, lsb_img)
    psnr_dct = compute_psnr(cover_img, dct_img)
    chi_lsb = chi_square_distance(cover_img, lsb_img)
    chi_dct = chi_square_distance(cover_img, dct_img)

    with open(lsb_ext, "r", encoding="utf-8") as f:
        lsb_recovered = f.read().strip()

    ber_lsb = bit_error_rate(message, lsb_recovered)
    ber_dct = bit_error_rate(message, recovered)

    print(f"LSB PSNR: {psnr_lsb}")
    print(f"DCT PSNR: {psnr_dct}")
    print(f"LSB Chi: {chi_lsb}")
    print(f"DCT Chi: {chi_dct}")
    print(f"LSB BER: {ber_lsb}")
    print(f"DCT BER: {ber_dct}")

    # -------------------------------------------------
    # ATTACK TEST
    # -------------------------------------------------
    print("\n=== QUICK ATTACK CHECK ===")

    noisy = gaussian_noise(dct_img, sigma=8)

    # critical fix: convert to uint8 before extract
    noisy_uint8 = np.clip(noisy, 0, 255).astype(np.uint8)

    noisy_path = "data/stego_images/tmp_gauss.npy"
    np.save(noisy_path, noisy_uint8)

    rec_noisy = dct_extract(
        noisy_path,
        out_path="data/extracted/tmp_noisy.txt",
        ecc_r=7,
        R_HEADER_rep=15,
        Q_payload=8.0,
        mid_count=15
    )

    print("Recovered from gaussian (len):", len(rec_noisy) if rec_noisy else 0)


if __name__ == "__main__":
    main()
