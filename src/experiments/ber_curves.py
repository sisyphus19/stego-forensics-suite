# src/experiments/ber_curves.py

import os
from pathlib import Path
import csv

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.steganography.lsb_embed import lsb_embed
from src.steganography.lsb_extract import lsb_extract
from src.steganography.dct_embed import dct_embed
from src.steganography.dct_extract import dct_extract

from src.metrics.psnr import psnr
from src.metrics.ber import ber

from src.attacks.attacks import (
    apply_gaussian, apply_blur, apply_jpeg, apply_resize
)


COVER_DIR = Path("data/cover")
OUTPUT_DIR = Path("data/stego_images")
EXTRACT_DIR = Path("data/extracted")
PLOT_DIR = Path("results/plots")
CSV_DIR = Path("results")

for d in [OUTPUT_DIR, EXTRACT_DIR, PLOT_DIR, CSV_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def run_embed_once(cover_path: str, message: str, method: str):
    """
    Embed message in cover using method 'lsb' or 'dct'.
    Return (stego_path_for_attacks, extractor_func).
    """
    if method == "lsb":
        out_png = OUTPUT_DIR / f"base_lsb.png"
        lsb_embed(cover_path, message, str(out_png))
        return str(out_png), "lsb"
    elif method == "dct":
        out_png = OUTPUT_DIR / f"base_dct.png"
        # dct_embed saves .npy internally; we also save PNG for attacks
        out_npy = dct_embed(
            cover_path,
            message,
            str(out_png),
            ecc_r=5,
            Q_payload=8.0,
            Q_header=8.0,
            mid_count_payload=15,
            mid_count_header=15,
            header_ecc_r=3,
        )
        # convert NPY to PNG for attacks
        stego = np.load(out_npy).astype(np.uint8)
        cv2.imwrite(str(out_png), stego)
        return str(out_png), "dct"
    else:
        raise ValueError("Unknown method " + method)


def extract_message(stego_path: str, method: str) -> str:
    if method == "lsb":
        tmp_out = EXTRACT_DIR / "tmp_lsb_extract.txt"
        return lsb_extract(stego_path, str(tmp_out))
    else:
        tmp_out = EXTRACT_DIR / "tmp_dct_extract.txt"
        return dct_extract(
            stego_path,
            out_path=str(tmp_out),
            ecc_r=5,
            Q_payload=8.0,
            Q_header=8.0,
            mid_count_payload=15,
            mid_count_header=15,
            header_ecc_r=3,
        )


def measure_ber_psnr(cover_img, attacked_img, orig_msg: str, recovered_msg: str):
    p = psnr(cover_img, attacked_img.astype(np.float32))
    if recovered_msg:
        b = ber(orig_msg.encode("utf-8"), recovered_msg.encode("utf-8"))
    else:
        b = 1.0
    return float(p), float(b)


def run_ber_curve():
    covers = list(COVER_DIR.glob("*.png"))
    if not covers:
        print("No cover images found in data/cover/")
        return

    cover = covers[0]
    cover_img = cv2.imread(str(cover), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    message = "HELLO_FROM_IFS_PROJECT"

    attacks = {
        "gaussian": {
            "strengths": [0, 1, 2, 3, 5, 10],
            "fn": lambda im, s: apply_gaussian(im, s),
            "xlabel": "sigma"
        },
        "blur": {
            "strengths": [0, 3, 5, 7],
            "fn": lambda im, k: im if k == 0 else apply_blur(im, ksize=k),
            "xlabel": "kernel size"
        },
        "jpeg": {
            "strengths": [100, 90, 80, 70, 60],
            "fn": lambda im, q: apply_jpeg(im, q),
            "xlabel": "JPEG quality"
        },
        "resize": {
            "strengths": [1.0, 0.75, 0.5],
            "fn": lambda im, s: im if s == 1.0 else apply_resize(im, scale=s),
            "xlabel": "scale"
        }
    }

    methods = ["lsb", "dct"]

    csv_path = CSV_DIR / "ber_curves.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "method", "attack", "strength",
            "psnr", "ber"
        ])

        for method in methods:
            print(f"\n=== BER curves for method: {method} ===")
            stego_path, tag = run_embed_once(str(cover), message, method)
            base_stego = cv2.imread(stego_path, cv2.IMREAD_GRAYSCALE)

            for atk_name, config in attacks.items():
                strengths = config["strengths"]
                atk_fn = config["fn"]
                xlabel = config["xlabel"]

                xs = []
                bers = []

                for s in strengths:
                    attacked = atk_fn(base_stego, s)
                    atk_img_path = OUTPUT_DIR / f"{method}_{atk_name}_{s}.png"
                    cv2.imwrite(str(atk_img_path), attacked)

                    try:
                        recovered = extract_message(str(atk_img_path), method)
                    except Exception:
                        recovered = ""

                    p, b = measure_ber_psnr(cover_img, attacked, message, recovered)
                    print(
                        f"{method} | {atk_name} | strength={s} "
                        f"-> PSNR={p:.2f}, BER={b:.4f}, len(recovered)={len(recovered)}"
                    )

                    writer.writerow([method, atk_name, s, p, b])
                    xs.append(s)
                    bers.append(b)

                # Make plot
                plt.figure()
                plt.plot(xs, bers, marker="o")
                plt.xlabel(xlabel)
                plt.ylabel("BER")
                plt.title(f"BER vs {atk_name} ({method.upper()})")
                plt.grid(True)
                plot_path = PLOT_DIR / f"ber_{method}_{atk_name}.png"
                plt.savefig(plot_path)
                plt.close()
                print(f"[+] Saved plot: {plot_path}")

    print(f"\n[+] Saved CSV: {csv_path}")


if __name__ == "__main__":
    run_ber_curve()
