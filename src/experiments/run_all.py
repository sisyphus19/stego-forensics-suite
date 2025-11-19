# src/experiments/run_all.py
import os
import cv2
import numpy as np
from tqdm import tqdm
import argparse
from pathlib import Path

# use your existing embed/extract
from src.steganography.dct_embed import dct_embed
from src.steganography.dct_extract import dct_extract
from src.steganography.lsb_embed import lsb_embed
from src.steganography.lsb_extract import lsb_extract  # assuming exist
from src.steganography.header_qim import embed_header_dct, extract_header_dct
from src.attacks.attacks import (
    apply_gaussian, apply_salt_pepper, apply_blur, apply_jpeg,
    apply_crop, apply_resize, apply_rotate, apply_motion_blur
)
from src.metrics.psnr import psnr  # assuming exists
from src.metrics.ber import ber as calc_ber  # assuming exists

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# set of attacks to run
ATTACKS = {
    "none": lambda im: im,
    "gauss_1": lambda im: apply_gaussian(im, 1.0),
    "gauss_5": lambda im: apply_gaussian(im, 5.0),
    "sp_005": lambda im: apply_salt_pepper(im, 0.005),
    "blur_3": lambda im: apply_blur(im, ksize=3, gaussian=False),
    "gblur_3": lambda im: apply_blur(im, ksize=3, gaussian=True),
    "jpeg_90": lambda im: apply_jpeg(im, 90),
    "jpeg_70": lambda im: apply_jpeg(im, 70),
    "crop_90": lambda im: apply_crop(im, 0.9),
    "resize_50": lambda im: apply_resize(im, 0.5),
    "rot_1": lambda im: apply_rotate(im, 1.0)
}

def run_single_cover(cover_path, message, method="dct", out_prefix="results/exp"):
    # embed
    if method == "dct":
        out_npy = dct_embed(cover_path, message, out_prefix + "_dct.npy")
        # load NPY back and save PNG for attack variants
        stego = np.load(out_npy).astype(np.uint8)
    else:
        out_png = lsb_embed(cover_path, message, out_prefix + "_lsb.png")
        stego = cv2.imread(out_png, cv2.IMREAD_GRAYSCALE)

    # compute clean extraction
    if method == "dct":
        msg = dct_extract(out_npy, out_path=str(out_prefix + "_extracted_clean.txt"))
    else:
        msg = lsb_extract(out_png, out_path=str(out_prefix + "_extracted_clean.txt"))

    metrics = {}
    H, W = stego.shape
    for atk_name, atk_fn in ATTACKS.items():
        attacked = atk_fn(stego)
        atk_path = f"{out_prefix}_{method}_{atk_name}.png"
        cv2.imwrite(atk_path, attacked)

        # extraction
        if method == "dct":
            # first try header via DCT header extraction (robust header)
            try:
                # optional: extract header via dedicated function if used
                recovered = dct_extract(atk_path, out_path=str(out_prefix + f"_{atk_name}_extracted.txt"))
            except Exception as e:
                recovered = ""
        else:
            recovered = lsb_extract(atk_path, out_path=str(out_prefix + f"_{atk_name}_extracted.txt"))

        # metrics: psnr between cover and attacked stego, and BER if recovered
        metrics[atk_name] = {
            "psnr": float(psnr(stego, attacked)),
            "recovered_len": len(recovered),
            "ber": None
        }
        # compute BER if recovered file present
        if recovered:
            # compute BER vs original message bits
            b = calc_ber(message.encode("utf-8"), recovered.encode("utf-8"))
            metrics[atk_name]["ber"] = float(b)
    return metrics

def main_quick():
    # quick test with cover image(s)
    covers = list(Path("data/cover").glob("*.png"))
    if not covers:
        print("No covers found in data/cover")
        return
    cover = str(covers[0])
    message = "TEST_MESSAGE"
    metrics = run_single_cover(cover, message, method="dct", out_prefix="results/quick")
    print(metrics)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        main_quick()
    else:
        # full experiment: iterate covers, vary payload sizes, run for LSB & DCT and save CSV
        covers = list(Path("data/cover").glob("*.png"))
        all_results = []
        for cover in covers:
            for method in ("dct", "lsb"):
                msg = "A" * 100  # sample message (adjust as needed)
                prefix = f"results/{cover.stem}"
                metrics = run_single_cover(str(cover), msg, method=method, out_prefix=prefix)
                all_results.append({"cover": str(cover), "method": method, "metrics": metrics})
        import json
        json.dump(all_results, open("results/summary.json", "w"), indent=2)
        print("Saved results/summary.json")
