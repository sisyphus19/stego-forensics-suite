# src/utils/io_helpers.py
import os
def ensure_dirs():
    os.makedirs("data/cover", exist_ok=True)
    os.makedirs("data/stego_images", exist_ok=True)
    os.makedirs("data/extracted", exist_ok=True)
    os.makedirs("data/attacked", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)
