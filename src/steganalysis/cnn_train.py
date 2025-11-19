# src/steganalysis/cnn_train.py

import os
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import torch.optim as optim

from src.steganalysis.cnn_model import SimpleStegoCNN
from src.steganography.lsb_embed import lsb_embed
from src.steganography.dct_embed import dct_embed

DATA_DIR = Path("data/cover")
TMP_DIR = Path("data/cnn_tmp")
RESULTS_DIR = Path("results/cnn")

for d in [TMP_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ===========================
#  Dataset (with augmentation)
# ===========================

class StegoDataset(Dataset):
    """
    Dataset of crops:
        label 0 -> cover
        label 1 -> stego (LSB or DCT)
    """

    def __init__(self, cover_paths, mode="lsb", crops_per_image=50):
        self.samples = []
        self.mode = mode

        for cover in cover_paths:
            img = cv2.imread(str(cover), cv2.IMREAD_GRAYSCALE)
            h, w = img.shape
            h -= (h % 8)
            w -= (w % 8)
            img = img[:h, :w]

            # produce stego image
            msg = "CNNTEST"
            if mode == "lsb":
                stego_path = TMP_DIR / (Path(cover).stem + "_lsb.png")
                lsb_embed(str(cover), msg, str(stego_path))
            else:
                stego_png = TMP_DIR / (Path(cover).stem + "_dct.png")
                stego_npy = dct_embed(
                    str(cover),
                    msg,
                    str(stego_png),
                    ecc_r=3,
                    Q_payload=8.0,
                    Q_header=8.0,
                    mid_count_payload=15,
                    mid_count_header=15,
                    header_ecc_r=3
                )
                stego_mat = np.load(stego_npy).astype(np.uint8)
                cv2.imwrite(str(stego_png), stego_mat)
                stego_path = stego_png

            stego = cv2.imread(str(stego_path), cv2.IMREAD_GRAYSCALE)
            stego = stego[:h, :w]

            # generate 128×128 crops
            for _ in range(crops_per_image):
                if h < 128 or w < 128:
                    # upscale if image is small
                    cover_crop = cv2.resize(img, (128, 128))
                    stego_crop = cv2.resize(stego, (128, 128))
                else:
                    y0 = random.randint(0, h - 128)
                    x0 = random.randint(0, w - 128)
                    cover_crop = img[y0:y0+128, x0:x0+128]
                    stego_crop = stego[y0:y0+128, x0:x0+128]

                self.samples.append((cover_crop.copy(), 0))
                self.samples.append((stego_crop.copy(), 1))

        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        return torch.from_numpy(img), torch.tensor(label)


# ===========================
#  Training Loop
# ===========================

def train_cnn(mode="lsb", epochs=5, batch_size=16, lr=1e-3):
    covers = list(DATA_DIR.glob("*.png"))
    if not covers:
        print("No cover images found.")
        return

    dataset = StegoDataset(covers, mode=mode, crops_per_image=60)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleStegoCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"\n[+] Training CNN for mode={mode} on {device}")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)

        print(f"Epoch {epoch+1}/{epochs} | Loss={total_loss/total:.4f} | Acc={correct/total:.4f}")

    # save model
    out_path = RESULTS_DIR / f"cnn_{mode}.pt"
    torch.save(model.state_dict(), out_path)
    print(f"[+] Saved CNN model: {out_path}")


if __name__ == "__main__":
    # train LSB steganalyzer
    train_cnn(mode="lsb", epochs=5)

    # train DCT steganalyzer
    train_cnn(mode="dct", epochs=5)
