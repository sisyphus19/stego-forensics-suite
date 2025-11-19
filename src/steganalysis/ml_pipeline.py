# src/steganalysis/ml_pipeline.py

import numpy as np
import cv2
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

from src.steganalysis.features import extract_all_features
from src.steganography.lsb_embed import lsb_embed
from src.steganography.dct_embed import dct_embed

DATA_DIR = Path("data/cover")
TMP_DIR = Path("data/ml_tmp")
RESULTS_DIR = Path("results/ml")

for d in [TMP_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ============================================================
# Dataset Builder with Random Crops (supports 1 image)
# ============================================================

def build_binary_dataset(cover_paths, stego_mode="lsb", crops_per_image=50):
    X = []
    y = []

    for cover in cover_paths:
        img = cv2.imread(str(cover), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        h -= (h % 8)
        w -= (w % 8)
        img = img[:h, :w]

        # make stego
        msg = "MLTEST"
        if stego_mode == "lsb":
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

        # generate crops
        for _ in range(crops_per_image):
            if h < 128 or w < 128:
                cover_crop = cv2.resize(img, (128, 128))
                stego_crop = cv2.resize(stego, (128, 128))
            else:
                y0 = np.random.randint(0, h - 128)
                x0 = np.random.randint(0, w - 128)
                cover_crop = img[y0:y0+128, x0:x0+128]
                stego_crop = stego[y0:y0+128, x0:x0+128]

            X.append(extract_all_features(cover_crop))
            y.append(0)

            X.append(extract_all_features(stego_crop))
            y.append(1)

    return np.vstack(X), np.array(y)


# ============================================================
# Training + Evaluation
# ============================================================

def train_and_evaluate(X, y, out_prefix="model"):
    print("Label distribution:", np.unique(y, return_counts=True))
    print("Feature sample:", X[0][:20])
    print("Feature std:", X.std())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # === RandomForest with scaling ===
    rf = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=300, random_state=42))
    ])

    print("\n[+] Training rf...")
    rf.fit(X_train, y_train)
    rf_probs = rf.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, rf_probs)
    rf_auc = auc(fpr, tpr)
    preds = rf.predict(X_test)
    cm = confusion_matrix(y_test, preds)

    print(f"rf Accuracy: {rf.score(X_test, y_test):.4f}, AUC: {rf_auc:.4f}")
    print("Confusion matrix:\n", cm)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={rf_auc:.3f}")
    plt.plot([0,1], [0,1], 'k--')
    plt.title("ROC (rf)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.savefig(str(RESULTS_DIR / f"{out_prefix}_rf_roc.png"))
    joblib.dump(rf, str(RESULTS_DIR / f"{out_prefix}_rf.joblib"))

    # === SVM with scaling ===
    svm_clf = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', SVC(kernel='rbf', probability=True, C=2, gamma='scale'))
    ])

    print("\n[+] Training svm...")
    svm_clf.fit(X_train, y_train)
    svm_probs = svm_clf.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, svm_probs)
    svm_auc = auc(fpr, tpr)
    preds = svm_clf.predict(X_test)
    cm = confusion_matrix(y_test, preds)

    print(f"svm Accuracy: {svm_clf.score(X_test, y_test):.4f}, AUC: {svm_auc:.4f}")
    print("Confusion matrix:\n", cm)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={svm_auc:.3f}")
    plt.plot([0,1], [0,1], 'k--')
    plt.title("ROC (svm)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.savefig(str(RESULTS_DIR / f"{out_prefix}_svm_roc.png"))
    joblib.dump(svm_clf, str(RESULTS_DIR / f"{out_prefix}_svm.joblib"))



# ============================================================
# MAIN
# ============================================================

def main():
    covers = list(DATA_DIR.glob("*.png"))
    if not covers:
        print("No cover images in data/cover/")
        return

    # === LSB ===
    print("\n=== ML steganalysis: cover vs LSB ===")
    X_lsb, y_lsb = build_binary_dataset(covers, stego_mode="lsb", crops_per_image=50)
    train_and_evaluate(X_lsb, y_lsb, out_prefix="lsb")

    # === DCT ===
    print("\n=== ML steganalysis: cover vs DCT ===")
    X_dct, y_dct = build_binary_dataset(covers, stego_mode="dct", crops_per_image=50)
    train_and_evaluate(X_dct, y_dct, out_prefix="dct")


if __name__ == "__main__":
    main()
