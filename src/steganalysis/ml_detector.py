# src/steganalysis/ml_detector.py
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from skimage import io, color
from skimage.feature import graycomatrix, graycoprops
from .dct_features import dct_midband_stats if False else (lambda x: [0,0])  # placeholder

def extract_features(path):
    img = io.imread(path)
    if img.ndim == 3:
        gray = color.rgb2gray(img)
    else:
        gray = img
    gray8 = (gray * 255).astype(np.uint8)
    # simple GLCM features
    glcm = graycomatrix(gray8, distances=[1], angles=[0], symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0,0]
    hom = graycoprops(glcm, 'homogeneity')[0,0]
    energy = graycoprops(glcm, 'energy')[0,0]
    # placeholder dct stats
    dct_stats = [0,0]
    hist = np.histogram(gray8.ravel(), bins=16, range=(0,256))[0].astype(float)
    hist = hist / (hist.sum() + 1e-9)
    feats = np.hstack([contrast, hom, energy, dct_stats, [np.mean(hist), np.std(hist)]])
    return feats

def train_detector(cover_paths, stego_paths):
    X=[]; y=[]
    for p in cover_paths: X.append(extract_features(p)); y.append(0)
    for p in stego_paths: X.append(extract_features(p)); y.append(1)
    X=np.array(X); y=np.array(y)
    if len(X)<10:
        raise ValueError("Need more samples to train reliably.")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(Xtr, ytr)
    print(classification_report(yte, clf.predict(Xte)))
    return clf
