import cv2
import numpy as np

MID_MASK = [(u,v) for u in range(1,8) for v in range(1,8) if 2<=u+v<=6]

def dct_midband_stats(gray_img):
    h, w = gray_img.shape
    h -= h % 8; w -= w % 8
    stats = []
    for i in range(0, h, 8):
        for j in range(0, w, 8):
            block = gray_img[i:i+8, j:j+8].astype(np.float32)
            D = cv2.dct(block)
            vals = [abs(D[u,v]) for (u,v) in MID_MASK]
            stats.append(np.mean(vals))
    if len(stats) == 0:
        return [0.0, 0.0]
    return [np.mean(stats), np.std(stats)]
