# src/attacks/attacks.py
import cv2
import numpy as np
from PIL import Image
from io import BytesIO

def apply_gaussian(img, sigma):
    """
    img: numpy uint8 grayscale
    sigma: float
    """
    noise = np.random.normal(0, sigma, img.shape)
    out = img.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)

def apply_salt_pepper(img, amount=0.005):
    out = img.copy()
    n = int(amount * img.size)
    coords = (np.random.randint(0, img.shape[0], n), np.random.randint(0, img.shape[1], n))
    out[coords] = 0
    coords2 = (np.random.randint(0, img.shape[0], n), np.random.randint(0, img.shape[1], n))
    out[coords2] = 255
    return out

def apply_blur(img, ksize=3, gaussian=False):
    if gaussian:
        return cv2.GaussianBlur(img, (ksize, ksize), 0)
    else:
        return cv2.blur(img, (ksize, ksize))

def apply_motion_blur(img, k=9):
    # simple linear motion blur kernel horizontal
    import numpy as np
    kernel = np.zeros((k, k))
    kernel[int((k-1)/2), :] = np.ones(k)
    kernel /= k
    return cv2.filter2D(img, -1, kernel)

def apply_jpeg(img, quality):
    # use PIL to compress to JPEG and reload
    from PIL import Image
    pil = Image.fromarray(img)
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    out = Image.open(buf)
    return np.array(out.convert("L"))

def apply_crop(img, crop_frac=0.9):
    h, w = img.shape
    new_h = int(h * crop_frac)
    new_w = int(w * crop_frac)
    top = (h - new_h) // 2
    left = (w - new_w) // 2
    cropped = img[top:top+new_h, left:left+new_w]
    return cv2.resize(cropped, (w, h))

def apply_resize(img, scale=0.5):
    h, w = img.shape
    new = cv2.resize(img, (int(w*scale), int(h*scale)))
    return cv2.resize(new, (w, h))

def apply_rotate(img, angle=1.0):
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
