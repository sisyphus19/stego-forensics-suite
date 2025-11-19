# src/steganography/lsb_extract.py
import cv2
from src.utils.ecc import repeat_decode, bits_to_int
DELIM = "###END###"

def bits_to_text(bits):
    chars = [bits[i:i+8] for i in range(0, len(bits), 8)]
    return ''.join(chr(int(b,2)) for b in chars if len(b)==8)

def lsb_extract(stego_path, out_path=None, ecc_r=5):
    img = cv2.imread(stego_path)
    if img is None:
        raise FileNotFoundError(stego_path)

    flat = img.flatten()
    raw_bits = ''.join(str(int(v)&1) for v in flat)

    # decode ECC first (majority voting)
    decoded_bits = repeat_decode(raw_bits, r=ecc_r)

    # header: first 16 bits (payload length)
    if len(decoded_bits) < 16:
        msg = ""
    else:
        header = decoded_bits[:16]
        payload_len = int(header, 2)
        payload_bits = decoded_bits[16:16+payload_len]
        msg = bits_to_text(payload_bits)

    if out_path:
        with open(out_path, "w", encoding="utf-8", errors="ignore") as f:
            f.write(msg)
    print(f"[+] LSB extracted -> {out_path}")
    return msg
