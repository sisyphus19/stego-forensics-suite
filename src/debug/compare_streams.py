# src/debug/compare_streams.py
import sys

def best_shift_score(a, b, wrap=True, max_shift=None):
    """Return (best_shift, best_score) for aligning b to a.
       If wrap True performs circular shifts of b, else linear shifts (b shifted right).
    """
    la, lb = len(a), len(b)
    best = (0, -1.0)
    if max_shift is None:
        max_shift = min(la, lb)
    for s in range(-max_shift, max_shift+1):
        match = 0
        total = 0
        if wrap:
            # circular shift b by s
            s_mod = s % lb
            b_sh = b[s_mod:] + b[:s_mod]
            L = min(la, lb)
            for i in range(L):
                if a[i] == b_sh[i]:
                    match += 1
            total = L
        else:
            # non-wrap: align b[i+s] with a[i], count overlapping region
            if s >= 0:
                i0, j0 = 0, s
                L = min(la, lb - s)
            else:
                i0, j0 = -s, 0
                L = min(la + s, lb)
            if L <= 0:
                continue
            for k in range(L):
                if a[i0 + k] == b[j0 + k]:
                    match += 1
            total = L
        score = match / float(total) if total>0 else 0.0
        if score > best[1]:
            best = (s, score)
    return best

def bit_error_rate(a, b, shift=0, wrap=True):
    # align b to a with given shift and compute BER on overlap
    la, lb = len(a), len(b)
    if wrap:
        s = shift % lb
        b_sh = b[s:] + b[:s]
        L = min(la, lb)
        diff = sum(1 for i in range(L) if a[i] != b_sh[i])
        return diff / L, L
    else:
        if shift >= 0:
            i0, j0 = 0, shift
            L = min(la, lb - shift)
        else:
            i0, j0 = -shift, 0
            L = min(la + shift, lb)
        if L <= 0:
            return 1.0, 0
        diff = sum(1 for k in range(L) if a[i0 + k] != b[j0 + k])
        return diff / L, L

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python compare_streams.py raw_bits_file embedded_ecc_file extracted_enc_file")
        sys.exit(1)
    a = open(sys.argv[1]).read().strip()
    b = open(sys.argv[2]).read().strip()
    c = open(sys.argv[3]).read().strip()

    print("Lengths: raw", len(a), "embedded_ecc", len(b), "extracted_enc", len(c))
    print("\n-- raw vs embedded_ecc (sanity) --")
    s, sc = best_shift_score(a, b, wrap=False, max_shift=200)
    print("best non-wrap shift", s, "score", sc)
    s, sc = best_shift_score(a, b, wrap=True, max_shift=200)
    print("best circular shift", s, "score", sc)

    print("\n-- embedded_ecc vs extracted_enc (the important one) --")
    s, sc = best_shift_score(b, c, wrap=True, max_shift=2000)
    print("best circular shift", s, "score", sc)
    ber, L = bit_error_rate(b, c, shift=s, wrap=True)
    print(f"BER on overlap (len={L}): {ber*100:.2f}%")

    # print a small diff snippet around best shift
    s_mod = s % len(c)
    c_sh = c[s_mod:] + c[:s_mod]
    M = min(200, len(b), len(c_sh))
    print("\nfirst 200 bits (embedded_ecc):", b[:M])
    print("first 200 bits (extracted_enc shifted):", c_sh[:M])
