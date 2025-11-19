# compare_bits.py
a = open("data/debug/payload_ecc_embedded.txt").read().strip()
b = open("data/debug/payload_enc_extracted.txt").read().strip()

# try offsets -50..+50
best = (0, 0.0)
for shift in range(-200, 201):
    matches = 0
    cnt = 0
    for i in range(len(b)):
        j = i + shift
        if 0 <= j < len(a):
            cnt += 1
            if a[j] == b[i]:
                matches += 1
    if cnt>0:
        acc = matches / cnt
        if acc > best[1]:
            best = (shift, acc)
print("best shift, acc, len(a), len(b):", best, len(a), len(b))
