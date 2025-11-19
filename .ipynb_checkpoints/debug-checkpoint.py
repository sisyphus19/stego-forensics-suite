a = open("data/debug/payload_ecc_embedded.txt").read().strip()
b = open("data/debug/payload_enc_extracted.txt").read().strip()
minlen = min(len(a), len(b))
agree = sum(1 for i in range(minlen) if a[i]==b[i]) / minlen if minlen>0 else 0
print("len_emb:", len(a), "len_ext:", len(b), "agreement:", agree)
print("first 200 embedded:", a[:200])
print("first 200 extracted:", b[:200])
