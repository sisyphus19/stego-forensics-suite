# compare_debug.py
import csv
from pathlib import Path

embed_csv = Path("data/debug/payload_positions_embed.csv")
extract_csv = Path("data/debug/payload_positions_extract.csv")

if not embed_csv.exists():
    print("Missing:", embed_csv)
    raise SystemExit(1)
if not extract_csv.exists():
    print("Missing:", extract_csv)
    raise SystemExit(1)

def read_csv(path):
    rows = []
    with open(path, "r", newline="") as f:
        r = csv.reader(f)
        header = next(r)  # skip header
        for row in r:
            # bit_index,bi,bj,u,v,bit
            idx = int(row[0])
            bi = int(row[1]); bj = int(row[2])
            u = int(row[3]); v = int(row[4])
            bit = row[5].strip()
            rows.append((idx, bi, bj, u, v, bit))
    return rows

embed_rows = read_csv(embed_csv)
ext_rows = read_csv(extract_csv)

n = min(len(embed_rows), len(ext_rows))
if len(embed_rows) != len(ext_rows):
    print(f"Lengths differ: embed={len(embed_rows)} extract={len(ext_rows)}. Comparing first {n}.")

mismatches = 0
first_mismatch_idx = None
mismatch_examples = []

for i in range(n):
    e = embed_rows[i]
    x = ext_rows[i]
    # compare positions first then bit
    if e[1:5] != x[1:5] or e[5] != x[5]:
        mismatches += 1
        if first_mismatch_idx is None:
            first_mismatch_idx = i
        if len(mismatch_examples) < 10:
            mismatch_examples.append((i, e, x))

print("Total compared:", n)
print("Total mismatches (position or bit):", mismatches)
print("Mismatch rate: {:.2%}".format(mismatches / n if n else 0.0))

if first_mismatch_idx is not None:
    print("\nFirst mismatches (up to 10):")
    for idx, e, x in mismatch_examples:
        print(f"row {idx}: embed -> idx={e[0]} pos=({e[1]},{e[2]}) uv=({e[3]},{e[4]}) bit={e[5]} | "
              f"extract -> idx={x[0]} pos=({x[1]},{x[2]}) uv=({x[3]},{x[4]}) bit={x[5]}")

# If no position mismatches but many bit mismatches, give summary stats
if mismatches == 0:
    # compare only bits (in case positions match perfectly)
    bits_e = [r[5] for r in embed_rows]
    bits_x = [r[5] for r in ext_rows]
    n2 = min(len(bits_e), len(bits_x))
    bit_mismatch = sum(1 for i in range(n2) if bits_e[i] != bits_x[i])
    print("Position-aligned bit mismatches:", bit_mismatch)
    print("Bit mismatch rate:", "{:.2%}".format(bit_mismatch / n2 if n2 else 0.0))
