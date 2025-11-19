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
