# src/steganography/dct_midband.py
from typing import List, Tuple

# Deterministic mid-band index list for 8×8 DCT blocks
# Ordered from lower-mid → higher-mid frequency.
_CANDIDATE_MIDBAND: List[Tuple[int, int]] = [
    (0, 3), (0, 4), (0, 5),
    (1, 2), (1, 3), (1, 4), (1, 5),
    (2, 1), (2, 2), (2, 3), (2, 4), (2, 5),
    (3, 0), (3, 1), (3, 2), (3, 3), (3, 4),
    (4, 0), (4, 1), (4, 2), (4, 3),
    (5, 0), (5, 1), (5, 2)
]


def get_midband_positions(count: int = 15, low_skip: int = 0) -> List[Tuple[int, int]]:
    """
    Return a deterministic list of (u, v) mid-band coefficient positions.

    count      = number of midband positions to return
    low_skip   = how many lowest-frequency candidates to skip
    """
    if low_skip < 0 or count <= 0:
        raise ValueError("low_skip must be >= 0 and count must be > 0")

    available = len(_CANDIDATE_MIDBAND) - low_skip
    if count > available:
        raise ValueError(
            f"Requested count={count} but only {available} available after low_skip={low_skip}"
        )

    start = low_skip
    end = start + count
    return _CANDIDATE_MIDBAND[start:end]



# ---------------------------------------------------------
# CANONICAL: mapping from raster bit-index -> (block_y, block_x)
# ---------------------------------------------------------

def pixels_to_blocks_list(num_bits: int, width: int, height: int):
    """
    Return an ordered list of (bi, bj) block positions covering
    the first `num_bits` pixel positions when scanning raster-wise.

    Ensures deterministic, identical block ordering for BOTH
    embed and extract.
    """
    blocks = []
    for i in range(num_bits):
        r = i // width
        c = i % width
        bi = (r // 8) * 8
        bj = (c // 8) * 8
        blocks.append((bi, bj))

    # Deduplicate while preserving order
    seen = set()
    out = []
    for b in blocks:
        if b not in seen:
            seen.add(b)
            out.append(b)
    return out


def pixels_to_blocks_set(num_bits: int, width: int, height: int):
    """
    Set version of the same block computation.
    """
    return set(pixels_to_blocks_list(num_bits, width, height))

